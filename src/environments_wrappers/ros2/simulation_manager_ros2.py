__author__ = "Antoine Richard, Junnosuke Kamohara, Aleksa Stanivuk, Shamistan Karimov"
__maintainer__ = "Louis Burtz"
__email__ = "ljburtz@jaops.com"

import logging
import os
from threading import Thread
from typing import Union

import omni.timeline
import rclpy
from isaacsim import SimulationApp
from rclpy.executors import ExternalShutdownException
from rclpy.executors import SingleThreadedExecutor as Executor

from src.configurations.procedural_terrain_confs import TerrainManagerConf
from src.environments.stellar_engine_env_mixin import StellarEngineEnvMixin
from src.environments.utils import set_moon_env_name
from src.environments_wrappers.rate import Rate
from src.environments_wrappers.robot_video_recorder import RobotVideo
from src.environments_wrappers.ros2.largescale_ros2 import ROS_LargeScaleManager
from src.environments_wrappers.ros2.lunalab_ros2 import ROS_LunalabManager
from src.environments_wrappers.ros2.lunaryard_ros2 import ROS_LunaryardManager
from src.environments_wrappers.ros2.robot_manager_ros2 import ROS_RobotManager
from src.simulation import Simulation

logger = logging.getLogger(__name__)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_str(name: str, default: str) -> str:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip()


def _spin(executor: Executor) -> None:
    """Spins an executor until it, or the ROS context (e.g. on SIGINT/SIGTERM), is shut down."""
    try:
        executor.spin()
    except ExternalShutdownException:
        pass


logging.basicConfig(format="%(asctime)s %(message)s", datefmt="%m/%d/%Y %I:%M:%S %p")


class ROS2_EnvironmentManagerFactory:
    def __init__(self):
        self._environment_managers = {}

    def register(
        self,
        name: str,
        environment_manager: Union[ROS_LunalabManager, ROS_LunaryardManager],
    ) -> None:
        """
        Registers a lab manager.

        Args:
            name (str): Name of the lab manager.
            lab_manager (Union[ROS_LunalabManager, ROS_LunaryardManager]): Instance of the lab manager.
        """

        self._environment_managers[name] = environment_manager

    def __call__(
        self,
        cfg: dict,
        **kwargs,
    ) -> Union[ROS_LunalabManager, ROS_LunaryardManager]:
        """
        Returns an instance of the lab manager corresponding to the environment name.

        Args:
            cfg (dict): Configuration dictionary.

        Returns:
            Union[ROS_LunalabManager, ROS_LunaryardManager]: Instance of the lab manager.
        """

        return self._environment_managers[cfg["environment"]["name"]](
            environment_cfg=cfg["environment"],
            **kwargs,
        )


ROS2_EMF = ROS2_EnvironmentManagerFactory()
ROS2_EMF.register("Lunalab", ROS_LunalabManager)
ROS2_EMF.register("Lunaryard", ROS_LunaryardManager)
ROS2_EMF.register("LargeScale", ROS_LargeScaleManager)


class ROS2_SimulationManager:
    """
    Manages the simulation. This class is responsible for:
    - Initializing the simulation
    - Running the lab manager thread
    - Running the robot manager thread
    - Running the simulation
    - Cleaning the simulation
    """

    def __init__(
        self,
        cfg: dict,
        simulation_app: SimulationApp,
    ) -> None:
        """
        Initializes the simulation.

        Args:
            cfg (dict): Configuration dictionary.
            simulation_app (SimulationApp): SimulationApp instance.
        """

        self.cfg = cfg
        self.simulation_app = simulation_app
        # Setups the physics and acquires the different interfaces to talk with Isaac
        self.timeline = omni.timeline.get_timeline_interface()
        from src.configurations.simulation_timing import simulation_timing
        from src.environments_wrappers.ros2.sim_time import SimTime

        # One resolved timing for the environment yaml and cfg/physics (they must agree, see simulation_timing).
        self.timing = simulation_timing(
            cfg["environment"]["physics_dt"], cfg["environment"]["rendering_dt"], cfg["physics"]["physics_scene"].dt
        )
        logger.warning("Resolved simulation timing: %s", self.timing)
        self.sim = Simulation(
            physics_dt=self.timing["physics_dt"],
            rendering_dt=self.timing["rendering_dt"],
            physics_scene=cfg["physics"]["physics_scene"],
        )
        # The clock of the ROS /clock topic and of every sensor stamp (monotonic, survives timeline resets).
        self.sim_time = SimTime()

        set_moon_env_name(cfg["environment"]["name"])

        for i in range(100):
            self.sim.step()
        self.sim.reset()

        if cfg["environment"]["enforce_realtime"]:
            self.rate = Rate(dt=self.timing["rendering_dt"])
        else:
            self.rate = Rate(is_disabled=True)

        # Lab manager thread
        self.ROSEnvironmentManager = ROS2_EMF(
            cfg, is_simulation_alive=self.simulation_app.is_running, close_simulation=self.simulation_app.close
        )
        self.exec1 = Executor()
        self.exec1.add_node(self.ROSEnvironmentManager)
        self.exec1_thread = Thread(target=_spin, daemon=True, args=(self.exec1,))
        self.exec1_thread.start()
        # Robot manager thread
        self.ROSRobotManager = ROS_RobotManager(cfg["environment"]["robots_settings"])
        self.exec2 = Executor()
        self.exec2.add_node(self.ROSRobotManager)
        self.exec2_thread = Thread(target=_spin, daemon=True, args=(self.exec2,))
        self.exec2_thread.start()

        if self.ROSEnvironmentManager.get_wait_for_threads():
            self.simulation_app.add_wait(self.ROSEnvironmentManager.get_wait_for_threads())

        # Have you ever asked your self: "Is there a limit of topics one can subscribe to in ROS2?"
        # Yes "Josh" there is.
        # 24 topics. More than that and you won't reveive any messages.
        # Keep it in mind if you want to go crazy with the ROS2 calls to modify the sim...
        if "terrain_manager" in cfg["environment"].keys():
            self.terrain_manager_conf: TerrainManagerConf = cfg["environment"]["terrain_manager"]
            self.deform_delay = self.terrain_manager_conf.moon_yard.deformation_engine.delay
            self.enable_deformation = self.terrain_manager_conf.moon_yard.deformation_engine.enable
        else:
            self.enable_deformation = False

        # Preload the assets
        self.ROSRobotManager.RM.preload_robot(
            self.sim, get_height_func=self.ROSEnvironmentManager.EC.get_terrain_height
        )
        self.ROSEnvironmentManager.EC.add_robot_manager(self.ROSRobotManager.RM)
        if (
            isinstance(self.ROSEnvironmentManager.EC, StellarEngineEnvMixin)
            and self.ROSRobotManager.RM.robot.subsystems is not None
        ):
            # True for Lunaryard and LargeScale, False for Lunalab
            # subsystems uses sun directions to calculate views no matter if stellar engine is enabled (sun moves) or not
            # subsystems is only initialized for mission-specific robots (e.g. pragyaan); skip otherwise.
            self.ROSRobotManager.RM.robot.subsystems.set_sun_prim_path(
                self.ROSEnvironmentManager.EC.get_sun_prim_path()
            )

        # Ground truth for evaluation (never an input of the autonomy stack).
        self.gt_nodes = []
        robot_namespace = _env_str("ASTROBOT_ROBOT_NAMESPACE", "astrobot_0").strip("/")
        if hasattr(self.ROSEnvironmentManager.EC, "get_gt_terrain_data"):
            from src.environments_wrappers.ros2.gt_map_ros2 import ROS_GTMapPublisher
            from src.environments_wrappers.ros2.resource_map_ros2 import ROS_ResourceMapPublisher

            self.ROSGTMapPublisher = ROS_GTMapPublisher(
                self.ROSEnvironmentManager.EC,
                odom_topic=f"/{robot_namespace}/odom",
                map_topic="/gt/map",
                gt_pose_topic="/gt/base_link_pose",
                map_frame="gt_map",
                tf_publish_rate_hz=30.0,
                publish_tf=_env_bool("OMNILRS_GT_TF_ENABLED", True),
                pose_on_simulation_tick=_env_bool("OMNILRS_NATURAL_HOLDOUT", False)
                or _env_bool("OMNILRS_SELECTED_NAV", False),
                publish_grid_map=_env_bool("OMNILRS_GT_MAP_ENABLED", True),
            )
            self.ROSResourceMapPublisher = ROS_ResourceMapPublisher(
                self.ROSEnvironmentManager.EC,
                robot_namespace=robot_namespace,
                robot_name=robot_namespace,
                map_frame="gt_map",
                publish_rate_hz=1.0,
                sample_rate_hz=2.0,
            )
            for node in (self.ROSGTMapPublisher, self.ROSResourceMapPublisher):
                executor = Executor()
                executor.add_node(node)
                thread = Thread(target=_spin, daemon=True, args=(executor,))
                thread.start()
                self.gt_nodes.append((node, executor, thread))
        else:
            self.ROSGTMapPublisher = None

        for i in range(100):
            self.sim.step()
        self.sim.reset()

    def _start_streams(self) -> None:
        """Opt-in sensor streams and captures (environment variables), created once before the loop."""
        EC = self.ROSEnvironmentManager.EC
        self.physics_imu_shadow = None
        if _env_bool("OMNILRS_PHYSICS_IMU", False):
            from src.environments_wrappers.ros2.physics_imu_ros2 import PhysicsIMUShadow

            self.physics_imu_shadow = PhysicsIMUShadow(self.ROSRobotManager, self.sim, self.sim_time)
        self.stream = None
        if _env_bool("OMNILRS_NATURAL_HOLDOUT", False):
            from src.environments_wrappers.ros2.natural_holdout_capture import NaturalHoldoutCapture

            self.stream = NaturalHoldoutCapture(EC)
        if _env_bool("OMNILRS_SELECTED_NAV", False):
            if self.stream is not None:
                raise ValueError("selected nav stream is exclusive with captures")
            from src.environments_wrappers.ros2.selected_nav_stream import SelectedNavStream

            self.stream = SelectedNavStream(EC, self.sim)
        if _env_bool("OMNILRS_TERRAIN_GT_PROBE", False):
            from src.environments_wrappers.ros2.terrain_gt_probe import TerrainGTProbe

            self.stream = TerrainGTProbe(EC)
        self.viewport_follow = None
        if _env_bool("OMNILRS_VIEWPORT_FOLLOW", False):
            # Capture-only (GUI demo recordings): moves the viewport camera, nothing else.
            from src.environments_wrappers.ros2.viewport_follow import ViewportFollow

            self.viewport_follow = ViewportFollow(EC)
        self.demo_cameras = None
        if os.getenv("OMNILRS_DEMO_CAMS", "").strip():
            # Capture-only (headless demo recordings): extra render cameras, nothing else.
            from src.environments_wrappers.ros2.demo_camera import DemoCameras

            self.demo_cameras = DemoCameras(EC)

    def run_simulation(self) -> None:
        """
        Runs the simulation.
        """

        self._start_streams()
        stream = self.stream
        timed = getattr(stream, "timed_call", lambda name, function, *a, **kw: function(*a, **kw))
        capture_gt = getattr(self.ROSEnvironmentManager.EC, "capture_gt_robot_poses", None)
        self.timeline.play()
        # Opt-in test video (OMNILRS_ROBOT_VIDEO).
        video = RobotVideo(self.ROSRobotManager.RM)
        try:
            # rclpy.ok() turns False when ROS handles SIGINT/SIGTERM (rclpy on Jazzy also handles SIGTERM).
            while self.simulation_app.is_running() and rclpy.ok():
                self.rate.reset()
                before = getattr(stream, "pre_step", None)
                if before is not None:
                    timed("sensor_pre_step", before)
                timed("world_step", self.sim.step)
                if self.sim.is_playing():
                    did_reset = False

                    if self.sim.consume_restart():
                        logger.info("Timeline restarted: resetting the environment and robot")
                        self.sim.reset()
                        did_reset = True

                        if self.ROSRobotManager.RM.robot is not None:
                            self.ROSRobotManager.RM.robot.invalidate_articulation_api()

                        self.ROSEnvironmentManager.reset()
                        self.ROSRobotManager.reset()

                    if not did_reset:
                        # Must happen before periodic_update(), because LargeScale may call robot.get_pose().
                        if self.ROSRobotManager.RM.robot is not None:
                            self.ROSRobotManager.RM.robot.update_articulation_api()

                        # Ground truth and sensor streams read the state of the step that just finished, stamped
                        # with the clock the ROS bridge publishes.
                        stamp = self.sim_time.now()
                        if capture_gt is not None:
                            timed("gt_capture", capture_gt, stamp)
                            if self.ROSGTMapPublisher is not None:
                                timed("gt_publish", self.ROSGTMapPublisher.publish_captured_pose)
                            if self.viewport_follow is not None:
                                self.viewport_follow.tick()
                            if self.demo_cameras is not None:
                                timed("demo_cameras", self.demo_cameras.tick, stamp)
                        if stream is not None:
                            timed("capture_tick", stream.tick, stamp)

                        # Apply modifications to the lab only once the simulation step is finished.
                        # This is extremely important as modifying the stage during a simulation step
                        # will lead to a crash.
                        self.ROSEnvironmentManager.periodic_update(dt=self.sim.get_physics_dt())

                        self.ROSEnvironmentManager.apply_modifications()

                        if self.ROSEnvironmentManager.trigger_reset:
                            self.ROSRobotManager.reset()
                            self.ROSEnvironmentManager.trigger_reset = False

                            if self.ROSRobotManager.RM.robot is not None:
                                self.ROSRobotManager.RM.robot.invalidate_articulation_api()

                        self.ROSRobotManager.apply_modifications()
                        video.update()

                        if self.enable_deformation:
                            if self.sim.current_time_step_index >= (self.deform_delay * self.sim.get_physics_dt()):
                                self.ROSEnvironmentManager.EC.deform_terrain()
                            # self.ROSLabManager.EC.applyTerramechanics()
                if not self.ROSEnvironmentManager.monitor_thread_is_alive():
                    logger.debug("Destroying the ROS nodes")
                    self.ROSEnvironmentManager.destroy_node()
                    self.ROSRobotManager.destroy_node()
                    for node, _, _ in self.gt_nodes:
                        node.destroy_node()
                    logger.debug("Shutting down the ROS executors")
                    self.exec1.shutdown()
                    self.exec2.shutdown()
                    for _, executor, _ in self.gt_nodes:
                        executor.shutdown()
                    logger.debug("Joining the ROS threads")
                    self.exec1_thread.join()
                    self.exec2_thread.join()
                    for _, _, thread in self.gt_nodes:
                        thread.join()
                    logger.debug("Shutting down ROS2")
                    rclpy.shutdown()
                    break

                self.rate.sleep()
        finally:
            video.close()
        self.sim.stop()
        self.timeline.stop()
