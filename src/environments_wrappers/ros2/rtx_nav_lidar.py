"""RTX LiDAR with the navigation profile (OMNILRS_NAV_LIDAR=rtx).

A rotating LiDAR that sweeps during the scan: every point carries its own time. Isaac Sim publishes the
raw scan itself (RtxLidarROS2PublishPointCloud: x y z, intensity, timestamp, channel) on RAW_TOPIC; the
`rtx_lidar_driver` node of astrobot (C++) crops it and publishes the navigation topics
(/astrobot_0/lidar_selected/points and /chunks), the same ones the PhysX explicit-ray stream
(selected_nav_lidar.py) publishes when OMNILRS_NAV_LIDAR=physx. In rtx mode the PhysX stream keeps
running as a reference on /astrobot_0/lidar_physx/*.

- Profile and noise: cfg/sensors/selected_lidar_rtx.json (OMNILRS_RTX_LIDAR_PROFILE, OMNILRS_RTX_LIDAR_NOISE).
- Housing: the RTX LiDAR traces render geometry and its origin is inside the authored housing mesh, which
  blanks every beam. The mesh is hidden and replaced by a post and a cap that stay outside the beam fan
  (no collision).
"""
import json
import os

import numpy as np

from .rtx_lidar_profile import apply_profile, elevations, load_profile

RAW_TOPIC = os.getenv("OMNILRS_RTX_LIDAR_RAW_TOPIC", "/astrobot_0/lidar_rtx/raw")
PROFILE = os.getenv("OMNILRS_RTX_LIDAR_PROFILE", "/workspace/omnilrs/cfg/sensors/selected_lidar_rtx.json")
FRAME = "vlp16"

def replace_housing(stage, mount_path, lowest_deg, highest_deg):
    """Hide the authored housing and add a post and a cap outside the beam fan. Returns a record."""
    from pxr import Gf, UsdGeom

    hidden = []
    for child in stage.GetPrimAtPath(str(mount_path)).GetChildren():
        if child.IsA(UsdGeom.Imageable) and child.GetTypeName() in ("Mesh", "Xform", "Cylinder", "Cube"):
            UsdGeom.Imageable(child).MakeInvisible()
            hidden.append(child.GetName())
    # Post below the origin: inside the cone the lowest beam leaves free. Cap above the highest beam.
    post_top, post_bottom = -0.035, -0.19
    post_radius = 0.9 * abs(post_top) / np.tan(np.radians(abs(lowest_deg)))
    cap_radius, cap_height = 0.045, 0.02
    cap_bottom = 1.5 * cap_radius * np.tan(np.radians(max(highest_deg, 1.0)))
    parts = dict(post=(post_radius, post_top - post_bottom, 0.5 * (post_top + post_bottom)),
                 cap=(cap_radius, cap_height, cap_bottom + 0.5 * cap_height))
    for name, (radius, height, z) in parts.items():
        part = UsdGeom.Cylinder.Define(stage, f"{mount_path}/RtxHousing_{name}")
        part.CreateRadiusAttr(float(radius))
        part.CreateHeightAttr(float(height))
        part.CreateAxisAttr("Z")
        part.CreateDisplayColorAttr([Gf.Vec3f(0.12, 0.12, 0.13)])
        part.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, float(z)))
    return dict(hidden=hidden, parts={k: [round(float(v), 4) for v in p] for k, p in parts.items()})


class RtxNavLidar:
    def __init__(self, stage, mount_path, run):
        from isaacsim.sensors.experimental.rtx import Lidar, LidarSensor

        profile = load_profile(PROFILE, os.getenv("OMNILRS_RTX_LIDAR_NOISE") or None)
        elevation = np.sort(elevations(profile))
        housing = replace_housing(stage, mount_path, elevation[0], elevation[-1])
        lidar = Lidar.create(
            str(mount_path) + "/RtxLidar",
            config=profile["base_config"],
            aux_output_level="BASIC",
            attributes={
                "omni:sensor:Core:elementsCoordsType": "CARTESIAN",
                "omni:sensor:Core:outputFrameOfReference": "SENSOR",
            },
        )
        applied = apply_profile(stage.GetPrimAtPath(lidar.paths[0]), profile)
        self.sensor = LidarSensor(lidar, annotators=[])
        self.writer = self.sensor.attach_writer(
            "RtxLidarROS2PublishPointCloud", frameId=FRAME, nodeNamespace="", queueSize=10, topicName=RAW_TOPIC,
            outputIntensity=True, outputTimestamp=True, outputChannelId=True)
        # Header stamp on the monotonic simulation clock (the one /clock publishes), as Isaac's
        # ROS2RtxLidarHelper does it. The per-point timestamps stay on the sensor's own clock (time since
        # play); the driver relates the two.
        import omni.syntheticdata

        omni.syntheticdata.SyntheticData.Get().set_node_attributes(
            "IsaacReadSimulationTime", {"inputs:resetOnStop": False}, str(self.sensor.render_product.GetPath()))
        with (run / "rtx_lidar.json").open("x") as stream:
            json.dump(dict(raw_topic=RAW_TOPIC, frame=FRAME, profile=PROFILE, applied=applied,
                           noise_level=profile["noise_level"], noise=profile["noise"], housing=housing),
                      stream, indent=2)
        print(f"RTX_LIDAR raw scans on {RAW_TOPIC} noise={profile['noise_level']} housing={housing}", flush=True)
