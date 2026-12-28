"""Simulation clock shared by ground truth and the sensor streams.

The monotonic simulation time does not reset when the timeline stops; it is the time the ROS 2
clock publisher of the robot USD publishes (IsaacReadSimulationTime, resetOnStop=false). Isaac Sim
5.1 exposed it on the core nodes interface; 6.x moved it to the simulation manager interface.
"""


class SimTime:
    def __init__(self):
        from isaacsim.core.simulation_manager.impl.extension import acquire_simulation_manager_interface

        self.interface = acquire_simulation_manager_interface()

    def now(self) -> float:
        """Monotonic simulation time in seconds."""
        return float(self.interface.get_simulation_time_monotonic())

    def since_play(self) -> float:
        """Simulation time in seconds since the timeline last started (resets on stop)."""
        return float(self.interface.get_simulation_time())

    # Name used by the Isaac Sim 5.1 interface; kept for the capture tools.
    get_sim_time_monotonic = now
