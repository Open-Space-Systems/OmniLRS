"""Selected LiDAR for navigation runs: one Generic ray sensor, two streams; never drives.

Self-contained nav subset of selected_lidar_capture.SelectedLidar (no stationary audit, no
provenance hashing, no native archive). The pattern, window assembly and wire formats are
copied verbatim from the research tooling that produced the validated runs:

  local_terrain/ray_design.py     selected_setup, validate_elevations, native_pattern_indices
  local_terrain/self_filter.py    chassis_returns
  native_chunk_transport.py       FIELDS/DTYPE, acquisition_stamp_ns, encode, message
  generic_lidar_adapter.py        FIELDS/DTYPE, ASSOCIATION_POLICY, NativeWindow, message

Outputs:
  /astrobot_0/lidar_selected/points  timed 32-byte PointCloud2, six native ticks per window (GLIM)
  native chunks (40-byte PointCloud2 per native tick, capture id + sequence) for the terrain node
"""
import os
import json
from pathlib import Path
import re

import numpy as np

PROFILE_NAME = "selected_optical_v2"
PROFILE_PATH = Path(__file__).resolve().parents[3] / "cfg" / "sensors" / "selected_lidar_optical.json"
# OMNILRS_NAV_LIDAR=rtx: the RTX LiDAR and its driver own the navigation topics; this stream stays on as a
# reference under lidar_physx.
NAV_LIDAR = os.getenv("OMNILRS_NAV_LIDAR", "physx")
if NAV_LIDAR not in ("physx", "rtx"):
    raise ValueError("OMNILRS_NAV_LIDAR must be physx or rtx")
TOPIC = "/astrobot_0/lidar_selected/points" if NAV_LIDAR == "physx" else "/astrobot_0/lidar_physx/points"


# ---- local_terrain/ray_design.py -------------------------------------------------------------
def selected_setup(path):
    """The user-selected development geometry; never silently inherit old tilt."""
    setup = json.loads(Path(path).read_text())
    if setup["schema"] != "selected_single_lidar_v1" or setup["mount_rpy_deg"] != [0, 0, 0]:
        raise ValueError("selected setup requires explicit level mount")
    elevations = np.concatenate([np.linspace(start, end, count) for start, end, count in setup["elevation_bands_deg"]])
    validate_elevations(elevations)
    return setup, elevations


def validate_elevations(value):
    value = np.asarray(value, float)
    if (
        value.shape != (32,)
        or not np.isfinite(value).all()
        or len(np.unique(value)) != 32
        or np.any(np.abs(value) >= 90)
    ):
        raise ValueError("32 distinct finite elevations strictly between -90 and 90 degrees required")
    return value


def native_pattern_indices(azimuth, zenith, expected_azimuth, elevations):
    """Associate native angle identities to the supplied table, never fit poses.

    Reject foreign/stale tables instead of dropping mismatched samples. Angles
    must preserve the supplied [-pi, pi) convention; no blind frame correction.
    """
    a, z, expected = [np.asarray(v, float) for v in (azimuth, zenith, expected_azimuth)]
    elevation = validate_elevations(elevations)
    if a.ndim != 1 or not len(a) or a.shape != z.shape or not np.isfinite([a, z]).all():
        raise ValueError("finite matching nonempty native angle arrays required")
    if expected.ndim != 1 or not len(expected) or not np.isfinite(expected).all() or np.any(np.diff(expected) <= 0):
        raise ValueError("strictly increasing finite azimuth table required")
    right = np.clip(np.searchsorted(expected, a), 0, len(expected) - 1)
    left = np.maximum(right - 1, 0)
    columns = np.where(np.abs(a - expected[left]) < np.abs(a - expected[right]), left, right)
    difference = np.abs(z[:, None] + np.deg2rad(elevation))
    rings = difference.argmin(axis=1)
    if np.max(np.abs(a - expected[columns])) > 1e-6 or difference[np.arange(len(z)), rings].max() > 1e-6:
        raise ValueError("native angles disagree with supplied pattern; possible stale sensor queue")
    return columns * 32 + rings


# ---- local_terrain/self_filter.py ------------------------------------------------------------
def chassis_returns(points, setup):
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("finite sensor-local XYZ required")
    bounds = setup.get("chassis_exclusion_base_aabb_m")
    if bounds is None:
        return np.zeros(len(points), dtype=bool)
    bounds = np.asarray(bounds, float)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[0] >= bounds[1]):
        raise ValueError("invalid chassis exclusion bounds")
    if setup["mount_rpy_deg"] != [0, 0, 0]:
        raise ValueError("chassis filter requires explicitly level sensor calibration")
    base = points + np.asarray(setup["base_from_lidar_translation_m"])
    return np.all((base >= bounds[0]) & (base <= bounds[1]), axis=1)


# ---- native_chunk_transport.py (terrain input, 40 bytes/return) ------------------------------
CHUNK_FIELDS = (
    ("x", 0, 7, 1),
    ("y", 4, 7, 1),
    ("z", 8, 7, 1),
    ("depth", 12, 7, 1),
    ("intensity", 16, 2, 1),
    ("sequence", 20, 6, 1),
    ("capture_uuid", 24, 2, 16),
)
CHUNK_DTYPE = np.dtype(
    dict(
        names=[f[0] for f in CHUNK_FIELDS],
        formats=["<f4", "<f4", "<f4", "<f4", "u1", "<u4", ("u1", 16)],
        offsets=[f[1] for f in CHUNK_FIELDS],
        itemsize=40,
    )
)
CHUNK_MAX_POINTS = 100_000
FRAME = "vlp16"


def acquisition_stamp_ns(stamp):
    """Match Isaac 5.1 Ros2ClockMessageImpl's int64(timeStamp * 1e9).

    This quantizes the native acquisition time; it does not relabel a scan with
    callback/receipt time. Rounding upward can put a scan 1 ns past its own clock.
    """
    if not np.isfinite(stamp) or not 0 <= stamp < 2**31:
        raise ValueError("invalid native acquisition time")
    return int(stamp * 1e9)


def encode_chunk(capture, sequence, points, depths, intensities):
    if not isinstance(capture, str) or not re.fullmatch(r"revision-[0-9a-f]{32}", capture):
        raise ValueError("invalid native capture identity")
    if type(sequence) is not int or not 0 <= sequence < 2**32:
        raise ValueError("invalid native sequence")
    points, depths, intensities = map(np.asarray, (points, depths, intensities))
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or not 0 < len(points) <= CHUNK_MAX_POINTS
        or depths.shape != (len(points),)
        or intensities.shape != (len(points),)
        or not np.isfinite(points).all()
        or not np.isfinite(depths).all()
        or intensities.dtype != np.uint8
    ):
        raise ValueError("invalid native return arrays")
    result = np.zeros(len(points), dtype=CHUNK_DTYPE)
    for i, name in enumerate(("x", "y", "z")):
        result[name] = points[:, i]
    result["depth"], result["intensity"], result["sequence"] = depths, intensities, sequence
    result["capture_uuid"] = np.frombuffer(bytes.fromhex(capture[9:]), dtype=np.uint8)
    return result.tobytes()


def chunk_message(capture, sequence, stamp_ns, points, depths, intensities):
    from sensor_msgs.msg import PointCloud2, PointField

    if type(stamp_ns) is not int or not 0 <= stamp_ns < 2**31 * 10**9:
        raise ValueError("invalid native acquisition stamp")
    payload = encode_chunk(capture, sequence, points, depths, intensities)
    cloud = PointCloud2()
    cloud.header.frame_id = FRAME
    cloud.header.stamp.sec, cloud.header.stamp.nanosec = divmod(stamp_ns, 10**9)
    cloud.height, cloud.width = 1, len(points)
    cloud.fields = [PointField(name=n, offset=o, datatype=t, count=c) for n, o, t, c in CHUNK_FIELDS]
    cloud.is_bigendian, cloud.is_dense = False, True
    cloud.point_step, cloud.row_step, cloud.data = 40, len(payload), payload
    return cloud


# ---- generic_lidar_adapter.py (GLIM input, 32 bytes/point) -----------------------------------
# Small PhysX XYZ-versus-range differences are measurement diagnostics, not
# transport failures. User-approved replacement of the former 1 mm cutoff.
# Keep a gross corruption check; no point correction, filtering or retiming.
ASSOCIATION_POLICY = dict(version=2, diagnostic_m=0.001, gross_error_m=0.05, raw_points_unchanged=True)

WINDOW_FIELDS = (
    ("x", 0, 7, 1),
    ("y", 4, 7, 1),
    ("z", 8, 7, 1),
    ("intensity", 12, 7, 1),
    ("time", 16, 8, 1),
    ("ring", 24, 4, 1),
    ("beam_id", 28, 6, 1),
)
WINDOW_DTYPE = np.dtype(
    dict(
        names=[f[0] for f in WINDOW_FIELDS],
        formats=["<f4", "<f4", "<f4", "<f4", "<f8", "<u2", "<u4"],
        offsets=[f[1] for f in WINDOW_FIELDS],
        itemsize=32,
    )
)


class NativeWindow:
    """Bounded, fail-sticky assembler: a rejected tick invalidates the stream."""

    def __init__(self, setup_path, *, timestamp_policy="nearest_ns_v1"):
        if timestamp_policy not in ("nearest_ns_v1", "isaac_clock_ns_v2"):
            raise ValueError("unknown native timestamp policy")
        self.timestamp_policy = timestamp_policy
        self.setup, self.elevations = selected_setup(setup_path)
        self.azimuth = self.setup["horizontal_start_rad"] + np.arange(self.setup["horizontal_columns"]) * np.deg2rad(
            self.setup["horizontal_resolution_deg"]
        )
        self.next_sequence = 0
        self.previous_stamp = None
        self.previous_beam = None
        self.pending = []
        self.failed = False
        self.closed = False
        self.association_diagnostics = dict(ticks=0, hits=0, hits_over_1mm=0, max_residual_m=0.0)

    def stamp_ns(self, stamp):
        # Historical offline fixtures keep their original nearest-ns encoding.
        return acquisition_stamp_ns(stamp) if self.timestamp_policy == "isaac_clock_ns_v2" else round(stamp * 1e9)

    def push(self, sequence, stamp, points, depth, intensity, azimuth, zenith):
        if self.failed or self.closed:
            raise ValueError("native window is invalidated")
        try:
            return self._push(sequence, stamp, points, depth, intensity, azimuth, zenith)
        except Exception:
            self.failed = True
            self.pending.clear()
            raise

    def _push(self, sequence, stamp, points, depth, intensity, azimuth, zenith):
        if type(sequence) is not int or sequence != self.next_sequence:
            raise ValueError("native sequence gap/duplicate")
        if not np.isfinite(stamp) or stamp < 0 or stamp >= 2**31:
            raise ValueError("invalid native stamp")
        if self.previous_stamp is not None and abs(stamp - self.previous_stamp - 1 / 60) > 1e-7:
            raise ValueError("native time gap/reset; do not retime or join epochs")
        points, depth, intensity, azimuth, zenith = map(np.asarray, (points, depth, intensity, azimuth, zenith))
        n = len(points)
        if (
            n != 10661
            or points.shape != (n, 3)
            or any(v.shape != (n,) for v in (depth, intensity, azimuth, zenith))
            or not all(np.isfinite(v).all() for v in (points, depth, intensity, azimuth, zenith))
            or np.any(depth < 0)
            or not np.isin(intensity, [0, 255]).all()
        ):
            raise ValueError("invalid native sample count/arrays")
        ids = native_pattern_indices(azimuth, zenith, self.azimuth, self.elevations)
        revolution = self.setup["horizontal_columns"] * 32
        if not (np.diff(ids) % revolution == 1).all() or (
            self.previous_beam is not None and ids[0] != (self.previous_beam + 1) % revolution
        ):
            raise ValueError("native beam gap/reorder/duplicate")
        directions = np.column_stack(
            [np.cos(azimuth) * np.cos(zenith), np.sin(azimuth) * np.cos(zenith), -np.sin(zenith)]
        )
        hit = intensity > 0
        residual = np.linalg.norm(points[hit] - directions[hit] * depth[hit, None], axis=1)
        maximum = float(np.max(residual, initial=0))
        diagnostic = self.association_diagnostics
        diagnostic["ticks"] += 1
        diagnostic["hits"] += int(hit.sum())
        diagnostic["hits_over_1mm"] += int(np.count_nonzero(residual > ASSOCIATION_POLICY["diagnostic_m"]))
        diagnostic["max_residual_m"] = max(diagnostic["max_residual_m"], maximum)
        if maximum > ASSOCIATION_POLICY["gross_error_m"]:
            raise ValueError("gross native local XYZ/ray association mismatch (>5 cm)")
        valid = hit & (depth > self.setup["min_range_m"] + 1e-5) & (depth < self.setup["max_range_m"])
        valid &= ~chassis_returns(points, self.setup)
        # GLIM receives valid hits, without GT geometry, fitted transforms, smoothing or guessed beam times.
        rows = np.zeros(int(valid.sum()), dtype=WINDOW_DTYPE)
        for axis, name in enumerate(("x", "y", "z")):
            rows[name] = points[valid, axis]
        rows["intensity"], rows["ring"], rows["beam_id"] = intensity[valid], ids[valid] % 32, ids[valid]
        self.pending.append((stamp, sequence, rows, n))
        self.next_sequence += 1
        self.previous_stamp = stamp
        self.previous_beam = int(ids[-1])
        if len(self.pending) < 6:
            return None
        first_ns = self.stamp_ns(self.pending[0][0])
        for acquired, _, data, _ in self.pending:
            data["time"] = (self.stamp_ns(acquired) - first_ns) / 1e9
        # NumPy 1.26+ repacks structured concatenate outputs, dropping the two
        # padding bytes before beam_id (32 -> 30 bytes). ROS still advertises
        # point_step=32, so that silently corrupts XYZ/time and lets C++ readers
        # run beyond the payload. Allocate the wire dtype explicitly; zero padding
        # also makes payload hashes deterministic across environments.
        merged = np.zeros(sum(len(entry[2]) for entry in self.pending), dtype=WINDOW_DTYPE)
        offset = 0
        for _, _, data, _ in self.pending:
            merged[offset : offset + len(data)] = data
            offset += len(data)
        if not len(merged):
            raise ValueError("empty GLIM window")
        result = dict(
            stamp_ns=first_ns,
            last_tick_ns=self.stamp_ns(stamp),
            end_ns=first_ns + round(float(merged["time"].max()) * 1e9),
            sequences=[entry[1] for entry in self.pending],
            native_stamps=[entry[0] for entry in self.pending],
            native_samples=sum(entry[3] for entry in self.pending),
            points=len(merged),
            data=merged.tobytes(),
            moving_qualified=False,
        )
        self.pending.clear()
        return result


def window_message(window):
    validate_wire_payload(window)
    from sensor_msgs.msg import PointCloud2, PointField

    msg = PointCloud2()
    msg.header.frame_id = "vlp16"
    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(window["stamp_ns"], 10**9)
    msg.height, msg.width = 1, window["points"]
    msg.fields = [PointField(name=n, offset=o, datatype=t, count=c) for n, o, t, c in WINDOW_FIELDS]
    msg.is_bigendian, msg.is_dense = False, True
    msg.point_step, msg.row_step, msg.data = 32, 32 * msg.width, window["data"]
    return msg


def validate_wire_payload(window):
    """Reject schema/stride drift before passing unchecked bytes to ROS/C++."""
    if (
        type(window["points"]) is not int
        or not 0 < window["points"] <= 63966
        or len(window["data"]) != window["points"] * WINDOW_DTYPE.itemsize
    ):
        raise ValueError("native window payload does not match declared 32-byte wire stride")


# ---- sensor (nav subset of selected_lidar_capture.SelectedLidar) -----------------------------
class SelectedNavLidar:
    def __init__(self, owner, robot, legacy, mount):
        import omni.kit.commands
        import omni.graph.core as og
        from isaacsim.sensors.physx import _range_sensor
        from sensor_msgs.msg import PointCloud2
        from rclpy.qos import qos_profile_sensor_data
        from pxr import UsdGeom

        self.owner, self.run = owner, owner.run
        # Prim identity is static; pose values are NOT (re-traversing per tick churns the heap).
        self.base_prim = mount.GetParent()
        if any(abs(dt - 1 / 60) > 1e-9 for dt in (owner.sim.get_physics_dt(), owner.sim.get_rendering_dt())):
            raise ValueError("selected native profile requires one render per 60 Hz physics tick")
        graph = owner.stage.GetPrimAtPath(robot.robot_path + "/Graphs/ROS_LiDAR")
        if not graph or str(legacy.GetParent().GetPath()) != str(mount.GetPath()):
            raise ValueError("cannot identify legacy sensor/graph for exclusive replacement")
        # A compiled OmniGraph can keep executing after USD SetActive(False). Disconnect its
        # execution edge before deactivating the old sensor.
        graph_path = str(graph.GetPath())
        source = og.Controller.attribute(graph_path + "/on_playback_tick.outputs:tick")
        target = og.Controller.attribute(graph_path + "/isaac_read_lidar_point_cloud_node.inputs:execIn")
        if not source.is_valid() or not target.is_valid():
            raise ValueError("legacy LiDAR execution attributes missing")
        og.Controller.disconnect(source, target)
        graph.SetActive(False)
        legacy.SetActive(False)
        self.path = str(mount.GetPath()) + "/SelectedGeneric"
        self.adapter = NativeWindow(PROFILE_PATH, timestamp_policy="isaac_clock_ns_v2")
        setup = self.adapter.setup
        self.expected_mount = np.eye(4)
        self.expected_mount[:3, 3] = setup["base_from_lidar_translation_m"]
        success, sensor = omni.kit.commands.execute(
            "RangeSensorCreateGeneric",
            path=self.path,
            parent=None,
            min_range=setup.get("raycast_min_range_m", setup["min_range_m"]),
            max_range=setup["max_range_m"],
            sampling_rate=setup["horizontal_columns"] * 32 * setup["rotation_hz"],
            draw_points=False,
            draw_lines=False,
        )
        if not success or not sensor:
            raise ValueError("selected Generic sensor creation failed")
        self.prim = sensor.GetPrim()
        UsdGeom.Xformable(self.prim).ClearXformOpOrder()  # Identity child of the measured vlp16 mount.
        self.sensor_attributes = {a.GetName(): str(a.Get()) for a in self.prim.GetAttributes()}  # read by _pose
        self.api = _range_sensor.acquire_generic_sensor_interface()
        aa, zz = np.meshgrid(self.adapter.azimuth, -np.deg2rad(self.adapter.elevations), indexing="ij")
        self.pattern = np.tile(np.stack([aa.ravel(), zz.ravel()]), (1, 4)).astype(np.float32)
        self.publish = owner.node.create_publisher(PointCloud2, TOPIC, qos_profile_sensor_data)
        self.warmup = 6
        self.latest = None
        self.window_log = (self.run / "selected_windows.jsonl").open("x", buffering=1)
        with (self.run / "selected_sensor.json").open("x") as stream:
            json.dump(dict(profile=PROFILE_NAME, setup=setup, native_association_policy=ASSOCIATION_POLICY,
                           timestamp_policy=self.adapter.timestamp_policy, sensor_path=self.path,
                           legacy_sensor_active=legacy.IsActive(), legacy_graph_active=graph.IsActive()),
                      stream, indent=2)

    def pre_step(self):
        if self.api.send_next_batch(self.path):
            self.api.set_next_batch_rays(self.path, self.pattern)

    def tick(self, stamp, pose):
        if self.warmup:
            self.warmup -= 1
            return
        if not np.allclose(pose["base_from_lidar"], self.expected_mount, atol=1e-5, rtol=0):
            raise ValueError("selected LiDAR mount changed")
        api, path = self.api, self.path
        arrays = [
            np.asarray(getattr(api, method)(path)).copy().reshape(shape)
            for method, shape in (
                ("get_point_cloud_data", (-1, 3)),
                ("get_linear_depth_data", (-1,)),
                ("get_intensity_data", (-1,)),
                ("get_azimuth_data", (-1,)),
                ("get_zenith_data", (-1,)),
            )
        ]
        if int(api.get_num_samples_ticked(path)) != len(arrays[0]):
            raise ValueError("native Generic tick count disagrees with returned arrays")
        sequence = self.adapter.next_sequence
        window = self.adapter.push(sequence, stamp, *arrays)  # fail-sticky; the owner records the fault
        self.latest = (stamp, sequence, arrays)
        if window is not None:
            self.publish.publish(window_message(window))
            self.window_log.write(json.dumps({k: v for k, v in window.items() if k != "data"}) + "\n")
