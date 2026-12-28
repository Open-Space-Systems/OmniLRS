"""Opt-in RTX LiDAR probe on the navigation LiDAR mount (OMNILRS_RTX_PROBE=true); publishes nothing.

Answers one question: what does Isaac Sim's RTX LiDAR return in this world, next to the PhysX explicit-ray
sensor of the nav stream? It creates an RTX LiDAR as an identity child of the same mount and writes its first
frames (sensor frame, with per-point time offsets) to <run>/rtx_probe/. The comparison is done offline
(astrobot-lab research/tools/compare_rtx_probe.py). Not a sensor of the autonomy stack.
"""
import json
import os

import numpy as np

FRAMES = int(os.getenv("OMNILRS_RTX_PROBE_FRAMES", "40"))
CONFIG = os.getenv("OMNILRS_RTX_PROBE_CONFIG", "Example_Rotary")


class RtxLidarProbe:
    def __init__(self, mount_path, run):
        import omni.replicator.core as rep
        from isaacsim.sensors.experimental.rtx import Lidar, LidarSensor, parse_generic_model_output_data
        from omni.replicator.core import Writer

        out = run / "rtx_probe"
        out.mkdir()
        self.path = str(mount_path) + "/RtxProbe"
        static = os.getenv("OMNILRS_RTX_PROBE_STATIC", "")
        translations = None
        if static:
            # Diagnostic: a sensor fixed in the world ("x,y,z") instead of on the robot.
            self.path = "/RtxProbeStatic"
            translations = np.array([float(v) for v in static.split(",")])
        if not static:
            # The sensor origin is inside the LiDAR housing mesh. The RTX LiDAR traces render geometry (the
            # PhysX sensor traces colliders), so the housing would return at centimetres and blank every beam.
            import omni.usd
            from pxr import UsdGeom

            stage = omni.usd.get_context().get_stage()
            hidden = []
            for child in stage.GetPrimAtPath(str(mount_path)).GetChildren():
                if child.IsA(UsdGeom.Imageable) and child.GetTypeName() in ("Mesh", "Xform", "Cylinder", "Cube"):
                    UsdGeom.Imageable(child).MakeInvisible()
                    hidden.append(f"{child.GetName()}:{child.GetTypeName()}")
            print(f"RTX_PROBE hid housing prims under {mount_path}: {hidden}", flush=True)
        lidar = Lidar.create(
            self.path,
            config=CONFIG,
            translations=translations,
            aux_output_level="BASIC",
            attributes={
                "omni:sensor:Core:elementsCoordsType": "CARTESIAN",
                "omni:sensor:Core:outputFrameOfReference": "SENSOR",
            },
        )
        self.applied = None
        profile_path = os.getenv("OMNILRS_RTX_PROBE_PROFILE", "")
        if profile_path:
            import omni.usd

            from .rtx_lidar_profile import apply_profile, load_profile

            prim = omni.usd.get_context().get_stage().GetPrimAtPath(lidar.paths[0])
            profile = load_profile(profile_path, os.getenv("OMNILRS_RTX_PROBE_NOISE") or None)
            self.applied = dict(apply_profile(prim, profile), noise_level=profile["noise_level"])
            print(f"RTX_PROBE profile {profile_path} noise={profile['noise_level']}", flush=True)
        self.sensor = LidarSensor(lidar, annotators=[])
        probe = self
        self.count = 0
        self.calls = 0

        class ProbeWriter(Writer):
            def __init__(self):
                self.data_structure = "renderProduct"
                self.annotators = [rep.annotators.get("GenericModelOutput")]

            def write(self, data):
                probe.calls += 1
                if probe.calls in (1, 200):
                    print(f"RTX_PROBE write call {probe.calls}: keys={list(data.keys())[:6]} frames={probe.count}",
                          flush=True)
                if probe.count >= FRAMES:
                    return
                for rp_data in data.get("renderProducts", {}).values():
                    raw = rp_data.get("GenericModelOutput")
                    if isinstance(raw, dict):
                        raw = raw.get("data")
                    gmo = parse_generic_model_output_data(raw)
                    n = int(gmo.numElements)
                    if probe.calls in (1, 30, 200, 600):
                        size = getattr(raw, "nbytes", None) if raw is not None else None
                        print(f"RTX_PROBE call {probe.calls}: keys={list(rp_data.keys())} raw={type(raw).__name__} "
                              f"bytes={size} elements={n} stamp={getattr(gmo, 'timestampNs', None)}", flush=True)
                    if n == 0:
                        continue
                    np.savez_compressed(
                        out / f"frame_{probe.count:04d}.npz",
                        points=np.column_stack((gmo.x, gmo.y, gmo.z))[:n].astype(np.float32),
                        offsets_ns=np.asarray(gmo.timeOffsetNs)[:n].astype(np.int64),
                        intensity=np.asarray(gmo.scalar)[:n].astype(np.float32),
                        stamp_ns=np.int64(gmo.timestampNs),
                    )
                    probe.count += 1
                    if probe.count == FRAMES:
                        print(f"RTX_PROBE wrote {FRAMES} frames to {out}", flush=True)

        rep.WriterRegistry.register(ProbeWriter)
        self.writer = self.sensor.attach_writer("ProbeWriter")
        with (out / "probe.json").open("x") as stream:
            json.dump(dict(profile=self.applied, config=CONFIG, path=self.path, frames=FRAMES, frame="sensor (identity child of the mount)"),
                      stream, indent=2)
        print(f"RTX_PROBE created {self.path} config={CONFIG}", flush=True)
