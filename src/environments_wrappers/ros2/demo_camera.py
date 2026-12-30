"""Capture-only render cameras for demo videos (never gates). Headless: no GUI window, no screen grab.

Enabled with OMNILRS_DEMO_CAMS, a JSON list of cameras, e.g.
  [{"name": "follow", "mode": "follow", "offset": [-4.5, -5.5, 3.2], "hz": 10},
   {"name": "overview", "mode": "static", "eye": [28, 6, 14], "target": [16, 16, 0], "hz": 2}]
Keys: name, mode (follow | static), size [w, h] (default 1920x1080), hz (sim-time capture rate, default 10),
focal_mm (default 18), h_aperture_mm (default 36), depth_ds (save z-depth downsampled by this factor, 0 = off), follow: offset [dx, dy, dz] (eye relative to the rover),
target_dz (default 0.3), smooth (per-step low-pass weight, default 0.02); static: eye, target;
chase: behind the rover along its smoothed direction of travel: chase [back, side, up] (default [6, 1.5, 3.5]),
lead (look-ahead, m, default 2), yaw_smooth (per-step low-pass weight of the travel direction, default 0.006).
Frames go to $OMNILRS_DEMO_CAMS_DIR (default $OMNILRS_RUN_DIR/demo_cams)/<name>/NNNNNN.jpg with one line per
frame in <name>/frames.jsonl: sim time, eye, target (world frame, Z up), the lens and the rover's GT pose, so overlays can be
projected exactly in post. The cameras are USD camera prims with no geometry: the world, the sensors and the
physics are untouched; only extra rendering load is added.
"""
import json
import os
import queue
import threading

import numpy as np


class _Writer(threading.Thread):
    def __init__(self, directory):
        super().__init__(daemon=True)
        self.dir = directory
        os.makedirs(directory, exist_ok=True)
        self.q = queue.Queue(maxsize=64)
        self.index = open(os.path.join(directory, "frames.jsonl"), "a", buffering=1)
        self.start()

    def run(self):
        from PIL import Image

        while True:
            item = self.q.get()
            if item is None:
                return
            n, rgba, depth, meta = item
            Image.fromarray(rgba[:, :, :3]).save(os.path.join(self.dir, f"{n:06d}.jpg"), quality=92)
            if depth is not None:
                np.savez_compressed(os.path.join(self.dir, f"{n:06d}_depth.npz"), depth=depth)
            self.index.write(json.dumps(meta) + "\n")


class _Cam:
    def __init__(self, spec, stage, root):
        import omni.replicator.core as rep
        from pxr import Gf, UsdGeom

        self.name = spec["name"]
        self.mode = spec.get("mode", "follow")
        self.w, self.h = spec.get("size", [1920, 1080])
        self.period = 1.0 / float(spec.get("hz", 10.0))
        self.focal = float(spec.get("focal_mm", 18.0))
        self.h_ap = float(spec.get("h_aperture_mm", 36.0))
        self.offset = np.array(spec.get("offset", [-4.5, -5.5, 3.2]), dtype=float)
        self.target_dz = float(spec.get("target_dz", 0.3))
        self.alpha = min(max(float(spec.get("smooth", 0.02)), 1e-4), 1.0)
        self.eye = np.array(spec.get("eye", [0.0, 0.0, 10.0]), dtype=float)
        self.target = np.array(spec.get("target", [0.0, 0.0, 0.0]), dtype=float)
        self.path = f"/DemoCams/{self.name}"
        cam = UsdGeom.Camera.Define(stage, self.path)
        cam.CreateFocalLengthAttr(self.focal)
        cam.CreateHorizontalApertureAttr(self.h_ap)
        cam.CreateVerticalApertureAttr(self.h_ap * self.h / self.w)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 500.0))
        self.rp = rep.create.render_product(self.path, (self.w, self.h))
        self.annot = rep.AnnotatorRegistry.get_annotator("rgb")
        self.annot.attach([self.rp])
        self.depth_ds = int(spec.get("depth_ds", 0))  # > 0: also save z-depth (m) downsampled by this factor
        self.dannot = None
        if self.depth_ds > 0:
            self.dannot = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
            self.dannot.attach([self.rp])
        self.writer = _Writer(os.path.join(root, self.name))
        self.chase = np.array(spec.get("chase", [6.0, 1.5, 3.5]), dtype=float)
        self.lead = float(spec.get("lead", 2.0))
        self.yaw_alpha = min(max(float(spec.get("yaw_smooth", 0.006)), 1e-4), 1.0)
        self.heading = None  # chase: smoothed unit direction of travel (xy)
        self.prev = None
        self.follow = None
        self.next_t = None
        self.n = 0
        self.rover = None
        self.shown = None  # pose of the frame being rendered (annotator data lags the pose by one step)
        print(f"DEMO_CAM {self.name} mode={self.mode} {self.w}x{self.h} hz={1 / self.period:g} -> {self.writer.dir}", flush=True)

    def pose(self, rover, quat=None):
        if self.mode == "chase" and rover is not None:
            if self.follow is None:
                self.follow = rover.copy()
                yaw = 0.0
                if quat is not None:  # x, y, z, w
                    x, y, z, w = quat
                    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
                self.heading = np.array([np.cos(yaw), np.sin(yaw)])
            else:
                self.follow += self.alpha * (rover - self.follow)
                step = rover[:2] - self.prev[:2]
                n = float(np.hypot(*step))
                if n > 1e-4:  # moving: turn toward the direction of travel (in-place turns do not swing the camera)
                    self.heading += self.yaw_alpha * (step / n - self.heading)
                    self.heading /= max(float(np.hypot(*self.heading)), 1e-6)
            self.prev = rover.copy()
            h = np.array([self.heading[0], self.heading[1], 0.0])
            side = np.array([-self.heading[1], self.heading[0], 0.0])
            base = self.follow + np.array([0.0, 0.0, self.target_dz])
            back, lateral, up = self.chase
            return base - back * h + lateral * side + np.array([0.0, 0.0, up]), base + self.lead * h
        if self.mode == "follow" and rover is not None:
            if self.follow is None:
                self.follow = rover.copy()
            else:
                self.follow += self.alpha * (rover - self.follow)
            target = self.follow + np.array([0.0, 0.0, self.target_dz])
            return target + self.offset, target
        return self.eye, self.target

    def tick(self, set_view, sim_t, rover, quat):
        eye, target = self.pose(rover, quat)
        if self.next_t is None:
            self.next_t = sim_t
        if self.shown is not None and sim_t >= self.next_t:
            data = self.annot.get_data()
            if data is not None and getattr(data, "size", 0) and data.shape[0] == self.h:
                meta = dict(n=self.n, t=round(sim_t, 4), eye=self.shown[0].round(4).tolist(), target=self.shown[1].round(4).tolist(),
                            w=self.w, h=self.h, focal_mm=self.focal, h_aperture_mm=self.h_ap,
                            rover=None if self.rover is None else self.rover[0], rover_q=None if self.rover is None else self.rover[1])
                depth = None
                if self.dannot is not None:
                    d = self.dannot.get_data()
                    if d is not None and getattr(d, "size", 0):
                        k = self.depth_ds
                        d = np.asarray(d, dtype=np.float32)[: self.h // k * k, : self.w // k * k]
                        d = np.where(np.isfinite(d), d, 1e4)
                        depth = d.reshape(self.h // k, k, self.w // k, k).min(axis=(1, 3)).astype(np.float16)
                        meta["depth_ds"] = k
                try:
                    self.writer.q.put_nowait((self.n, np.array(data, copy=True), depth, meta))
                    self.n += 1
                except queue.Full:
                    pass
                self.next_t += self.period
                if self.next_t < sim_t:
                    self.next_t = sim_t + self.period
        set_view(eye=eye, target=target, camera_prim_path=self.path)
        self.shown = (np.array(eye, dtype=float), np.array(target, dtype=float))
        self.rover = None if rover is None else (np.round(rover, 4).tolist(), np.round(quat, 5).tolist())


class DemoCameras:
    def __init__(self, lab_controller):
        import omni.usd
        from .camera_view import set_camera_view

        self._set_view = set_camera_view
        self._lc = lab_controller
        specs = json.loads(os.environ["OMNILRS_DEMO_CAMS"])
        root = os.getenv("OMNILRS_DEMO_CAMS_DIR") or os.path.join(os.getenv("OMNILRS_RUN_DIR", "/tmp"), "demo_cams")
        stage = omni.usd.get_context().get_stage()
        self._cams = [_Cam(spec, stage, root) for spec in specs]
        # Capture only: renderer settings for the video, a JSON object of carb setting -> value.
        extra = os.getenv("OMNILRS_RENDER_SETTINGS", "").strip()
        if extra:
            import carb.settings

            settings = carb.settings.get_settings()
            for key, value in json.loads(extra).items():
                settings.set(key, value)
                print(f"DEMO_CAM render setting {key} = {settings.get(key)}", flush=True)

    def tick(self, sim_t):
        snapshot = self._lc.get_gt_robot_pose_snapshot()
        rover = None if snapshot is None else np.array(snapshot[1], dtype=float)
        quat = None if snapshot is None else np.array(snapshot[2], dtype=float)
        for cam in self._cams:
            cam.tick(self._set_view, sim_t, rover, quat)
