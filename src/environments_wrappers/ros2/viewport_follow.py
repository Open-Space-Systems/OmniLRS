"""Capture-only GUI viewport camera that follows the rover (demo recordings, never gates).

Enabled with OMNILRS_VIEWPORT_FOLLOW=true in GUI mode. It only moves the viewport's perspective
camera; the world, sensors and physics are untouched. The camera keeps a fixed world-frame
direction (no rotation with the rover) and is low-pass filtered, so the shot stays stable.
  OMNILRS_VIEWPORT_OFFSET=dx,dy,dz   eye offset from the rover in metres (default -6,-7,4.5)
  OMNILRS_VIEWPORT_TARGET_DZ=z       look-at height above the rover base (default 0.3)
  OMNILRS_VIEWPORT_SMOOTH=a          per-step filter weight in (0, 1] (default 0.02)
"""
import os

import numpy as np


def _floats(name, default):
    raw = os.getenv(name, "")
    return [float(v) for v in raw.split(",")] if raw.strip() else list(default)


class ViewportFollow:
    def __init__(self, lab_controller):
        from omni.isaac.core.utils.viewports import set_camera_view

        self._set_view = set_camera_view
        self._lc = lab_controller
        self._offset = np.array(_floats("OMNILRS_VIEWPORT_OFFSET", (-6.0, -7.0, 4.5)))
        self._target_dz = _floats("OMNILRS_VIEWPORT_TARGET_DZ", (0.3,))[0]
        self._alpha = min(max(_floats("OMNILRS_VIEWPORT_SMOOTH", (0.02,))[0], 1e-4), 1.0)
        self._target = None
        print(f"VIEWPORT_FOLLOW offset={self._offset.tolist()} smooth={self._alpha}", flush=True)

    def tick(self):
        snapshot = self._lc.get_gt_robot_pose_snapshot()
        if snapshot is None:
            return
        position = np.array(snapshot[1], dtype=float)
        if self._target is None:
            self._target = position.copy()
        else:
            self._target += self._alpha * (position - self._target)
        target = self._target + np.array([0.0, 0.0, self._target_dz])
        self._set_view(eye=target + self._offset, target=target, camera_prim_path="/OmniverseKit_Persp")
