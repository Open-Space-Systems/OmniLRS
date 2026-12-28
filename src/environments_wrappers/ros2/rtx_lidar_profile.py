"""Apply an RTX LiDAR profile (cfg/sensors/selected_lidar_rtx.json) to an OmniLidar prim. Needs only pxr."""
import json

import numpy as np

CORE = "omni:sensor:Core:"
EMITTER = CORE + "emitterState:s001:"


def load_profile(path, noise_level=None, overrides=None):
    with open(path, encoding="utf-8") as stream:
        profile = json.load(stream)
    if profile.get("schema") != "selected_lidar_rtx_v1":
        raise ValueError(f"not an RTX LiDAR profile: {path}")
    level = noise_level or profile["noise_level"]
    profile["noise_level"] = level
    profile["noise"] = dict(profile["noise_levels"][level], **(overrides or {}))
    return profile


def elevations(profile):
    return np.concatenate([np.linspace(a, b, int(n)) for a, b, n in profile["elevation_bands_deg"]])


def apply_profile(prim, profile):
    """Set the beam pattern, rates, range limits and noise. Returns what was set (name -> value) for the record."""
    from pxr import Vt

    el = np.sort(elevations(profile))
    n = len(el)
    scalars = {
        "numberOfChannels": n,
        "numberOfEmitters": n,
        "scanRateBaseHz": int(profile["rotation_hz"]),
        "patternFiringRateHz": int(profile["horizontal_columns"] * profile["rotation_hz"]),
        "reportRateBaseHz": int(profile["horizontal_columns"] * profile["rotation_hz"]),
        "nearRangeM": float(profile["min_range_m"]),
        "farRangeM": float(profile["max_range_m"]),
        "maxReturns": int(profile["max_returns"]),
    }
    scalars.update({k: float(v) for k, v in profile["noise"].items()})
    arrays = {
        "elevationDeg": Vt.FloatArray(el.tolist()),
        "azimuthDeg": Vt.FloatArray([0.0] * n),
        "channelId": Vt.UIntArray(list(range(1, n + 1))),
        "fireTimeNs": Vt.UIntArray([0] * n),
        "distanceCorrectionM": Vt.FloatArray([0.0] * n),
        "emitterPeakPowerW": Vt.FloatArray([0.0] * n),
        "focalDistM": Vt.FloatArray([0.0] * n),
        "focalSlope": Vt.FloatArray([0.0] * n),
        "horOffsetM": Vt.FloatArray([0.0] * n),
        "vertOffsetM": Vt.FloatArray([0.0] * n),
    }
    done = {}
    for name, value in scalars.items():
        attribute = prim.GetAttribute(CORE + name)
        if not attribute.IsValid():
            raise RuntimeError(f"RTX LiDAR attribute missing: {name}")
        current = attribute.Get()
        attribute.Set(type(current)(value) if current is not None else value)
        done[name] = value
    for name, value in arrays.items():
        attribute = prim.GetAttribute(EMITTER + name)
        if not attribute.IsValid():
            raise RuntimeError(f"RTX LiDAR emitter attribute missing: {name}")
        attribute.Set(value)
    done["elevationDeg"] = [round(float(v), 3) for v in el]
    return done
