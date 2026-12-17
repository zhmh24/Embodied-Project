"""Normalized SO-101 units for both course adapters. No device access."""
import json
import os
from pathlib import Path

import numpy as np

from .arm_spec import JOINT_NAMES

try:
    from joint_units import SINGLE_LIMITS_DEG, degrees_to_normalized, normalized_to_degrees
except ModuleNotFoundError as exc:
    if exc.name != "joint_units":
        raise
    # The lab console imports its limits here and uses native * scale for
    # degrees. Its final element is the gripper percentage in both directions.
    from student.policy import SINGLE_LIMITS_DEG

    def normalized_to_degrees(native, scale):
        return np.asarray(native, dtype=float) * scale

    def degrees_to_normalized(degrees, scale):
        return np.asarray(degrees, dtype=float) / scale


def read_scale(file):
    """Use the same named motor ranges and order as the lab's open_robots."""
    path = Path(file).expanduser()
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        spans = []
        for joint in JOINT_NAMES[:5]:
            entry = data[joint]
            low, high = entry["range_min"], entry["range_max"]
            if type(low) is not int or type(high) is not int or not 0 <= low < high <= 4095:
                raise ValueError(f"Invalid encoder limits for {joint}")
            spans.append(high - low)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Cannot load follower calibration {path}. {exc}") from exc
    return np.r_[np.asarray(spans) * (360.0 / 4095 / 200), 1.]


def follower_scales(**variables):
    """Read explicit paths only. A shared file cannot identify two followers."""
    paths = {}
    for side, name in variables.items():
        if not os.getenv(name):
            raise RuntimeError(f"Set {name} to the {side} follower calibration JSON")
        paths[side] = Path(os.environ[name]).expanduser()
    scales = {side: read_scale(path) for side, path in paths.items()}
    if len(paths) == 2 and paths["left_arm"].samefile(paths["right_arm"]):
        raise ValueError("Sort requires separate left and right follower calibration files")
    return scales
