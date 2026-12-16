"""Shared SO-101 geometry and control constants, independent of rendering."""
from pathlib import Path

import numpy as np


COURSE_URDF = (
    Path(__file__).resolve().parents[1]
    / "track1_details/track1_reference_scripts/assets/SO101/so101.urdf"
)
JOINT_NAMES = (
    "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper",
)
GRIPPER_LINKS = {"gripper_link", "moving_jaw_so101_v1_link"}
CUBE_HALF = 0.015
SORT_TARGETS = {"green": "left", "red": "right"}
LIFT_CLEARANCE = 0.05
HOME = np.array([0., -0.45, 0.55, 0.55, 0., 1.0], dtype=np.float32)
SWAP_PARK = np.tile(HOME, 2)
SWAP_PARK[0], SWAP_PARK[6] = -0.50, 0.50
TARGET_DELTA_LIMIT = np.array([0.05] * 5 + [0.035], dtype=np.float32)
