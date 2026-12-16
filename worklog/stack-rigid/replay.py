"""Verify the actual Stack waypoint generator on recorded simulator sensor calls."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from track1.arm_spec import COURSE_URDF
from track1.front_cube import FrontCubeLocator
from track1.front_policy import CameraStack
from track1.stack_v2 import ConsoleStack


def check(folder, urdf):
    tape = json.loads((folder / "tape.json").read_text())
    cfg = tape["camera"]
    # Use the same XML-based forward model as the quantized SAPIEN suite.
    # No SAPIEN, simulator poses or tool state measurements are loaded.
    bounds = np.column_stack([cfg["lower"], cfg["upper"]])
    kinematics = ConsoleStack(urdf, cfg, np.full(6, 2.), np.rad2deg(bounds))
    policy = object.__new__(CameraStack)
    policy.locator = FrontCubeLocator(cfg["front_K"], cfg["front_from_base"])
    policy.wrist_intrinsics = np.asarray(cfg["wrist_K"], dtype=np.float32)
    policy.wrist_from_tip = np.asarray(cfg["wrist_from_tip"])
    policy._tip_transform = kinematics._tip_transform
    policy.lower, policy.upper = bounds.T
    policy.rigid_tracking = cfg["rigid_tracking"]
    policy.occlusion_tracking = cfg.get("occlusion_tracking", False)
    policy.rescan_home = cfg["rescan_home"]
    policy.cross_view_calibration = cfg["cross_view"]
    events = iter(enumerate(tape["events"]))

    def read():
        i, row = next(events)
        assert "read" in row, (folder, i)
        images = {}
        for view in ("front", "wrist"):
            with Image.open(folder / f"{i}-{view}.png") as image:
                images[view] = np.array(image)
        return {"state": {"right_arm": np.array(row["read"])}, "image": images}

    errors = []
    for waypoint in policy.phases(read):
        i, row = next(events)
        assert (waypoint.phase, waypoint.steps) == (row["phase"], row["steps"]), (folder, i)
        errors.append(float(np.max(np.abs(waypoint.target-row["target"]))))
    assert next(events, None) is None
    assert errors and np.isfinite(errors).all()
    print(folder.name, len(tape["events"])-len(errors), "observations", len(errors),
          "targets, max delta", f"{max(errors):.4g}", "rad")
    return len(tape["events"])-len(errors), len(errors), max(errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory containing one tape/seed subfolder")
    parser.add_argument("--urdf", type=Path, default=COURSE_URDF)
    args = parser.parse_args()
    paths = sorted(args.folder.glob("*/tape.json"))
    if not paths:
        parser.error("No sensor recordings")
    rows = np.array([check(path.parent, args.urdf) for path in paths])
    print(len(paths), "episodes", int(rows[:, 0].sum()), "observations", int(rows[:, 1].sum()),
          "targets, maximum absolute delta", rows[:, 2].max(), "rad")
    assert rows[:, 2].max() < 1e-5
