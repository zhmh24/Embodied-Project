"""Replay simulated RGB and sampled joint measurements through the official V2 adapter.

No robot or simulated environment is driven by these commands. Use 30 Hz
measured joints. Only update the RGB at recorded observation calls. Stop at
phase divergence. The simulated jaw's angular units require a synthetic mapping
and cannot establish a hardware opening calibration.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from track1.arm_spec import COURSE_URDF, JOINT_NAMES


ROOT = Path(__file__).resolve().parents[2]


def read_events(path):
    tape = json.loads((path/"tape.json").read_text())
    tick = 0
    calls, command = {}, []
    for i, row in enumerate(tape["events"]):
        if "read" in row:
            calls[tick] = (i, row["read"])
        else:
            tick += row["steps"]
            command.extend([row["phase"]] * row["steps"])
    return tape["camera"], calls, command


def test(folder, adapter, spans, cache):
    camera, calls, phases = read_events(folder)
    settings = cache / "synthetic-only.json"
    # These tapes predate the encoded contact target. Match that revision.
    settings.write_text(json.dumps(dict(camera, offline_only=True, encoder_contact=False)))
    os.environ["STACK_V2_CALIBRATION"] = str(settings)
    adapter.reset("stack", normalized=True)
    scale = np.r_[spans[:5]*360/4095/200, 1.]
    adapter.set_normalized_scales({"right_arm": scale})
    policy = adapter.policy
    policy.controller.refined_tracking = False
    profile = policy.controller.profile
    times = list(calls)
    measurements = np.array([q for _, q in calls.values()])
    radians = np.load(folder / "joints.npy", allow_pickle=False)[:len(phases)+1].astype(float)
    assert radians.shape == (len(phases)+1, 6)
    np.testing.assert_allclose(radians[times, 5], measurements[:, 5], rtol=0., atol=1e-7)
    half = spans[:5]/2
    native = np.empty_like(radians, dtype=np.float32)
    ticks = np.rint(radians[:, :5]*4095/(2*np.pi)+half)
    native[:, :5] = ticks * (200 / spans[:5]) - 100
    # A diagnostic three-point transfer based on the simulator's open
    # setpoint, the typical opening on a held cube, and the closed stop.
    native[:, 5] = np.interp(radians[:, 5], [0., .22, .60],
                             [profile["close"], profile["width"], profile["approach"]])
    from joint_units import normalized_to_degrees
    measured = normalized_to_degrees(native, scale)
    diff = np.abs(np.deg2rad(measured[times, :5].astype(float))-measurements[:, :5])
    assert np.max(diff) < 1e-6
    last = None
    for t, state in enumerate(native):
        if t in calls:
            images = {}
            for view in ("front", "wrist"):
                with Image.open(folder / f"{calls[t][0]}-{view}.png") as im:
                    images[view] = np.array(im)
        inputs = dict(state=dict(right_arm=state), images=images,
                      task=dict(prompt="stack the red cube on the green cube"))
        try:
            command = adapter.get_action(inputs, strict=True)
        except RuntimeError as exc:
            if "No Stack pickup plan" in str(exc) and not t:
                return "no initial plan"
            raise
        assert command.shape == (6,) and np.all(np.isfinite(command))
        assert abs(command[:5]).max() <= 100 and 0 <= command[5] <= 100
        if last is not None:
            step = (command-last)*scale
            assert abs(np.deg2rad(step[:5])).max() <= .05001 and abs(step[5]) <= 1.501
        last = command.copy()
        if policy.finished:
            if policy.phase in ("retreat", "reseat_retreat") and t == len(phases):
                return f"matched all {t} ticks through {policy.phase}"
            return f"stopped after {policy.phase} at tick {t} (jaw {state[5]:.2f}%)"
        if t == len(phases) or policy.phase != phases[t]:
            expected = "finished" if t == len(phases) else phases[t]
            return f"diverged at tick {t}, expected {expected}, observed {policy.phase}"
    raise AssertionError("missing terminal action")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("console", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.console.resolve()/"scripts"))
    from policy_adapter import PolicyFileAdapter
    adapter = PolicyFileAdapter(ROOT/"stack_v2_policy.py")
    file = COURSE_URDF.parents[2] / "calibration/robot_joints/eai-robot-right-follower-arm.json"
    cal = json.loads(file.read_text())
    spans = np.array([cal[k]["range_max"]-cal[k]["range_min"] for k in JOINT_NAMES])
    cache = ROOT/"runs"/"stack-rigid"/"tape-replay"
    cache.mkdir(parents=True, exist_ok=True)
    paths = sorted(args.folder.glob("*/tape.json"))
    if not paths:
        parser.error("No sensor recordings")
    for path in paths:
        print(path.parent.name, test(path.parent, adapter, spans, cache))
