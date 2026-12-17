"""Offline first-action comparison with the supplied lab adapter. No hardware I/O."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from track1.arm_spec import JOINT_NAMES


def adapter_class(path):
    # The copied adapter imports _clip but never calls it in normalized mode.
    # Stand in for the missing lab student package with synthetic limits.
    student = ModuleType("student.policy")
    student.SINGLE_LIMITS_DEG = np.array([[-180., 180.]] * 5 + [[0., 100.]])
    def unexpected_clip(*args):
        raise AssertionError("Normalized adapter tried to clip as degrees")
    student._clip = unexpected_clip
    sys.modules["student.policy"] = student
    spec = importlib.util.spec_from_file_location("policy_adapter", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.PolicyFileAdapter


def expect_error(fn, text):
    try:
        fn()
    except (ValueError, RuntimeError) as exc:
        assert text in str(exc), exc
    else:
        raise AssertionError(f"Expected failure containing {text}")


def run(adapter, folder, urdf):
    from track1.follower_units import read_scale
    spans = {"left_arm": [2559, 2369, 2214, 2273, 4095],
             "right_arm": [2558, 2318, 2227, 2380, 4095]}
    scales = {s: np.r_[np.array(v) * (360 / 4095 / 200), 1.] for s, v in spans.items()}
    for side, widths in spans.items():
        data = {key: dict(range_min=4095-w, range_max=4095)
                for key, w in zip(JOINT_NAMES[:5], widths, strict=True)}
        (folder / side).write_text(json.dumps(dict(reversed(list(data.items())))))
    left, right = str(folder / "left_arm"), str(folder / "right_arm")
    invalid = folder / "invalid.json"
    for value in (0, 4096, 1000.5, True, "1000"):
        invalid.write_text(json.dumps({"shoulder_pan": dict(range_min=0, range_max=value)}))
        expect_error(lambda: read_scale(invalid), "Invalid encoder limits")
    os.environ.update(STACK_V2_FOLLOWER=right, SORT_V2_LEFT_FOLLOWER=left,
                      SORT_V2_RIGHT_FOLLOWER=right, LIFT_V2_FOLLOWER=right,
                      STACK_V2_URDF=str(urdf), TRACK1_V2_URDF=str(urdf))
    os.environ.pop("TRACK1_V2_SNAPSHOTS", None)
    prompts = {"sort": "sort the cubes by color", "lift": "lift the cube",
               "stack": "stack the red cube on the green cube"}
    for task, prompt in prompts.items():
        dual = task == "sort"
        stack = task == "stack"
        sides = list(spans) if dual else ["right_arm"]
        k = [[600., 0, 320], [0, 600., 240], [0, 0, 1]]
        pose = [[1, 0, 0, -.23], [0, -1, 0, .179 if dual else 0], [0, 0, -1, .5]]
        camera = folder / "camera.json"
        camera.write_text(json.dumps(dict(front_K=k, wrist_K=k, front_from_base=pose,
                                          offline_only=True)))
        os.environ[task.upper()+"_V2_CALIBRATION"] = str(camera)
        policy = ROOT / ("stack_v2_policy.py" if stack else "lift_sort_v2_policy.py")
        live, supplied = adapter(policy), adapter(policy)
        for obj in (live, supplied):
            obj.reset(task, normalized=True)
        if task != "lift":
            # Same policy callback as the team's V2 simulator.
            supplied.policy.set_normalized_scales({s: scales[s] for s in sides})
        home = {"left_arm": [-4.34, -93.55, 91.68, 70.69, -2.18, 14.37],
                "right_arm": [8.83, -87.42, 89.96, 70.31, 3.60, 22.48]}
        if stack:
            home["right_arm"] = [3.14, -93.87, 92.35, 71.37, 3.92, 22.72]
        if task == "lift":
            home["right_arm"] = [8.16, -89.46, 88.48, 71.62, 7.98, 22.41]
        state = {s: np.asarray(home[s]) / scales[s] for s in sides}
        rgb = np.zeros((480, 640, 3), np.uint8)
        loc = (supplied.policy.controller if stack else supplied.policy.arms["right"]).locator
        blocks = [(.23, .14), (.23, .218)] if dual else (
            [(.20, -.04), (.24, .05)] if stack else [(.23, 0.)])
        for i, (x, y) in enumerate(blocks):
            a, b, u, v = np.rint(loc._projected_bounds(loc.corners + [x, y, 0])).astype(int)
            rgb[b:v, a:u, i] = 220
        obs = dict(state=state, images=dict(front=rgb, wrist=np.zeros_like(rgb)),
                   task=dict(prompt=prompt))
        key = "SORT_V2_LEFT_FOLLOWER" if dual else task.upper()+"_V2_FOLLOWER"
        with patch.dict(os.environ, {key: "does-not-exist"}):
            expected = supplied.get_action(obs, strict=True)
        actual = live.get_action(obs, strict=True)
        np.testing.assert_array_equal(actual, expected)
        assert actual.shape == (6 * len(sides),) and np.isfinite(actual).all()
        for side in sides:
            used = live.policy.scale if stack else live.policy.scales[side.split("_")[0]]
            np.testing.assert_array_equal(used, scales[side])
        if task != "lift":
            with patch.dict(os.environ, {key: ""}):
                # Subsequent actions use cached calibration. Reset must discard it.
                np.testing.assert_array_equal(live.get_action(obs), supplied.get_action(obs))
                live.reset(task, normalized=True)
                expect_error(lambda: live.get_action(obs), key)
            with patch.dict(os.environ, {key: str(camera)}):
                expect_error(lambda: live.get_action(obs), "shoulder_pan")
            if dual:
                with patch.dict(os.environ, {key: right}):
                    expect_error(lambda: live.get_action(obs), "separate")
                with patch.dict(os.environ, {"SORT_V2_RIGHT_FOLLOWER": ""}):
                    expect_error(lambda: live.get_action(obs), "SORT_V2_RIGHT_FOLLOWER")
            live.reset(task, normalized=False)
            expect_error(lambda: live.get_action(obs), "Normalized")
        print(task, "passed", actual.shape)
    # Exercise the Stack launcher with a temporary console layout. The files
    # are existence checks only. The lab adapter is already loaded in memory.
    import stack_lab
    scripts = folder / "scripts"
    scripts.mkdir()
    for name in ("robot_console.py", "policy_adapter.py"):
        (scripts / name).touch()
    setup = dict(console=str(folder), camera=str(camera), urdf=str(urdf))
    with patch.object(stack_lab, "LAB", folder), patch.object(sys, "path", sys.path.copy()):
        try:
            stack_lab.preflight(setup, False)
        except SystemExit as exc:
            assert "Offline test fixture" in str(exc)
        else:
            raise AssertionError("Launcher accepted offline fixture")
        # Allow the synthetic camera only inside this isolated loading check.
        with patch.object(stack_lab, "offline_camera", return_value=False):
            assert stack_lab.preflight(setup, False) == scripts / "robot_console.py"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("urdf", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp, patch.dict(os.environ):
        run(adapter_class(args.adapter), Path(tmp), args.urdf.resolve(strict=True))
