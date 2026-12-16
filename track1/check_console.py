"""Exercise the supplied course policy loader with in-memory observations and target feedback."""

import argparse
from contextlib import ExitStack
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np


POLICY = Path(__file__).resolve().parents[1] / "dummy_eval.py"
RECORDING_POINTS = POLICY.parent / "worklog/sim2real/lift-recording-points.json"
PROMPTS = {
    "lift": "lift the cube",
    "stack": "stack the red cube on the green cube",
    "sort": "sort the cubes by color",
}
# The practice console's task-specific initial readbacks (degrees, percent).
HOMES = {
    "lift": {"right_arm": [8.16, -89.46, 88.48, 71.62, 7.98, 22.41]},
    "stack": {"right_arm": [3.14, -93.87, 92.35, 71.37, 3.92, 22.72]},
    "sort": {"left_arm": [-4.34, -93.55, 91.68, 70.69, -2.18, 14.37],
             "right_arm": [8.83, -87.42, 89.96, 70.31, 3.60, 22.48]},
}


def course_files(source, temp, with_video):
    """Load only the policy loader and (optionally) the two recorded camera files."""
    required = [Path("scripts/policy_adapter.py")]
    if with_video:
        required += [Path(f"data/eai/lift/videos/observation.images.{view}/chunk-000/file-000.mp4")
                     for view in ("front", "wrist")]
    if source.is_dir():
        root = source if (source / required[0]).is_file() else source / "track1_robot_console"
        for path in required:
            if not (root / path).is_file():
                raise FileNotFoundError(root / path)
        return root
    with ZipFile(source) as archive:
        for path in required:
            member = "track1_robot_console/" + path.as_posix()
            target = temp / path
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    return temp


def fixture(urdf):
    """A downward-looking pinhole camera and ideal synthetic joint calibration."""
    front = {
        "image_size": [640, 480],
        "intrinsics": [[760., 0., 320.], [0., 760., 240.], [0., 0., 1.]],
        "distortion": [0.] * 5,
        "world_to_camera": [[0., -1., 0., .179], [-1., 0., 0., .232], [0., 0., -1., .65]],
    }

    wrist = {k: v for k, v in front.items() if k != "world_to_camera"}
    wrist["wrist_from_tip"] = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]]
    arm = {"joint_zero_deg": [0.] * 5, "joint_sign": [1.] * 5,
           "gripper_percent": [0., 100.], "gripper_rad": [0., 1.]}
    return {
        "urdf": str(urdf.resolve(strict=True)), "front": front, "wrist": wrist,
        "arms": {"left": arm, "right": arm},
        "sort": {"origins_m": {"left": [0., .358, 0.], "right": [0., 0., 0.]},
                 "centers_m": {"left": [.232, .358], "right": [.232, 0.]}},
    }


def draw_front(task, camera):
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    positions = ([(.223, .135), (.243, .220)] if task == "sort"
                 else [(.224, -.031), (.244, .041)])
    intrinsics = np.asarray(camera["intrinsics"])
    extrinsics = np.asarray(camera["world_to_camera"])
    for (x, y), color in zip(positions[:1] if task == "lift" else positions,
                             ((220, 20, 20), (20, 200, 20))):
        corners = [[x + dx, y + dy, z, 1] for dx in (-.015, .015)
                   for dy in (-.015, .015) for z in (0., .030)]
        pixels = np.array(corners) @ extrinsics.T @ intrinsics.T
        points = np.rint(pixels[:, :2] / pixels[:, 2:]).astype(np.int32)
        cv2.fillConvexPoly(rgb, cv2.convexHull(points), color)
    return rgb


def observation(task, frame):
    blank = np.zeros_like(frame)
    wrists = ("left_wrist", "right_wrist") if task == "sort" else ("wrist",)
    images = {"front": frame, **{key: blank for key in wrists}}
    state = {name: np.array(home, dtype=np.float32) for name, home in HOMES[task].items()}
    return {"task": {"prompt": PROMPTS[task]}, "images": images, "state": state}


def ordered_state(obs):
    return np.concatenate([obs["state"][side] for side in ("left_arm", "right_arm")
                           if side in obs["state"]])


def predict(adapter, obs):
    raw = []
    target = adapter.get_action(obs, on_raw=lambda q: raw.append(q.copy()))
    measured = ordered_state(obs)
    if (len(raw) != 1 or raw[0].shape != measured.shape or raw[0].dtype != np.float32
            or not np.all(np.isfinite(raw[0])) or not np.array_equal(raw[0], target)):
        raise ValueError("Policy output is malformed, nonfinite, or clipped by the official loader")
    return target


def synthetic_check(adapter, task, profile):
    front = draw_front(task, profile["front"])
    obs = observation(task, front)
    adapter.reset(task)
    # Distinct left & right states expose a reversed or duplicated arm under hold.
    obs["images"]["front"] = np.zeros_like(front)
    target = predict(adapter, obs)
    if not np.allclose(target, ordered_state(obs), atol=1e-4, rtol=0):
        raise ValueError(f"{task}: an empty image changed measured targets")

    # Restart through the actual loader to cover reuse of the submission module.
    obs = observation(task, front)
    adapter.reset(task)
    target = predict(adapter, obs)
    first = target.copy()
    adapter.reset(task)
    if not np.allclose(first, predict(adapter, obs), atol=1e-4, rtol=0):
        raise ValueError(f"{task}: first target did not reproduce after reset")
    if np.allclose(first[-6:-1], obs["state"]["right_arm"][:5], atol=1e-4, rtol=0):
        raise ValueError(f"{task}: projected cube did not trigger a right-arm approach")
    if task == "sort" and not np.allclose(first[:6], obs["state"]["left_arm"], atol=1e-4, rtol=0):
        raise ValueError("sort: expected the idle left-arm home in the first six output slots")
    first_phase = adapter.policy.phase
    first_change = float(np.max(np.abs(first[-6:-1] - obs["state"]["right_arm"][:5])))
    # Ideal joint tracking with a 20% jaw stop stands in for a blocked jaw.
    # Images remain static; the fixture has neither a moving cube nor table contact.
    previous = ordered_state(obs)
    stage_frames = {}
    stage_first_tick = {}
    for tick in range(1, 701):
        delta = np.abs(target - previous).reshape(-1, 6)
        if np.max(delta[:, :5]) > np.rad2deg(.05) + .001 or np.max(delta[:, 5]) > 4.001:
            raise ValueError(f"{task}: unexpectedly large command step at tick {tick}")
        phase = adapter.policy.phase
        stage_first_tick.setdefault(phase, tick)
        stage_frames[phase] = stage_frames.get(phase, 0) + 1
        if phase == "hold":
            break
        for side, command in zip(sorted(obs["state"]), target.reshape(-1, 6), strict=True):
            previous_opening = obs["state"][side][5]
            obs["state"][side] = command.copy()
            # Obstruct closure only after opening: one home starts below 20%.
            if previous_opening >= 20.:
                obs["state"][side][5] = max(command[5], 20.)
        previous, target = target, predict(adapter, obs)
    else:
        raise ValueError(f"{task}: no terminal hold in 700 feedback ticks")
    expected = {"lift": "lift", "stack": "seat", "sort": "left_release"}[task]
    if expected not in stage_frames:
        raise ValueError(f"{task}: trajectory stopped before {expected}: {adapter.policy.reason}")
    return {"blank_image_hold": True, "reset_repeat": True, "output_width": len(first),
            "first_active_phase": first_phase, "right_first_max_angle_change_deg": round(first_change, 4),
            "first_phase_ticks": stage_first_tick, "phase_frames": stage_frames,
            "terminal_reason": adapter.policy.reason,
            "feedback": "ideal instantaneous joints, 20 percent jaw stop, static RGB"}


def recorded_lift(adapter, root):
    """Use the bundled camera pair, feeding back targets as perfect virtual joint readings."""
    adapter.reset("lift")
    phases = {}
    frames = changed = 0
    measured = np.array(HOMES["lift"]["right_arm"], dtype=np.float32)
    with ExitStack() as stack:
        feeds = {}
        for name in ("front", "wrist"):
            path = root / f"data/eai/lift/videos/observation.images.{name}/chunk-000/file-000.mp4"
            video = cv2.VideoCapture(str(path))
            stack.callback(video.release)
            if not video.isOpened():
                raise RuntimeError(f"Cannot open {path}")
            feeds[name] = video
        expected = [int(v.get(cv2.CAP_PROP_FRAME_COUNT)) for v in feeds.values()]
        if len(set(expected)) != 1 or min(expected) < 1:
            raise ValueError(f"Unexpected recording lengths: {expected}")
        for _ in range(expected[0]):
            images = {}
            for name, video in feeds.items():
                ok, bgr = video.read()
                if not ok or bgr.shape != (480, 640, 3):
                    raise ValueError(f"Cannot decode full frame {frames} from {name}")
                images[name] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            obs = {"images": images, "state": {"right_arm": measured},
                   "task": {"prompt": PROMPTS["lift"]}}
            action = predict(adapter, obs)
            changed += int(not np.allclose(action, measured, atol=1e-4, rtol=0))
            phase = adapter.policy.phase
            phases[phase] = phases.get(phase, 0) + 1
            measured = action.copy()
            frames += 1
    return {"frames": frames, "non_hold_changes": changed, "phase_frames": phases,
            "last_reason": adapter.policy.reason,
            "state_source": "console Lift home then previous output; unresponsive recorded images"}


def load_adapter(root):
    loader = root / "scripts/policy_adapter.py"
    spec = importlib.util.spec_from_file_location("course_policy_adapter", loader)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PolicyFileAdapter(POLICY)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--console", type=Path, required=True, help="Course console zip or directory")
    parser.add_argument("--urdf", type=Path, help="Run all three synthetic contract checks with this URDF")
    parser.add_argument("--recorded-lift-profile", type=Path, help="Profile for the bundled Lift clip")
    parser.add_argument("--skip-recorded-lift", action="store_true",
                        help="Run only synthetic checks (for console distributions without the videos)")
    parser.add_argument("--console-readiness", action="store_true",
                        help="Also run the extracted official console's --simulate --operation check")
    parser.add_argument("--out", type=Path, help="Write a new JSON report")
    args = parser.parse_args()
    if not (args.urdf or args.recorded_lift_profile):
        parser.error("Specify --urdf and/or --recorded-lift-profile")
    if args.skip_recorded_lift and args.recorded_lift_profile:
        parser.error("--skip-recorded-lift and --recorded-lift-profile are mutually exclusive")
    if args.console_readiness and (not args.console.is_dir() or args.skip_recorded_lift):
        parser.error("--console-readiness requires an extracted console and its Lift recordings")
    if args.out and args.out.exists():
        parser.error(f"Output file already exists: {args.out}")
    summary = {}
    with TemporaryDirectory() as folder:
        temp = Path(folder)
        root = course_files(args.console, temp, not args.skip_recorded_lift)
        loader = root / "scripts/policy_adapter.py"
        summary["policy_adapter_sha256"] = hashlib.sha256(loader.read_bytes()).hexdigest()
        adapter = load_adapter(root)
        if args.urdf:
            profile = fixture(args.urdf)
            fixture_path = temp / "synthetic.json"
            fixture_path.write_text(json.dumps(profile), encoding="utf-8")
            os.environ["TRACK1_RIG_PROFILE"] = str(fixture_path)
            summary["synthetic"] = {task: synthetic_check(adapter, task, profile) for task in PROMPTS}
        if not args.skip_recorded_lift:
            if args.recorded_lift_profile:
                replay_profile = args.recorded_lift_profile.resolve(strict=True)
                source = "user-supplied profile"
            else:
                from track1.calibrate_front import calibrate
                measurements = json.loads(RECORDING_POINTS.read_text(encoding="utf-8"))
                front_file = root / "data/eai/lift/videos/observation.images.front/chunk-000/file-000.mp4"
                if hashlib.sha256(front_file.read_bytes()).hexdigest() != measurements["front_video_sha256"]:
                    raise ValueError("This front recording differs from the annotated clip; supply its own profile")
                camera, residuals = calibrate(measurements, 4.)
                summary["landmarks_error_px"] = residuals
                output_k = np.array(camera["intrinsics"])
                output_k[[0, 1], [0, 1]] *= .68
                camera["rectified_intrinsics"] = output_k.tolist()
                profile = fixture(args.urdf)
                profile["front"] = camera
                replay_profile = temp / "replay-only.json"
                replay_profile.write_text(json.dumps(profile), encoding="utf-8")
                source = "recording-specific landmarks, synthetic arm map (offline only)"
            os.environ["TRACK1_RIG_PROFILE"] = str(replay_profile)
            result = recorded_lift(adapter, root)
            summary["recorded_lift"] = {**result, "profile_source": source}
            if not args.recorded_lift_profile and ("close" not in result["phase_frames"]
                                                   or "lift" in result["phase_frames"]):
                raise ValueError("Expected a visual approach and a stop at empty closure on the bundled clip")
            if args.console_readiness:
                subprocess.run([sys.executable, str(root / "scripts/robot_console.py"), str(POLICY),
                                "--headless", "--simulate", "--task", "lift", "--operation", "check"],
                               check=True, timeout=45)
                summary["official_virtual_lift_readiness"] = True
    report = json.dumps(summary, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as out:
            out.write(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
