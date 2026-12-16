"""Drive the SAPIEN scenes through the course console's observation/action interface."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image

from track1.check_console import PROMPTS, course_files, fixture, load_adapter, predict
from track1.arm_spec import COURSE_URDF
from track1.lift import LiftEnv
from track1.stack import StackEnv
from track1.sort import SortEnv


def sim_profile(env, task):
    profile = fixture(env.urdf)
    front = env.cameras["front"]
    profile["front"].update(intrinsics=front.get_intrinsic_matrix().tolist(),
                            world_to_camera=front.get_extrinsic_matrix().tolist())
    if task == "stack":
        wrist = env.cameras["wrist"]
        tip = next(link for link in env.robot.links if link.name == "gripper_frame_link")
        profile["wrist"].update(intrinsics=wrist.get_intrinsic_matrix().tolist(),
                                wrist_from_tip=(wrist.get_extrinsic_matrix()
                                                @ tip.entity_pose.to_transformation_matrix()).tolist())
    if task == "sort":
        profile["sort"] = {"origins_m": {s: p.tolist() for s, p in env.arm_origins.items()},
                           "centers_m": {s: env.region_bounds(s).mean(axis=0).tolist() for s in env.robots}}
    for arm in profile["arms"].values():
        arm["gripper_rad"] = [0., float(env.action_space.high[5])]
    return profile


def rollout(env, adapter, task, seed, preview=None):
    obs, _ = env.reset(seed=seed)
    if preview is not None:
        initial = Image.fromarray(obs["image"]["front"]).resize((320, 240), Image.Resampling.LANCZOS)
    adapter.reset(task)
    # Synthetic encoders: zero offset, positive directions, linear calibrated jaw.
    scale = np.array([180 / np.pi] * 5 + [100 / env.action_space.high[5]])
    cap = {"lift": env.config.max_steps, "stack": 390, "sort": 360}[task]
    phase_starts = []
    inference = []
    first_success = None
    first_success_seconds = None
    console_seconds = 0.
    budget = {"stack": 13., "sort": 12.}.get(task, float("inf"))
    deadline_tick = 0
    success_by_deadline = False
    arm_contact = False
    for tick in range(1, cap + 1):
        native = obs["state"][env.state_key].reshape(-1, 6) * scale
        # Reflect the physical gripper encoder saturating at its closed stop.
        native[:, 5] = np.clip(native[:, 5], 0., 100.)
        sample = {"state": {side+"_arm": q for side, q in zip(env.robots, native, strict=True)},
                  "task": {"prompt": PROMPTS[task]}, "images": obs["image"]}
        start = perf_counter()
        target = predict(adapter, sample)
        inference.append(perf_counter() - start)
        # Stack/Sort compute the first command before their wall timer starts.
        # Combine subsequent model compute with the 30 Hz sleep as the console does.
        # Lift instead waits a full 1/30 s after every prediction.
        if task == "lift":
            console_seconds += 1 / 30 + inference[-1]
        else:
            console_seconds += max(1 / 30, inference[-1] if tick > 1 else 0.)
        phase = adapter.policy.phase
        if not phase_starts or phase_starts[-1][1] != phase:
            phase_starts.append([tick, phase])
        obs, _, success, truncated, info = env.step((target.reshape(-1, 6) / scale).ravel())
        arm_contact |= bool(info.get("arm_contact"))
        if success and first_success is None:
            first_success = tick
            first_success_seconds = console_seconds
        if console_seconds <= budget + 1e-8:
            deadline_tick, success_by_deadline = tick, bool(success)
        # Observe stability after release/retreat through the entire time budget.
        if truncated:
            break
        if success:
            env._done = False
    if preview is not None:
        strip = Image.new("RGB", (640, 240))
        strip.paste(initial)
        strip.paste(Image.fromarray(obs["image"]["front"]).resize(initial.size, Image.Resampling.LANCZOS),
                    (320, 0))
        strip.save(preview, quality=86)
    return {"seed": seed, "steps": tick, "final_success": bool(success), "first_success": first_success,
            "arm_contact_sampled": arm_contact, "phases": phase_starts, "reason": adapter.policy.reason,
            "nominal_seconds": tick / 30, "estimated_console_seconds_excluding_io": console_seconds,
            "first_success_seconds_excluding_io": first_success_seconds, "policy_seconds_total": sum(inference),
            "last_tick_within_estimated_deadline": deadline_tick, "success_at_estimated_deadline": success_by_deadline,
            "policy_seconds_max": max(inference),
            "final_metrics": {k: info[k] for k in ("clearance_m", "center_error_m", "height_error_m",
                                                    "stack_contact", "cubes") if k in info}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--console", type=Path, required=True, help="Course console ZIP or directory")
    parser.add_argument("--urdf", type=Path, default=COURSE_URDF)
    parser.add_argument("--task", choices=PROMPTS, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preview", type=Path, help="Write initial and final front images of the first seed to WebP")
    args = parser.parse_args()
    if args.out.exists() or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Provide a new output path and unique nonnegative seeds")
    if args.preview and (args.preview.exists() or args.preview.suffix.lower() != ".webp"):
        parser.error("Provide a new .webp preview path")
    if args.preview:
        args.preview.parent.mkdir(parents=True, exist_ok=True)
    env_class = {"lift": LiftEnv, "stack": StackEnv, "sort": SortEnv}[args.task]
    env = env_class(urdf=args.urdf.resolve(), rgb_observations=True)
    trials = []
    try:
        with TemporaryDirectory() as folder:
            tmp = Path(folder)
            adapter = load_adapter(course_files(args.console, tmp, False))
            env.reset(seed=args.seeds[0])
            profile = sim_profile(env, args.task)
            path = tmp / "sim-rig.json"
            path.write_text(json.dumps(profile), encoding="utf-8")
            os.environ["TRACK1_RIG_PROFILE"] = str(path)
            for seed in args.seeds:
                trial = rollout(env, adapter, args.task, seed, args.preview if not trials else None)
                trials.append(trial)
                print(seed, trial["final_success"], trial["phases"][-1], trial["reason"], flush=True)
    finally:
        env.close()
    summary = {"task": args.task, "profile": profile,
               "urdf_sha256": hashlib.sha256(args.urdf.read_bytes()).hexdigest(),
               "success_count": sum(t["final_success"] for t in trials),
               "estimated_deadline_success_count": sum(t["success_at_estimated_deadline"] for t in trials),
               "attempts": trials}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(summary, output, indent=2, default=lambda value: value.tolist(), allow_nan=False)


if __name__ == "__main__":
    main()
