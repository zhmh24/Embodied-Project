"""Evaluate the scripted Stack collector on seeded initial positions."""

import argparse
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform

from track1.lift import COURSE_URDF, JOINT_NAMES
from track1.rollout_media import RolloutMedia
from track1.scripted_stack import ScriptedStack
from track1.stack import StackEnv


def run_attempt(env, controller, seed, options=None, media_dir=None):
    _, initial = env.reset(seed=seed, options=options)
    media = RolloutMedia(env, media_dir) if media_dir else None
    final = initial
    phase = "plan"
    ever_grasped = False
    for waypoint in controller.phases(env):
        phase = waypoint.phase
        for _ in range(waypoint.steps):
            _, _, terminated, truncated, final = env.step(waypoint.target)
            ever_grasped |= final["grasped"]
            if media:
                media.record()
            if terminated or truncated:
                break
        if terminated or truncated:
            break
    if media:
        media.finish()
    if final["success"]:
        outcome = "success"
    elif phase == "plan":
        outcome = "pickup_ik_unreachable"
    elif not ever_grasped:
        outcome = "no_grasp"
    elif phase in {"lift", "carry"}:
        outcome = "placement_plan_stopped" if final["grasped"] else "lost_grasp"
    elif not final["stack_contact"]:
        outcome = "no_final_stack_contact"
    elif final["center_error_m"] > env.config.center_tolerance_m:
        outcome = "off_center"
    else:
        outcome = "stack_did_not_settle"
    return {
        "seed": seed,
        "initial_red_position_m": initial["red_position_m"].tolist(),
        "initial_green_position_m": initial["green_position_m"].tolist(),
        "final_red_position_m": final["red_position_m"].tolist(),
        "final_green_position_m": final["green_position_m"].tolist(),
        "center_error_m": final["center_error_m"],
        "height_error_m": final["height_error_m"],
        "max_tilt_deg": final["max_tilt_deg"],
        "stack_contact": final["stack_contact"],
        "steps": env.steps,
        "last_phase": phase,
        "success": final["success"],
        "outcome": outcome,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--render-seeds", nargs="+", type=int, default=[])
    parser.add_argument("--red-xy", nargs=2, type=float, metavar=("X", "Y"))
    parser.add_argument("--green-xy", nargs=2, type=float, metavar=("X", "Y"))
    parser.add_argument("--urdf", type=Path, default=COURSE_URDF)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 for seed in args.seeds):
        parser.error("Evaluation seeds must be unique nonnegative integers")
    if not set(args.render_seeds).issubset(args.seeds):
        parser.error("Each render seed must also be an evaluation seed")
    if (args.red_xy is None) != (args.green_xy is None):
        parser.error("Provide both --red-xy and --green-xy for a fixed Stack start")
    if args.out.exists():
        parser.error(f"Output directory already exists: {args.out}")

    env = StackEnv(urdf=args.urdf, render_mode="rgb_array" if args.render_seeds else None)
    controller = ScriptedStack(env)
    options = {"red_xy": args.red_xy, "green_xy": args.green_xy} if args.red_xy else None
    args.out.mkdir(parents=True)
    attempts = []
    for seed in args.seeds:
        media = args.out / f"seed_{seed}" if seed in args.render_seeds else None
        result = run_attempt(env, controller, seed, options, media)
        attempts.append(result)
        print(f"seed {seed}: {result['outcome']} ({result['center_error_m'] * 1000:.2f} mm final error)", flush=True)
    successes = sum(attempt["success"] for attempt in attempts)
    summary = {
        "task": "Stack",
        "policy": "scripted collector with simulator poses",
        "config": asdict(env.config),
        "joint_order": JOINT_NAMES,
        "urdf_sha256": hashlib.sha256(env.urdf.read_bytes()).hexdigest(),
        "fixed_start_m": options,
        "runtime": {"python": platform.python_version(), "platform": platform.platform()},
        "versions": {name: version(name) for name in ("sapien", "gymnasium", "numpy", "scipy", "Pillow")},
        "success_count": successes,
        "attempt_count": len(attempts),
        "success_rate": successes / len(attempts),
        "attempts": attempts,
    }
    path = args.out / "metrics.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"{successes}/{len(attempts)} successes. Metrics: {path}")


if __name__ == "__main__":
    main()
