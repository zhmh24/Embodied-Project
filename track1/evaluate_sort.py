"""Evaluate the sequential two-arm Sort collector on seeded starts."""

import argparse
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform

from track1.front_policy import CameraSort, front_calibration, read_cameras
from track1.lift import COURSE_URDF, JOINT_NAMES
from track1.rollout_media import RolloutMedia
from track1.scripted_sort import ScriptedSort
from track1.sort import SORT_TARGETS, SortEnv


def run_attempt(env, controller, seed, options=None, media_dir=None, *, front_rgb=False):
    _, initial = env.reset(seed=seed, options=options)
    media = RolloutMedia(env, media_dir) if media_dir else None
    final = initial
    arm_contact_steps = 0
    last_phase = {side: "plan" for side in env.robots}
    release_clearance = dict.fromkeys(SORT_TARGETS)
    colors_by_side = {side: color for color, side in SORT_TARGETS.items()}
    phases = controller.phases(lambda: read_cameras(env, "front")) if front_rgb else controller.phases(env)
    for waypoint in phases:
        side, phase = waypoint.phase.split("_", 1)
        if phase != "park":
            last_phase[side] = phase
        if phase == "release":
            color = colors_by_side[side]
            release_clearance[color] = final["cubes"][color]["table_clearance_m"]
        for _ in range(waypoint.steps):
            _, _, terminated, truncated, final = env.step(waypoint.target)
            arm_contact_steps += int(final["arm_contact"])
            if media:
                media.record()
            if terminated or truncated:
                break
        if terminated or truncated:
            break
    if media:
        media.finish()
    cubes = {
        color: {
            "initial_position_m": initial["cubes"][color]["position_m"].tolist(),
            "final_position_m": status["position_m"].tolist(),
            "target": status["target"],
            "in_target": status["in_target"],
            "settled": status["settled"],
            "clearance_before_opening_m": release_clearance[color],
        }
        for color, status in final["cubes"].items()
    }
    return {
        "seed": seed,
        "cubes": cubes,
        "steps": env.steps,
        "last_phase": last_phase,
        "arm_contact_steps": arm_contact_steps,
        "success": final["success"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--render-seeds", nargs="+", type=int, default=[])
    parser.add_argument("--front-profile", choices=['sort', 'sort_late'], help="Rectified course camera view")
    parser.add_argument("--front-rgb", action="store_true", help="Use front RGB and joint readings")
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
        parser.error("Provide both --red-xy and --green-xy for a fixed Sort start")
    if args.out.exists():
        parser.error(f"Output directory already exists: {args.out}")

    rendering = args.render_seeds or args.front_rgb
    env = SortEnv(urdf=args.urdf, front_profile=args.front_profile, render_mode="rgb_array" if rendering else None)
    calibration = None
    if args.front_rgb:
        intrinsics, extrinsics = front_calibration(env)
        controller = CameraSort(
            env.urdf, env.action_space.low, env.action_space.high, intrinsics, extrinsics,
            {side: origin.copy() for side, origin in env.arm_origins.items()},
            {side: env.region_bounds(side).mean(axis=0) for side in env.robots},
        )
        calibration = {"intrinsics": intrinsics.tolist(), "world_to_camera": extrinsics.tolist()}
    else:
        controller = ScriptedSort(env)
    options = {"red_xy": args.red_xy, "green_xy": args.green_xy} if args.red_xy else None
    args.out.mkdir(parents=True)
    attempts = []
    for seed in args.seeds:
        media_dir = args.out / f"seed_{seed}" if seed in args.render_seeds else None
        result = run_attempt(env, controller, seed, options, media_dir, front_rgb=args.front_rgb)
        attempts.append(result)
        seated = [color for color, cube in result["cubes"].items() if cube["in_target"] and cube["settled"]]
        print(f"seed {seed}: {'pass' if result['success'] else 'fail'}; settled in target: {', '.join(seated) or 'none'}", flush=True)

    successes = sum(attempt["success"] for attempt in attempts)
    summary = {
        "front_profile": args.front_profile,
        "task": "Sort",
        "policy": "sequential front RGB and proprioception" if args.front_rgb
        else "sequential scripted collector with simulator poses",
        "front_calibration": calibration,
        "config": asdict(env.config),
        "regions_xy_m": {name: env.region_bounds(name).tolist() for name in env.region_y},
        "color_to_region": SORT_TARGETS,
        "arm_order": list(env.robots),
        "joint_order_per_arm": JOINT_NAMES,
        "base_origins_m": {side: origin.tolist() for side, origin in env.arm_origins.items()},
        "fixed_start_m": options,
        "urdf_sha256": hashlib.sha256(env.urdf.read_bytes()).hexdigest(),
        "runtime": {"python": platform.python_version(), "platform": platform.platform()},
        "versions": {name: version(name) for name in ("sapien", "gymnasium", "numpy", "scipy", "Pillow")},
        "success_count": successes,
        "attempt_count": len(attempts),
        "success_rate": successes / len(attempts),
        "arm_contact_attempts": sum(attempt["arm_contact_steps"] > 0 for attempt in attempts),
        "attempts": attempts,
    }
    path = args.out / "metrics.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"{successes}/{len(attempts)} successes. Metrics: {path}")


if __name__ == "__main__":
    main()
