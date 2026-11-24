"""Run a local, reproducible evaluation of the scripted Lift controller."""

import argparse
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np
from PIL import Image

from track1.front_cube import FrontCubeLocator
from track1.lift import COURSE_URDF, JOINT_NAMES, LIFT_CLEARANCE, LiftEnv
from track1.scripted_lift import ScriptedLift


def run_attempt(env, controller, seed, cube_xy, media_dir, locator=None):
    _, initial = env.reset(seed=seed, options={"cube_xy": cube_xy} if cube_xy is not None else None)
    position = initial["cube_position_m"]
    if locator is None:
        estimate = position[:2]
    else:
        estimate = locator.locate(env.render())
    waypoints, error = controller.plan(estimate) if estimate is not None else ((), None)
    peak = initial["clearance_m"]
    grasped = False
    info = initial
    outcome = "cube_not_localized" if estimate is None else "ik_unreachable"
    phase = "plan"
    frames = []
    if media_dir:
        media_dir.mkdir()
        views = env.render_cameras()
        for view, image in views.items():
            Image.fromarray(image).save(media_dir / f"initial_{view}.png")
        frames.append(Image.fromarray(views["front"]).resize((320, 240)))

    for waypoint in waypoints:
        phase = waypoint.phase
        for _ in range(waypoint.steps):
            _, _, terminated, truncated, info = env.step(waypoint.target)
            peak = max(peak, info["clearance_m"])
            grasped |= info["grasped"]
            if media_dir and env.steps % 4 == 0:
                frames.append(Image.fromarray(env.render()).resize((320, 240)))
            if terminated or truncated:
                break
        if terminated or truncated:
            break

    if waypoints:
        if info["success"]:
            outcome = "success"
        elif not grasped:
            outcome = "no_two_jaw_contact"
        elif not info["grasped"]:
            outcome = "lost_grasp"
        else:
            outcome = "below_clearance_threshold"
    if media_dir:
        final = Image.fromarray(env.render())
        final.save(media_dir / "final_front.png")
        frames.append(final.resize((320, 240)))
        duration = round(1000 * 4 * env.config.substeps / env.config.physics_hz)
        frames[0].save(
            media_dir / "attempt.gif", save_all=True, append_images=frames[1:],
            duration=[duration] * (len(frames) - 1) + [1000], loop=0,
        )
    return {
        "seed": seed,
        "initial_cube_position_m": position.tolist(),
        "final_cube_position_m": info["cube_position_m"].tolist(),
        "steps": env.steps,
        "last_phase": phase,
        "success": info["success"],
        "outcome": outcome,
        "peak_clearance_m": peak,
        "max_ik_position_error_m": float(error) if error is not None else None,
        "estimated_cube_xy_m": estimate.tolist() if locator is not None and estimate is not None else None,
        "localization_error_m": (
            float(np.linalg.norm(estimate - position[:2]))
            if locator is not None and estimate is not None else None
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--render-seeds", nargs="+", type=int, default=[])
    parser.add_argument("--cube-xy", nargs=2, type=float, metavar=("X", "Y"))
    parser.add_argument("--front-rgb", action="store_true", help="Estimate cube position from the front image")
    parser.add_argument("--urdf", type=Path, default=COURSE_URDF)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 for seed in args.seeds):
        parser.error("Evaluation seeds must be unique nonnegative integers")
    if not set(args.render_seeds).issubset(args.seeds):
        parser.error("Each render seed must also be an evaluation seed")
    if args.out.exists():
        parser.error(f"Output directory already exists: {args.out}")

    render = args.render_seeds or args.front_rgb
    env = LiftEnv(urdf=args.urdf, render_mode="rgb_array" if render else None)
    controller = ScriptedLift(env)
    locator = None
    calibration = None
    if args.front_rgb:
        camera = env.cameras["front"]
        intrinsics = camera.get_intrinsic_matrix()
        extrinsics = camera.get_extrinsic_matrix()
        locator = FrontCubeLocator(intrinsics, extrinsics)
        calibration = {"intrinsics": intrinsics.tolist(), "world_to_camera": extrinsics.tolist()}
    args.out.mkdir(parents=True)
    attempts = []
    for seed in args.seeds:
        media_dir = args.out / f"seed_{seed}" if seed in args.render_seeds else None
        result = run_attempt(env, controller, seed, args.cube_xy, media_dir, locator)
        attempts.append(result)
        print(f"seed {seed}: {result['outcome']} ({result['peak_clearance_m'] * 100:.2f} cm peak)", flush=True)

    successes = sum(attempt["success"] for attempt in attempts)
    summary = {
        "task": "Lift",
        "policy": "front RGB with calibrated camera" if locator else "scripted collector with simulator cube pose",
        "front_calibration": calibration,
        "config": asdict(env.config),
        "joint_order": JOINT_NAMES,
        "urdf_sha256": hashlib.sha256(env.urdf.read_bytes()).hexdigest(),
        "fixed_cube_xy_m": args.cube_xy,
        "success_clearance_m": LIFT_CLEARANCE,
        "runtime": {"python": platform.python_version(), "platform": platform.platform()},
        "versions": {name: version(name) for name in ("sapien", "gymnasium", "numpy", "scipy", "Pillow")},
        "success_count": successes,
        "attempt_count": len(attempts),
        "success_rate": successes / len(attempts),
        "attempts": attempts,
    }
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"{successes}/{len(attempts)} successes. Metrics: {args.out / 'metrics.json'}")


if __name__ == "__main__":
    main()
