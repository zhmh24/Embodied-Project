"""Evaluate the scripted Stack collector on seeded initial positions."""

import argparse
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform

from track1.feedback_policy import CameraStack, front_calibration, read_cameras
from track1.lift import COURSE_URDF, JOINT_NAMES
from track1.rollout_media import RolloutMedia
from track1.scripted_stack import ScriptedStack
from track1.stack import StackEnv


def run_attempt(env, controller, seed, options=None, media_dir=None, *, front_rgb=False):
    _, initial = env.reset(seed=seed, options=options)
    media = RolloutMedia(env, media_dir) if media_dir else None
    final = initial
    phase = "plan"
    ever_grasped = False
    pre_opening_gap = None
    phases = controller.phases(lambda: read_cameras(env, "front", "wrist")) if front_rgb else controller.phases(env)
    for waypoint in phases:
        phase = waypoint.phase
        if phase == "release":
            pre_opening_gap = final["vertical_gap_m"]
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
        outcome = "no_visual_pickup_plan" if front_rgb else "pickup_ik_unreachable"
    elif not ever_grasped:
        outcome = "no_grasp"
    elif phase in {"lift", "carry"}:
        outcome = "placement_plan_stopped" if final["grasped"] else "lost_grasp"
    elif front_rgb and phase in {"align_above", "seat"}:
        outcome = "stopped_before_release"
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
        "vertical_gap_before_opening_m": pre_opening_gap,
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
    parser.add_argument("--front-rgb", action="store_true", help="Use front and wrist RGB and joint readings")
    parser.add_argument("--placement-feedback", action="store_true",
                        help="Recheck relative alignment above the target and before opening")
    correction = parser.add_mutually_exclusive_group()
    correction.add_argument("--cross-view", action="store_true",
                        help="Estimate a per-episode front principal point correction from the wrist")
    correction.add_argument("--visual-feedback", action="store_true",
                            help="Replan and verify the pickup using successive wrist RGB observations")
    parser.add_argument("--red-xy", nargs=2, type=float, metavar=("X", "Y"))
    parser.add_argument("--green-xy", nargs=2, type=float, metavar=("X", "Y"))
    parser.add_argument("--urdf", type=Path, default=COURSE_URDF)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if (args.cross_view or args.visual_feedback or args.placement_feedback) and not args.front_rgb:
        parser.error("Camera correction requires --front-rgb")
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 for seed in args.seeds):
        parser.error("Evaluation seeds must be unique nonnegative integers")
    if not set(args.render_seeds).issubset(args.seeds):
        parser.error("Each render seed must also be an evaluation seed")
    if (args.red_xy is None) != (args.green_xy is None):
        parser.error("Provide both --red-xy and --green-xy for a fixed Stack start")
    if args.out.exists():
        parser.error(f"Output directory already exists: {args.out}")

    rendering = args.render_seeds or args.front_rgb
    env = StackEnv(urdf=args.urdf, render_mode="rgb_array" if rendering else None)
    calibration = None
    if args.front_rgb:
        intrinsics, extrinsics = front_calibration(env)
        wrist = env.cameras["wrist"].get_intrinsic_matrix()
        controller = CameraStack(env.urdf, env.action_space.low, env.action_space.high, intrinsics, extrinsics, wrist)
        controller.cross_view_calibration = args.cross_view
        controller.visual_feedback = args.visual_feedback
        controller.placement_feedback = args.placement_feedback
        calibration = {"intrinsics": intrinsics.tolist(), "world_to_camera": extrinsics.tolist(),
                       "wrist_intrinsics": wrist.tolist(), "wrist_from_gripper": controller.wrist_from_tip.tolist()}
    else:
        controller = ScriptedStack(env)
    options = {"red_xy": args.red_xy, "green_xy": args.green_xy} if args.red_xy else None
    args.out.mkdir(parents=True)
    attempts = []
    for seed in args.seeds:
        media = args.out / f"seed_{seed}" if seed in args.render_seeds else None
        result = run_attempt(env, controller, seed, options, media, front_rgb=args.front_rgb)
        if args.cross_view:
            result["front_shift_px"] = controller.front_shift_px.tolist()
        if args.visual_feedback:
            result["feedback"] = controller.feedback_log
        if args.placement_feedback:
            result["placement"] = controller.placement_log
        attempts.append(result)
        print(f"seed {seed}: {result['outcome']} ({result['center_error_m'] * 1000:.2f} mm final error)", flush=True)
    successes = sum(attempt["success"] for attempt in attempts)
    summary = {
        "task": "Stack",
        "policy": "front and wrist RGB with proprioception" if args.front_rgb else "scripted collector with simulator poses",
        "front_calibration": calibration,
        "cross_view": args.cross_view,
        "visual_feedback": args.visual_feedback,
        "placement_feedback": args.placement_feedback,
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
