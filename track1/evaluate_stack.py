"""Evaluate the scripted Stack collector on seeded initial positions."""

import argparse
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform

from track1.front_policy import CameraStack, front_calibration, read_cameras
from track1.lift import COURSE_URDF, JOINT_NAMES
from track1.rollout_media import RolloutMedia
from track1.scripted_stack import ScriptedStack
from track1.stack import StackEnv
from track1.stack_mount import stack_urdf


def run_attempt(env, controller, seed, options=None, media_dir=None, *, front_rgb=False):
    _, initial = env.reset(seed=seed, options=options)
    media = RolloutMedia(env, media_dir) if media_dir else None
    final = initial
    phase = "plan"
    ever_grasped = False
    pre_opening_gap = None
    before_release = None
    after_release = None
    phases = controller.phases(lambda: read_cameras(env, "front", "wrist")) if front_rgb else controller.phases(env)
    for waypoint in phases:
        phase = waypoint.phase
        if phase in ("ease", "release") and before_release is None:
            pre_opening_gap = final["vertical_gap_m"]
            before_release = (final["red_position_m"] - final["green_position_m"])[:2].copy()
        for _ in range(waypoint.steps):
            _, _, terminated, truncated, final = env.step(waypoint.target)
            ever_grasped |= final["grasped"]
            if media:
                media.record()
            if terminated or truncated:
                break
        if phase == "release":
            after_release = (final["red_position_m"] - final["green_position_m"])[:2].copy()
        if terminated or truncated:
            break
    if media:
        media.finish()
    if final["success"]:
        outcome = "success"
    elif phase in ("plan", "survey"):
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
        "offset_before_opening_m": None if before_release is None else before_release.tolist(),
        "offset_after_opening_m": None if after_release is None else after_release.tolist(),
        "max_tilt_deg": final["max_tilt_deg"],
        "stack_contact": final["stack_contact"],
        "steps": env.steps,
        "last_phase": phase,
        "success": final["success"],
        "outcome": outcome,
    }


def main():
    # Preserve the original visual feedback CLI as well as the geometry CLI.
    import sys
    if {"--visual-feedback", "--placement-feedback"}.intersection(sys.argv[1:]):
        from track1.evaluate_feedback_stack import main as evaluate_feedback
        return evaluate_feedback()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--render-seeds", nargs="+", type=int, default=[])
    parser.add_argument("--rescan-home", action=argparse.BooleanOptionalAction, default=None,
                        help="Move aside once if the simulated home pose occludes the red cube")
    parser.add_argument("--rigid-tracking", action=argparse.BooleanOptionalAction, default=None,
                        help="Keep grasp orientation and fit wrist translation. Default on for the Stack camera profile")
    parser.add_argument("--occlusion-tracking", action=argparse.BooleanOptionalAction, default=None,
                        help="Fit exposed cube edges if the simulated Stack wrist blocks the initial view")
    parser.add_argument("--gradual-release", action="store_true",
                        help="Stage the simulated jaw opening before retracting")
    parser.add_argument("--offset-mm", choices=(17,19,20,21,22,23,25), type=int,
                        help="Horizontal Stack tip offset from cube center in mm")
    parser.add_argument("--pickup-mm", choices=(27, 28, 29), type=int,
                        help="Stack fingertip frame height above table for RGB trials")
    parser.add_argument("--front-profile", choices=['stack'], help="Rectified course camera view")
    parser.add_argument("--front-rgb", action="store_true", help="Use front and wrist RGB and joint readings")
    parser.add_argument("--cross-view", action=argparse.BooleanOptionalAction, default=None,
                        help="Estimate a per-episode front principal point correction from the wrist")
    parser.add_argument("--red-xy", nargs=2, type=float, metavar=("X", "Y"))
    parser.add_argument("--green-xy", nargs=2, type=float, metavar=("X", "Y"))
    parser.add_argument("--urdf", type=Path, help="Override the Stack profile's prepared SO-101 model")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.urdf is None:
        args.urdf = stack_urdf() if args.front_rgb and args.front_profile == "stack" else COURSE_URDF
    if args.rescan_home is None:
        args.rescan_home = args.front_rgb and args.front_profile == "stack"
    if args.rescan_home and not (args.front_rgb and args.front_profile == "stack"):
        parser.error("--rescan-home needs --front-rgb --front-profile stack")
    if args.rigid_tracking is None:
        args.rigid_tracking = args.front_rgb and args.front_profile == "stack"
    if args.rigid_tracking and not args.front_rgb:
        parser.error("--rigid-tracking requires --front-rgb")
    if args.gradual_release and not args.front_rgb:
        parser.error("--gradual-release requires --front-rgb")
    if args.offset_mm is not None and not args.front_rgb:
        parser.error("--offset-mm requires --front-rgb")
    if args.pickup_mm is not None and not args.front_rgb:
        parser.error("--pickup-mm requires --front-rgb")
    if args.cross_view is None:
        args.cross_view = args.front_rgb and args.front_profile == "stack"
    if args.cross_view and not args.front_rgb:
        parser.error("--cross-view requires --front-rgb")
    passive = (args.front_profile == "stack" and args.rigid_tracking
               and args.cross_view and not args.rescan_home)
    if args.occlusion_tracking is None:
        args.occlusion_tracking = passive
    if args.occlusion_tracking and not passive:
        parser.error("--occlusion-tracking needs the stack profile, rigid tracking, cross-view and --no-rescan-home")
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 for seed in args.seeds):
        parser.error("Evaluation seeds must be unique nonnegative integers")
    if not set(args.render_seeds).issubset(args.seeds):
        parser.error("Each render seed must also be an evaluation seed")
    if (args.red_xy is None) != (args.green_xy is None):
        parser.error("Provide both --red-xy and --green-xy for a fixed Stack start")
    if args.out.exists():
        parser.error(f"Output directory already exists: {args.out}")

    rendering = args.render_seeds or args.front_rgb
    env = StackEnv(urdf=args.urdf, front_profile=args.front_profile, render_mode="rgb_array" if rendering else None)
    calibration = None
    if args.front_rgb:
        intrinsics, extrinsics = front_calibration(env)
        wrist = env.cameras["wrist"].get_intrinsic_matrix()
        controller = CameraStack(env.urdf, env.action_space.low, env.action_space.high, intrinsics, extrinsics, wrist)
        controller.cross_view_calibration = args.cross_view
        controller.gradual_release = args.gradual_release
        controller.rescan_home = args.rescan_home
        controller.rigid_tracking = args.rigid_tracking
        controller.occlusion_tracking = args.occlusion_tracking
        if args.offset_mm is not None:
            controller.pickup_offset_m = args.offset_mm / 1000
        if args.pickup_mm is not None:
            controller.pickup_height_m = args.pickup_mm / 1000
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
        attempts.append(result)
        print(f"seed {seed}: {result['outcome']} ({result['center_error_m'] * 1000:.2f} mm final error)", flush=True)
    successes = sum(attempt["success"] for attempt in attempts)
    summary = {
        "front_profile": args.front_profile,
        "task": "Stack",
        "policy": "front and wrist RGB with proprioception" if args.front_rgb else "scripted collector with simulator poses",
        "front_calibration": calibration,
        "cross_view": args.cross_view,
        "gradual_release": args.gradual_release,
        "rescan_home": args.rescan_home,
        "rigid_tracking": args.rigid_tracking,
        "occlusion_tracking": args.occlusion_tracking,
        "pickup_height_m": controller.pickup_height_m if args.front_rgb else None,
        "pickup_offset_m": controller.pickup_offset_m if args.front_rgb else None,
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
