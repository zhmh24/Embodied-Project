"""Run with python -m track1.symmetry.evaluate --out runs/symmetry.jsonl."""
import argparse
import json
from pathlib import Path
import numpy as np

from track1.front_policy import front_calibration, read_cameras
from track1.stack_mount import stack_urdf
from track1.symmetry.policy import SymmetryPolicy
from track1.symmetry.task import ANGLES, RADII


def attempt(env, seed):
    _, info = env.reset(seed=seed)
    wrists = {s: dict(wrist_K=env.cameras[s+"_wrist"].get_intrinsic_matrix()) for s in env.robots}
    policy = SymmetryPolicy(env.urdf, env.action_space.low, env.action_space.high,
                            *front_calibration(env), env.arm_origins, wrists=wrists)
    previous = env.home_action.copy()
    for wp in policy.phases(lambda: read_cameras(env, *policy.views), env.pattern, env.radius_mm):
        other = policy.slices["right" if wp.phase.startswith("left_") else "left"]
        if not np.array_equal(wp.target[other], previous[other]):
            raise RuntimeError("Inactive arm command changed")
        previous = wp.target.copy()
        for _ in range(wp.steps):
            _, _, done, timeout, info = env.step(wp.target)
            if done or timeout or info["fault"]:
                break
        if done or timeout or info["fault"]:
            break
    return dict(seed=seed, pattern=env.pattern, radius_mm=env.radius_mm, steps=env.steps,
                status="success" if info["success"] else info["fault"] or (
                    "timeout" if env.steps >= env.config.max_steps else
                    "not_stable" if policy.status == "complete" else policy.status), **info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--pattern", choices=ANGLES, default="horizontal")
    parser.add_argument("--radius", choices=RADII, type=int, default=80)
    args = parser.parse_args()
    from track1.symmetry.env import SymmetryEnv
    env = SymmetryEnv(args.pattern, args.radius, urdf=stack_urdf(), render_mode="rgb_array")
    try:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with args.out.open("x") as out:
            wins = 0
            for seed in args.seeds:
                row = attempt(env, seed)
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
                wins += row["success"]
            print(wins, "/", len(args.seeds))
    finally:
        env.close()


if __name__ == "__main__":
    main()
