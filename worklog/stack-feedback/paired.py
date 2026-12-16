"""Paired simulations for pickup and pre-release feedback, with full retreat scoring."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "worklog/stack-calibration")]
from collect import COURSE_URDF, StackConfig, TestEnv, collect
from unittest.mock import patch
from track1 import feedback_policy as fp


class WristBiasEnv(TestEnv):
    """Change the reported wrist zero and corresponding commands after step 30."""
    bias = 0.

    def _observation(self):
        reading = super()._observation()
        if self.steps >= 30:
            reading["state"]["right_arm"][3] += self.bias
        return reading

    def step(self, action):
        if self.steps >= 30 and self.bias:
            action = action.copy()
            action[3] -= self.bias
        return super().step(action)


def trial(env, case, seed, enabled):
    pickup = case == "wrist"
    env.bias = np.deg2rad(-1.) if pickup else 0.
    policy = fp.CameraStack(env.urdf, env.action_space.low, env.action_space.high,
                            *fp.front_calibration(env), env.cameras["wrist"].get_intrinsic_matrix())
    policy.visual_feedback = enabled if pickup else True
    policy.placement_feedback = enabled and not pickup
    generate = policy.phases
    moved_at = None

    def disturb(observe):
        # Evaluation fixture only. The planner sees the same RGB and joint interface.
        nonlocal moved_at
        for waypoint in generate(observe):
            if waypoint.phase == "seat" and moved_at is None:
                pose = env.green.pose
                pos = pose.p.copy()
                pos[1] -= np.copysign(.006, pos[1])
                pose.p = pos
                env.green.set_pose(pose)
                moved_at = env.steps
            yield waypoint

    if not pickup:
        policy.phases = disturb
    with patch("collect.fp", fp):
        result = collect(env, policy, seed)
    result.update(case=case, visual_feedback=policy.visual_feedback,
                  placement_feedback=policy.placement_feedback, moved_at=moved_at,
                  feedback=policy.feedback_log, placement=policy.placement_log)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--urdf", type=Path, default=COURSE_URDF)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output file")
    env = WristBiasEnv(StackConfig(), urdf=args.urdf, render_mode="rgb_array")
    try:
        rows = []
        for case, seed in (("wrist", 15970), ("slide", 16763)):
            for enabled in (False, True):
                row = trial(env, case, seed, enabled)
                rows.append(row)
                print(case, seed, "enabled" if enabled else "control",
                      row["last"], row["final"], round(row["final_mm"], 3), "mm", flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as output:
            json.dump(rows, output, indent=2, allow_nan=False)
    finally:
        env.close()


if __name__ == "__main__":
    main()
