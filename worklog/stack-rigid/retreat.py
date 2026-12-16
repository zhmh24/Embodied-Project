"""Check for late Stack failures by finishing retreat and holding another second.

Runs only inside a simulator. Diagnostics never enter the policy inputs.
Optional replay captures exactly the ordered observation calls and waypoint
outputs so that a renderer-free second installation can verify decisions.
"""

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from track1 import evaluate_stack as evaluator


def jitter(controller, seed):
    """Independent per-episode calibration errors, initialized from nominal cameras."""
    draw = np.random.default_rng([9461, seed])
    front = draw.uniform(-2., 2., 2)
    wrist = draw.uniform(-1., 1., 2)
    angles = draw.uniform(-.3, .3, 3)
    loc = controller.locator
    ex = loc.world_to_camera.copy()
    ex[:, 3] -= ex[:, :2] @ (front/1000)
    controller.locator = type(loc)(loc.intrinsics, ex)
    mount = controller.wrist_from_tip.copy()
    mount[:, 3] -= mount[:, :2] @ (wrist/1000)
    mount[:, :3] = mount[:, :3] @ Rotation.from_rotvec(np.deg2rad(angles)).as_matrix()
    controller.wrist_from_tip = mount
    return np.r_[front, wrist, angles].tolist()


class Tape:
    def __init__(self, path, policy):
        self.folder = path
        path.mkdir(exist_ok=False, parents=True)
        self.events = []
        self.joints = []
        self.config = dict(front_K=policy.locator.intrinsics,
                           front_from_base=policy.locator.world_to_camera,
                           wrist_K=policy.wrist_intrinsics,
                           wrist_from_tip=policy.wrist_from_tip,
                           lower=policy.lower, upper=policy.upper,
                           rigid_tracking=policy.rigid_tracking,
                           occlusion_tracking=policy.occlusion_tracking,
                           cross_view=policy.cross_view_calibration, rescan_home=policy.rescan_home)

    def observe(self, obs):
        i = len(self.events)
        for view in ("front", "wrist"):
            Image.fromarray(obs["image"][view]).save(self.folder / f"{i}-{view}.png", compress_level=3)
        self.events.append(dict(read=obs["state"]["right_arm"]))

    def write(self, waypoint):
        self.events.append(dict(target=waypoint.target, steps=waypoint.steps, phase=waypoint.phase))

    def close(self):
        report = dict(camera=self.config, events=self.events)
        (self.folder/"tape.json").write_text(json.dumps(report, default=lambda v: np.asarray(v).tolist()))
        np.save(self.folder / "joints.npy", np.stack(self.joints))


def attempt(env, controller, seed, options=None, media_dir=None, *, front_rgb=False):
    if not front_rgb or options or media_dir:
        raise ValueError("Use seeded RGB inputs only")
    start, initial = env.reset(seed=seed)
    original = controller.locator, controller.wrist_from_tip, controller.rescan_home
    jittered = jitter(controller, seed) if os.environ.get("STACK_JITTER") == "1" else None
    tape = None
    if str(seed) in os.environ.get("STACK_TAPES", "").split(","):
        tape = Tape(Path(os.environ["STACK_TAPE_DIR"]) / str(seed), controller)
        tape.joints.append(start["state"]["right_arm"].copy())

    def observe():
        obs = evaluator.read_cameras(env, "front", "wrist")
        if tape:
            tape.observe(obs)
        return obs

    info = initial
    cap = env.config.max_steps
    first = None
    first_mm = peak = None
    lost = survey = reseat = False
    last = "plan"
    gap = None
    extra = 0

    def advance(target):
        nonlocal info, first, first_mm, lost, peak
        observation, _, done, _, info = env.step(target)
        if tape:
            tape.joints.append(observation["state"]["right_arm"].copy())
        if done:
            # Keep physics running through retreat without changing the
            # 15-tick stability counter or the 700-tick truncation limit.
            env._done = False
            if first is None:
                first = env.steps
                first_mm = peak = info["center_error_m"] * 1000
        if first is not None:
            lost |= not bool(done)
            peak = max(peak, info["center_error_m"] * 1000)

    phases = controller.phases(observe)
    try:
        for action in phases:
            if tape:
                tape.write(action)
            last = action.phase
            if last == "release":
                gap = info["vertical_gap_m"] * 1000
            survey |= last == "survey"
            reseat |= last == "reseat_close"
            for _ in range(min(action.steps, cap - env.steps)):
                advance(action.target)
            if env.steps >= cap:
                break
        if last in ("retreat", "reseat_retreat"):
            extra = min(30, cap - env.steps)
            for _ in range(extra):
                advance(action.target)
    finally:
        phases.close()
        controller.locator, controller.wrist_from_tip, controller.rescan_home = original
        if tape:
            tape.close()
    final = env._diagnostics()
    passed = bool(final["success"])
    why = "success" if passed else "stopped_" + last
    if not passed and last in ("retreat", "reseat_retreat"):
        why = "off_center" if final["center_error_m"] > .004 else "unstable"
    return dict(seed=seed, initial_red_position_m=initial["red_position_m"].tolist(),
                initial_green_position_m=initial["green_position_m"].tolist(),
                final_red_position_m=final["red_position_m"].tolist(),
                final_green_position_m=final["green_position_m"].tolist(),
                center_error_m=final["center_error_m"], height_error_m=final["height_error_m"],
                max_tilt_deg=final["max_tilt_deg"], stack_contact=final["stack_contact"],
                green_on_table=final["green_on_table"], jaws_touch=final["jaws_touch"],
                max_linear_speed_m_s=final["max_linear_speed_m_s"],
                max_angular_speed_rad_s=final["max_angular_speed_rad_s"],
                first=first, first_mm=first_mm, peak_mm=peak, lost=lost, survey=survey, reseat=reseat,
                jitter=jittered, gap_mm=gap, extra=extra, steps=env.steps, last_phase=last,
                success=passed, outcome=why)


def install():
    evaluator.run_attempt = attempt


if __name__ == "__main__":
    import stress
    stress.install("degraded", float(os.getenv("STACK_BIAS_MM", "0")),
                   float(os.getenv("STACK_MOUNT_MM", "0")))
    stress.install_arm()
    install()
    evaluator.main()
