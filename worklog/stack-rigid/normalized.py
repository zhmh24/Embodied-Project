"""SAPIEN only. Run the normalized Stack wrapper at every simulated tick.

The motor range and jaw-to-angle model are synthetic. These commands
are exclusively consumed by the physics environment.
"""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image

import stack_v2_policy as wrapper
from track1 import evaluate_stack as evaluator
from retreat import jitter


# Artificial symmetric arm encoder spans. Wrist roll has an odd span.
COUNTS = np.array([2600., 2400., 2250., 2400., 3901.])
SCALES = np.r_[COUNTS * 360 / 4095 / 200, 1.]
JAW_TICKS = 1800
MODE = os.getenv("LOOP_MODE", "tracking")
assert MODE in ("free", "tracking", "exposed")
ENCODED = os.getenv("LOOP_ENCODED", "1") == "1"
REFINED = os.getenv("LOOP_REFINED", "1") == "1" and MODE != "free"
PROFILE = json.loads((Path(wrapper.ROOT) / "track1/stack_v2_profile.json").read_text())


class SyntheticBus:
    def __init__(self, measured_angle):
        self.radians = np.array([0., measured_angle, .60, 1.])
        p = PROFILE
        slope = (p["approach"]-p["width"]) / (.6-measured_angle)
        self.percent = np.array([p["close"], p["width"], p["approach"], p["approach"]+.4*slope])

    def read(self, observation):
        q = observation["state"]["right_arm"].astype(float)
        n = np.clip(np.rint(q[:5]*4095/(2*np.pi) + COUNTS/2), 0, COUNTS)
        jaw = np.interp(q[5], self.radians, self.percent)
        return np.r_[n*200/COUNTS-100, np.rint(jaw*JAW_TICKS/100)*100/JAW_TICKS].astype(np.float32)

    def send(self, output):
        q = np.asarray(output, dtype=float)
        assert q.shape == (6,) and np.isfinite(q).all()
        assert abs(q[:5]).max() <= 100 and 0 <= q[5] <= 100
        n = np.floor((q[:5]+100)*COUNTS/200)
        g = np.floor(q[5]*JAW_TICKS/100)*100/JAW_TICKS
        return np.r_[(n-COUNTS/2)*(2*np.pi/4095), np.interp(g, self.percent, self.radians)]


def simulate(env, model, seed, options=None, media_dir=None, *, front_rgb=False):
    assert front_rgb and not options and not media_dir
    assert not model.rescan_home and model.cross_view_calibration
    assert model.rigid_tracking == (MODE != "free")
    assert model.occlusion_tracking == (MODE == "exposed")
    state, initial = env.reset(seed=seed)
    copy = SimpleNamespace(locator=model.locator, wrist_from_tip=model.wrist_from_tip)
    error = jitter(copy, seed)
    cfg = dict(front_K=copy.locator.intrinsics.tolist(),
               front_from_base=copy.locator.world_to_camera.tolist(),
               wrist_K=model.wrist_intrinsics.tolist(), wrist_from_tip=copy.wrist_from_tip.tolist(),
               offline_only=True, cross_view=True, rigid_tracking=MODE != "free", encoder_contact=ENCODED)
    directory = Path(sys.argv[sys.argv.index("--out")+1])
    path = directory / "simulated-only.json"
    path.write_text(json.dumps(cfg))
    os.environ["STACK_V2_CALIBRATION"] = str(path)
    os.environ["STACK_V2_URDF"] = str(env.urdf)
    policy = wrapper.DummyPolicy(wrapper.DummyPolicyConfig())
    policy.enable_normalized()
    policy.set_normalized_scales({"right_arm": SCALES})
    p = policy.controller
    # Permit an explicit simulated comparison without changing the lab default.
    assert not p.rescan_home and p.rigid_tracking == (MODE != "free")
    assert p.encoder_contact == ENCODED
    p.occlusion_tracking = MODE == "exposed"
    p.refined_tracking = REFINED
    width = float(os.getenv("LOOP_WIDTH", ".22"))
    if not .18 <= width <= .26:
        raise ValueError("Unexpected synthetic jaw width")
    bus = SyntheticBus(width)
    tape = None
    inputs = []
    if str(seed) in os.getenv("LOOP_TAPES", "").split(","):
        tape = directory / "tape" / str(seed)
        tape.mkdir(parents=True)
        (tape / "calibration.json").write_text(json.dumps(cfg))
    placeholder = np.zeros((480, 640, 3), np.uint8)
    images = dict(front=placeholder, wrist=placeholder)
    # Render on demand exactly at the policy's image reads.
    read = policy._observe
    sampled = []
    def fresh():
        if policy.reading is None:
            pair = evaluator.read_cameras(env, "front", "wrist")["image"]
            images.update(pair)
            sampled.append(env.steps)
            if tape:
                for view, frame in pair.items():
                    Image.fromarray(frame).save(tape / f"{env.steps}-{view}.png", compress_level=2)
        return read()

    policy._observe = fresh
    first = first_mm = peak = gap = None
    lost = reseat = False
    extra = 0
    status = "plan"
    cap = env.config.max_steps
    jaw_min, jaw_max = 101., -1.
    motion = []

    def advance(target):
        nonlocal state, first, first_mm, peak, lost
        state, _, done, _, info = env.step(target)
        if done:
            env._done = False
            if first is None:
                first = env.steps
                first_mm = peak = info["center_error_m"] * 1000
        if first is not None:
            lost |= not bool(done)
            peak = max(peak, info["center_error_m"] * 1000)

    prompt = "stack the red cube on the green cube"
    try:
        while env.steps < cap:
            q = bus.read(state)
            try:
                command = policy.get_action(dict(prompt=prompt, state=dict(right_arm=q), images=images))
            except RuntimeError as exc:
                if env.steps or "No Stack pickup plan" not in str(exc):
                    raise
                if tape:
                    inputs.append([q.tolist(), None, "plan", True])
                break
            target = bus.send(command)
            if tape:
                inputs.append([q.tolist(), target.tolist(), policy.phase, bool(policy.finished)])
            if policy.finished:
                if status in ("retreat", "reseat_retreat"):
                    extra = min(30, cap-env.steps)
                    for _ in range(extra):
                        advance(target)
                break
            if status != policy.phase:
                status = policy.phase
                motion.append((env.steps, status, round(float(q[5]), 3)))
                if status == "release":
                    gap = env._diagnostics()["vertical_gap_m"]*1000
            if status in ("lift", "carry", "lower", "align_above", "seat", "settle"):
                jaw_min = min(jaw_min, float(q[5]))
                jaw_max = max(jaw_max, float(q[5]))
            reseat |= status == "reseat_close"
            assert status != "survey"
            advance(target)
    finally:
        if policy.plan is not None:
            policy.plan.close()
    if tape:
        (tape/"inputs.json").write_text(json.dumps(dict(mode=MODE, encoder_contact=ENCODED,
                                                       refined_tracking=REFINED, spans=COUNTS.tolist(), jaw=JAW_TICKS,
                                                       width=width, sampled=sampled, rows=inputs)))
    final = env._diagnostics()
    model.front_shift_px = p.front_shift_px
    passed = bool(final["success"])
    outcome = "success" if passed else "stopped_"+status
    if not passed and status in ("retreat", "reseat_retreat"):
        outcome = "off_center" if final["center_error_m"] > .004 else "unstable"
    result = dict(seed=seed, initial_red_position_m=initial["red_position_m"].tolist(),
                  initial_green_position_m=initial["green_position_m"].tolist(),
                  final_red_position_m=final["red_position_m"].tolist(),
                  final_green_position_m=final["green_position_m"].tolist(),
                  first=first, first_mm=first_mm, peak_mm=peak, lost=lost, survey=False, reseat=reseat,
                  jitter=error, gap_mm=gap, extra=extra, steps=env.steps, last_phase=status,
                  success=passed, outcome=outcome, mode=MODE, encoder_contact=ENCODED, jaw_model=width,
                  refined_tracking=REFINED,
                  jaw_at_stop=float(q[5]), jaw_range=[jaw_min,jaw_max] if jaw_min <= jaw_max else None,
                  reads=len(sampled), changes=motion)
    for key in ("center_error_m", "height_error_m", "max_tilt_deg", "stack_contact", "green_on_table",
                "jaws_touch", "max_linear_speed_m_s", "max_angular_speed_rad_s"):
        result[key] = final[key]
    return result


if __name__ == "__main__":
    import stress
    stress.install("degraded", 0., 0.)
    evaluator.run_attempt = simulate
    if "--render-seeds" in sys.argv:
        import frames
        import retreat_frames
        frames.install()
        retreat_frames.install(frames.FrameLog)
    evaluator.main()
