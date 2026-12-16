"""Course file adapter for an approved dual-arm Swap session. No robot I/O."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from track1.arm_spec import COURSE_URDF, TARGET_DELTA_LIMIT
from track1.stack_v2 import matrix
from track1.swap_v2 import SwapV2


@dataclass
class DummyPolicyConfig:
    policy_type: str = "dual_arm"


SIDES = ("left", "right")
LIMITS = np.array([[-110, 110], [-100, 100], [-97, 97], [-95, 95], [-158, 163], [0, 100]])


class DummyPolicy:
    def __init__(self, config):
        if config.policy_type != "dual_arm":
            raise ValueError("Swap requires both arms")
        self.reset()

    def reset(self):
        if getattr(self, "plan", None) is not None:
            self.plan.close()
        self.plan = self.controller = self.scales = None
        self.normalized = self.finished = False
        self.remaining = self.ticks = 0
        self.held = dict.fromkeys(SIDES, 0)
        self.phase = "ready"
        self.fault = False
        self.log_path = None
        self.last_phase = None

    def enable_normalized(self):
        self.normalized = True

    def set_normalized_scales(self, scales):
        if not self.normalized or self.plan is not None:
            raise RuntimeError("Reset before setting calibrated encoder scales")
        self.scales = {}
        for side in SIDES:
            scale = matrix(scales[side+"_arm"], (6,)).copy()
            spans = scale[:5] * (4095 * 200 / 360)
            if (scale[5] != 1 or np.any(spans < 1) or np.any(spans > 4095.001)
                    or not np.allclose(spans, np.rint(spans), atol=.001)):
                raise ValueError("Invalid arm encoder scale")
            self.scales[side] = scale

    def _configure(self, *, calibration=None, urdf=None):
        cfg = os.environ.get("SWAP_CALIBRATION")
        if calibration is None and not cfg:
            raise RuntimeError("SWAP_CALIBRATION must name the measured rig JSON")
        self.cfg = c = calibration if calibration is not None else json.loads(Path(cfg).read_text(encoding="utf-8"))
        self.jaws = c["jaws"]
        if c.get("fixture_only") and os.getenv("SWAP_OFFLINE_FIXTURE") != "1":
            raise RuntimeError("Synthetic camera configuration is for the offline check only")
        bounds = np.tile(LIMITS.astype(float), (2, 1, 1))
        for i, side in enumerate(SIDES):
            j = self.jaws[side]
            lo, hi = j["band"]
            if not (0 <= j["close"] < lo < j["width"] < hi <
                    min(j["approach"], j["release"]) <= max(j["approach"], j["release"]) < j["park"] <= 100):
                raise ValueError("Invalid jaw profile")
            if self.normalized:
                span = self.scales[side][:5]*100
                bounds[i,:5,0] = np.maximum(bounds[i,:5,0], -span)
                bounds[i,:5,1] = np.minimum(bounds[i,:5,1], span)
        self.bounds = bounds
        arms = c.get("arms", {})
        self.zero = np.stack([matrix(arms.get(s, {}).get("joint_zero_deg", [0]*5), (5,)) for s in SIDES])
        self.sign = np.stack([matrix(arms.get(s, {}).get("joint_sign", [1]*5), (5,)) for s in SIDES])
        if not np.isin(self.sign, [-1, 1]).all():
            raise ValueError("Invalid Swap joint direction")
        model = bounds.copy()
        model[:,:5] = np.sort((bounds[:,:5]-self.zero[:,:,None])*self.sign[:,:,None],axis=2)
        qlim = np.deg2rad(model.reshape(12,2))
        origins = {s:matrix(c["origins_m"][s], (3,)) for s in SIDES}
        if any(abs(p[2]) > 1e-6 for p in origins.values()):
            raise ValueError("This policy requires both arm bases on the table plane")
        self.controller = SwapV2(
            urdf or os.getenv("SWAP_URDF", COURSE_URDF), *qlim.T, c["front_K"], c["front_from_table"],
            origins, wrists=c["wrists"], heading=dict(zip(SIDES, matrix(c["heading_rad"], (2,)))),
            distortion=c.get("front_dist"), buffer=matrix(c["buffer_xy_m"], (2,)))
        if calibration is not None:
            from track1.arm_spec import SWAP_PARK
            reset = matrix(c["reset_deg_pct"],(2,6))
            if np.any(reset < bounds[:,:,0]) or np.any(reset > bounds[:,:,1]):
                raise ValueError("Invalid Swap reset")
            for s,arm in self.controller.arms.items():
                park = SWAP_PARK[self.controller.slices[s]][:5]
                if np.any(arm.lower >= arm.upper) or np.any(park < arm.lower) or np.any(park > arm.upper):
                    raise ValueError(f"Unreachable Swap park for {s}")
        folder = os.getenv("SWAP_LOG_DIR") if calibration is None else None
        if folder:
            Path(folder).mkdir(exist_ok=True, parents=True)
            self.log_path = Path(folder) / f"swap-{time.time_ns()}.jsonl"

    def _observe(self):
        return {"state":{"arm":self.q.copy()},
                "image":{name:self.images[name] for name in self.controller.views}}

    def _update(self, inputs):
        if self.normalized and self.scales is None:
            raise RuntimeError("Missing normalized encoder scales")
        if self.controller is None:
            self._configure()
        prompt = inputs["prompt"].strip().lower()
        if prompt != "swap the red and green cubes" and not (
                prompt == "sort the cubes by color" and self.cfg.get("allow_sort_transport") is True):
            raise ValueError("Swap requires an approved dual-arm task")
        self.images = inputs["images"]
        for view in ("front", "left_wrist", "right_wrist"):
            frame = self.images[view]
            if frame.shape != (480,640,3) or frame.dtype != np.uint8:
                raise ValueError("Expected three 640x480 RGB uint8 images")
        native = np.stack([matrix(inputs["state"][s+"_arm"], (6,)) for s in SIDES])
        if self.normalized:
            from joint_units import normalized_to_degrees
            if np.any(abs(native[:,:5]) > 100):
                raise ValueError("Invalid normalized state")
            native = np.stack([normalized_to_degrees(row, self.scales[s])
                               for s, row in zip(SIDES, native, strict=True)])
        if np.any(native < self.bounds[:,:,0]-.01) or np.any(native > self.bounds[:,:,1]+.01):
            raise ValueError("Joint reading outside configured limits")
        self.measured = native.copy()
        self.q = np.deg2rad(np.c_[(native[:,:5]-self.zero)*self.sign, native[:,5]]).reshape(-1)
        for i, side in enumerate(SIDES):
            jaw = native[i,5]
            lo, hi = self.jaws[side]["band"]
            self.held[side] = self.held[side]+1 if lo <= jaw <= hi else 0
            # Geometry uses only grip confirmation and open/park confirmation.
            self.q[6*i+5] = 1. if jaw >= (hi+self.jaws[side]["release"])/2 else (
                .33 if self.held[side] >= 6 else 0.)
        if self.plan is None:
            initial = matrix(self.cfg["reset_deg_pct"], (2, 6))
            if np.any(np.abs(native-initial) > 5):
                raise ValueError("Check console reset and units before Swap")
            self.command = native.astype(float)
            self.plan = self.controller.phases(self._observe, initial=self.q.copy())
        if not self.remaining and not self.finished:
            wp = next(self.plan, None)
            if wp is None:
                self.finished = True
                if self.controller.status != "complete":
                    raise RuntimeError("Swap stopped at " + self.controller.status)
            else:
                self.phase = wp.phase
                side, phase = wp.phase.split("_", 1)
                self.active = i = SIDES.index(side)
                q = wp.target.reshape(2,6)[i]
                jaw_key = ("park" if q[5] > .9 else "close" if q[5] == 0
                           else "approach" if q[5] < .63 else "release")
                self.goal = np.r_[np.rad2deg(q[:5])*self.sign[i]+self.zero[i], self.jaws[side][jaw_key]]
                if (np.any(self.goal < self.bounds[i,:,0]-.001)
                        or np.any(self.goal > self.bounds[i,:,1]+.001)):
                    raise ValueError("Waypoint exceeds calibrated limits")
                jaw_ticks = int(np.ceil(abs(self.command[i,5]-self.goal[5]) / 1.5))
                self.remaining = max(wp.steps, jaw_ticks + 6)
        if not self.finished:
            step = np.r_[np.rad2deg(TARGET_DELTA_LIMIT[:5]), 1.5]
            row = self.command[self.active]
            row += np.clip(self.goal-row, -step, step)
            self.remaining -= 1
        command = self.command
        if self.normalized:
            from joint_units import degrees_to_normalized
            command = np.stack([degrees_to_normalized(row, self.scales[s])
                                for s, row in zip(SIDES, command, strict=True)])
        return command.astype(np.float32).reshape(12)

    def get_action(self, inputs):
        start = time.perf_counter()
        if getattr(self, "fault", False):
            raise RuntimeError("Reset after a failed Swap")
        try:
            target = self._update(inputs)
            self.ticks += 1
            if self.log_path:
                sample = dict(tick=self.ticks, timestamp=time.time(), phase=self.phase,
                              elapsed_ms=1000*(time.perf_counter()-start), finished=self.finished,
                              measured_deg_pct=self.measured.tolist(), target_deg_pct=self.command.tolist(),
                              transfers=self.controller.events)
                if self.phase != self.last_phase and os.getenv("SWAP_LOG_FRAMES") == "1":
                    # Optional phase snapshots, never used by the controller.
                    from PIL import Image
                    prefix = self.log_path.stem + f"-{self.ticks:04d}"
                    for view in ("front", "left_wrist", "right_wrist"):
                        Image.fromarray(self.images[view]).save(
                            self.log_path.parent / f"{prefix}-{view}.jpg", quality=92)
                    sample["frame_prefix"] = prefix
                self.last_phase = self.phase
                with self.log_path.open("a", encoding="utf8") as stream:
                    stream.write(json.dumps(sample, allow_nan=False)+"\n")
            return target
        except Exception:
            self.fault = True
            raise
