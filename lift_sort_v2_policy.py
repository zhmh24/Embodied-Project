"""Normalized Track 1 console entry point for Lift and Sort."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys

import numpy as np
from joint_units import SINGLE_LIMITS_DEG, degrees_to_normalized, normalized_to_degrees

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from track1.arm_spec import COURSE_URDF, JOINT_NAMES, TARGET_DELTA_LIMIT
from track1.front_policy import CameraSort
from track1.scripted_lift import Waypoint
from track1.stack_v2 import ConsoleStack, matrix
from track1.xy_calibration import corrected


@dataclass
class DummyPolicyConfig:
    policy_type: str = "single_arm"


def read_scale(file):
    # V2 does not call set_normalized_scales for Lift.
    data = json.loads(Path(file).read_text())
    spans = [data[j]["range_max"] - data[j]["range_min"] for j in JOINT_NAMES[:5]]
    return np.r_[np.asarray(spans) * (360 / 4095 / 200), 1.]


class Arm(ConsoleStack):
    # Reuse URDF FK and grip history. These tasks only read the front camera.
    def _sort_grip(self, joints):
        return self._has_grip(joints)


class DummyPolicy:
    def __init__(self, config):
        self.dual = {"single_arm": False, "dual_arm": True}[config.policy_type]
        self.sides = ("left", "right") if self.dual else ("right",)
        self.reset()

    def reset(self):
        self.arms = {}
        self.normalized = False
        self.phase = "ready"
        self.remaining = 0
        self.plan = None
        self.done = False

    def enable_normalized(self):
        self.normalized = True
        key = "SORT_V2_CALIBRATION" if self.dual else "LIFT_V2_CALIBRATION"
        if not os.getenv(key):
            raise RuntimeError(f"Set {key} to the measured camera JSON")
        self.cfg = corrected(json.loads(Path(os.environ[key]).read_text()))
        if not self.dual:
            if not os.getenv("LIFT_V2_FOLLOWER"):
                raise RuntimeError("Set LIFT_V2_FOLLOWER to the right follower calibration JSON")
            self.set_normalized_scales({"right_arm": read_scale(os.environ["LIFT_V2_FOLLOWER"])})

    def set_normalized_scales(self, scales):
        if not self.normalized or self.plan is not None:
            raise RuntimeError("Reset and select Normalized first")
        self.scales = {}
        for side in self.sides:
            scale = matrix(scales[side+"_arm"], (6,)).copy()
            spans = scale[:5] * (4095 * 200 / 360)
            if (scale[5] != 1 or np.any(spans < 1) or np.any(spans > 4095.001)
                    or not np.allclose(spans, np.rint(spans), atol=.001)):
                raise ValueError("Invalid encoder spans")
            self.scales[side] = scale
            arm = Arm(os.getenv("TRACK1_V2_URDF", COURSE_URDF), self.cfg, scale, SINGLE_LIMITS_DEG)
            # Native percentages estimated from the course demonstrations.
            default = (2., 28., 40.) if side == "left" else (20.5, 31., 46.)
            close, width, opened = matrix(self.cfg.get(side+"_jaw", default), (3,))
            if not 0 <= close < width-3 < width+3 < opened <= 100:
                raise ValueError("Expected [closed, holding, open] jaw percentages")
            arm.profile = dict(close=close, band=(width-3, width+3), opened=opened)
            arm.origins = {"right": np.zeros(3), "left": np.array([0., .358, 0.])}
            arm.centers = {k: v[:2]+[.232, 0.] for k,v in arm.origins.items()}
            arm.slices = {side: slice(0, 6)}
            self.arms[side] = arm

    def _observe(self):
        return {"state": {"arm": self.q[self.side]}, "image": {"front": self.rgb}}

    def _model_angles(self, side, degrees):
        return np.deg2rad(degrees)

    def _console_angles(self, side, angles):
        return np.rad2deg(angles)

    def _jaw_target(self, wp):
        profile = self.arms[self.side].profile
        return profile["close" if wp.target[5] == 0 else "opened"]

    def _step(self, cmd):
        limit = np.r_[TARGET_DELTA_LIMIT[:5], 1.5]
        return np.clip(self.target-cmd, -limit, limit)

    def _path(self, arm, color, side, xy, axis):
        if self.dual:
            yield from CameraSort._phases(arm, self._observe, color, side, xy, axis=axis)
        else:
            path, _ = arm.plan(xy, axis=axis)
            yield from path

    def _sequence(self):
        from track1.pickup_feedback import face_axis, recheck, table_pose
        self.adjustments = []
        intent = os.getenv("TRACK1_INTENT") == "1"
        for side in reversed(self.sides):
            self.side = side
            arm = self.arms[side]
            color = "red" if side == "right" else "green"
            pose = None
            if arm.visual_feedback:
                pose = table_pose(arm, self.rgb, color, self.q[side], lift=not self.dual, initial=True)
            if pose is None:
                xy = arm.locator.locate(self.rgb, color, allow_hidden_top=not self.dual)
                axis = None
            else:
                xy, yaw = pose
                axis = face_axis(xy - arm.origins[side][:2], yaw)
            lo, hi = (.101, .257) if self.dual else (-.083, .083)
            if xy is None or not (.15 <= xy[0] <= .314 and lo <= xy[1] <= hi):
                retry = getattr(self, 'retry_center', None)
                if retry is not None:
                    xy = retry(arm.locator, self.rgb, color)
                    axis = pose = None
            if xy is None or not (.15 <= xy[0] <= .314 and lo <= xy[1] <= hi):
                raise RuntimeError(f"Check {color} RGB and front calibration")
            path = self._path(arm, color, side, xy, axis)
            if pose is not None:
                approach = next(path, None)
                if approach is None:
                    raise RuntimeError(f"{side} pickup out of reach")
                yield approach
                new = recheck(arm, self.rgb, color, self.q[side], xy, yaw)
                if new is not None:
                    if not (.15 <= new[0] <= .314 and lo <= new[1] <= hi):
                        raise RuntimeError(f"{side} target moved outside region")
                    self.adjustments.append((side, ((new-xy)*1000).tolist()))
                    path = self._path(arm, color, side, new, axis)
            last = None
            for wp in path:
                if wp.phase in ("lift", "release") and not arm._has_grip(self.q[side]):
                    raise RuntimeError(f"{side} grasp not confirmed")
                if wp.phase == "retreat":
                    minimum = arm.profile["band"][1]
                    if arm.visual_feedback:
                        minimum = (minimum + arm.profile["opened"])/2
                    if self.q[side][5] <= minimum:
                        raise RuntimeError(f"{side} release not confirmed")
                    if arm.visual_feedback:
                        # Move the fixed jaw away from the released face along
                        # tool +X while lifting, before a longer joint-space retreat.
                        seed = self.q[side][:5]
                        reference = arm._tip_transform(seed)
                        reference[:2, 3] += .003*reference[:2, 0]
                        clear, error = arm._vertical_target(reference, .006, seed)
                        if error > .002:
                            raise RuntimeError(f"{side} clearance out of reach")
                        yield Waypoint("clear", np.r_[clear, .65], 10)
                yield wp
                last = wp.phase
                if intent and wp.phase == "close":
                    # A short stationary interval lets the encoder settle.
                    yield Waypoint("grip_wait", wp.target.copy(), 8)
                if intent and ((not self.dual and wp.phase == "lift")
                               or (self.dual and side == "left" and wp.phase == "carry")):
                    if not arm._has_grip(self.q[side]):
                        raise RuntimeError(f"{side} grip lost during transfer")
                    yield Waypoint("intent_hold", wp.target.copy(), 30)
                    return
            # Right placement and parking are required before the left arm
            # can move. A failed lower plan must never start the other arm.
            if intent and self.dual and last == "carry" and arm._has_grip(self.q[side]):
                yield Waypoint("intent_hold", wp.target.copy(), 30)
                return
            if last != ("retreat" if self.dual else "lift"):
                raise RuntimeError(f"{side} incomplete after {last}, check grip and reach")
            if self.dual:
                yield Waypoint("park", np.r_[self.start[side][:5], .65], 70)
                if np.max(abs(self.q[side][:5]-self.start[side][:5])) > .12:
                    raise RuntimeError(f"{side} not parked")

    def get_action(self, inputs):
        prompt = "sort the cubes by color" if self.dual else "lift the cube"
        if not self.normalized or set(self.arms) != set(self.sides) or inputs["prompt"].strip().lower() != prompt:
            raise RuntimeError("Select Lift or Sort with Normalized and calibrated scales")
        frame = inputs["images"]["front"]
        if frame.shape != (480, 640, 3) or frame.dtype != np.uint8:
            raise ValueError("Expected front 640x480 RGB uint8")
        self.q = {}
        for side in self.sides:
            native = matrix(inputs["state"][side+"_arm"], (6,))
            if np.any(abs(native[:5]) > 100) or not 0 <= native[5] <= 100:
                raise ValueError("Invalid normalized joint reading")
            q = normalized_to_degrees(native, self.scales[side]).astype(float)
            q[:5] = self._model_angles(side, q[:5])
            self.q[side] = q
            self.arms[side].record_width(q[5])
        if self.plan is None:
            folder = os.getenv("TRACK1_V2_SNAPSHOTS")
            if folder:
                from PIL import Image
                from time import time_ns
                path = Path(folder)/f"front-{time_ns()}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(frame).save(path)
                print("Saved front RGB", path, flush=True)
            front = frame
            if os.getenv("TRACK1_INTENT") == "1":
                from track1.front_cube import recover_dim_rgb
                front = recover_dim_rgb(frame)
            self.table_fit = self.arms["right"].align_front(self.cfg, front, "sort" if self.dual else "lift")
            if self.dual:
                self.arms["left"].locator = self.arms["right"].locator
            self.start = self.q.copy()
            self.command = {s:q.copy() for s,q in self.q.items()}
            self.plan = self._sequence()
        if not self.done and not self.remaining:
            self.rgb = self.arms["right"].rectify["front"](frame)
            if os.getenv("TRACK1_INTENT") == "1":
                from track1.front_cube import recover_dim_rgb
                self.rgb = recover_dim_rgb(self.rgb)
            wp = next(self.plan, None)
            if wp is None:
                self.done = True
                print("Plan ended, holding target. Verify result visually.", flush=True)
            else:
                self.phase = self.side+"_"+wp.phase
                print("V2", self.phase, flush=True)
                self.target = matrix(wp.target, (6,)).copy()
                self.target[5] = self._jaw_target(wp)
                travel = np.abs(self.target[:5]-self.command[self.side][:5])
                ticks = int(np.ceil(np.max(travel/TARGET_DELTA_LIMIT[:5])))
                self.remaining = max(ticks+5, wp.steps + (9 if wp.phase == "close" else 0))
                if wp.phase in ("close", "release"):
                    # Left Sort release travels 38 percentage points. At 1.5 per
                    # tick it cannot reach the open command in the old 20 ticks.
                    jaw = abs(self.target[5] - self.command[self.side][5])
                    self.remaining = max(self.remaining, int(np.ceil(jaw/1.5))+6)
        if not self.done:
            cmd = self.command[self.side]
            cmd += self._step(cmd)
            self.remaining -= 1
        return np.concatenate([degrees_to_normalized(np.r_[self._console_angles(s,q[:5]), q[5]], self.scales[s])
                               for s,q in self.command.items()])
