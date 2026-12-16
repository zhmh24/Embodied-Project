"""Adapt the simulation RGB planners to the course console's measured rig."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

from track1.front_policy import CameraSort, CameraStack, FrontPolicy
from track1.arm_spec import TARGET_DELTA_LIMIT
from track1.kinematics import UrdfKinematics


TASKS = {
    "lift the cube": "lift",
    "stack the red cube on the green cube": "stack",
    "sort the cubes by color": "sort",
}
# The gripper bus clamps commands at 0% even though the console accepts -10%.
CONSOLE_LOW = np.array([-110., -100., -97., -95., -158., 0.])
CONSOLE_HIGH = np.array([110., 100., 97., 95., 163., 100.])


def array(value, shape, name):
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"{name} requires finite values with shape {shape}")
    return result


class ArmMap:
    """Affine conversion in console joint order, including jaw percentage."""

    def __init__(self, spec):
        sign = array(spec["joint_sign"], (5,), "joint_sign")
        if not np.isin(sign, [-1, 1]).all():
            raise ValueError("Each joint_sign must be +1 or -1")
        zero = array(spec["joint_zero_deg"], (5,), "joint_zero_deg")
        percent = array(spec["gripper_percent"], (2,), "gripper_percent")
        radians = array(spec["gripper_rad"], (2,), "gripper_rad")
        if not (0 <= percent[0] < percent[1] <= 100 and radians[0] <= 0 < .65 <= radians[1]):
            raise ValueError("Jaw calibration must increase from closed to open and cover 0 to .65 rad")
        slope = (percent[1] - percent[0]) / (radians[1] - radians[0])
        self.offset = np.r_[zero, percent[0] - slope * radians[0]]
        self.scale = np.r_[sign * (180 / np.pi), slope]
        # Use the surveyed aperture interval, even for partial-range calibrations.
        self.minimum = CONSOLE_LOW.copy()
        self.maximum = CONSOLE_HIGH.copy()
        self.minimum[5], self.maximum[5] = percent

    def to_model(self, native):
        return (native - self.offset) / self.scale

    def to_console(self, model):
        return model * self.scale + self.offset


class Camera:
    def __init__(self, spec, transform_name):
        if spec["image_size"] != [640, 480]:
            raise ValueError("Calibrate on the console's 640 x 480 RGB pixel grid")
        raw_k = array(spec["intrinsics"], (3, 3), "intrinsics")
        self.k = array(spec.get("rectified_intrinsics", raw_k), (3, 3), "rectified_intrinsics")
        for k in (raw_k, self.k):
            if (k[0, 0] <= 0 or k[1, 1] <= 0 or k[0, 1] != 0 or k[1, 0] != 0
                    or not np.allclose(k[2], [0, 0, 1])):
                raise ValueError("Invalid pinhole intrinsics (expected zero skew and positive focal lengths)")
        self.ex = array(spec[transform_name], (3, 4), transform_name)
        rotation = self.ex[:, :3]
        if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
                or np.linalg.det(rotation) <= 0):
            raise ValueError(f"{transform_name} needs a proper rotation")
        distortion = array(spec["distortion"], (5,), "distortion [k1,k2,p1,p2,k3]")
        self.maps = (cv2.initUndistortRectifyMap(
            raw_k, distortion, None, self.k, (640, 480), cv2.CV_16SC2,
        ) if np.any(distortion) or not np.array_equal(raw_k, self.k) else None)

    def rectify(self, rgb):
        return rgb if self.maps is None else cv2.remap(rgb, *self.maps, cv2.INTER_LINEAR)


@dataclass
class DummyPolicyConfig:
    policy_type: str = "single_arm"


class DummyPolicy:
    def __init__(self, config, *, profile=None, urdf=None):
        if config.policy_type not in {"single_arm", "dual_arm"}:
            raise ValueError("Expected single_arm or dual_arm")
        self.mode = config.policy_type
        if profile is not None:
            self.profile = profile
            self.urdf = Path(urdf)
            self.reset()
            return
        path = os.environ.get("TRACK1_RIG_PROFILE")
        if not path:
            raise ValueError("Set TRACK1_RIG_PROFILE to the measured rig JSON (see configs/rig.template.json)")
        path = Path(path).expanduser().resolve()
        self.profile = json.loads(path.read_text(encoding="utf-8-sig"))
        self.urdf = path.parent / self.profile["urdf"]
        self.reset()

    def reset(self):
        if getattr(self, "plan", None) is not None:
            self.plan.close()
        self.task = None
        self.plan = None
        self.phase = "ready"
        self.reason = ""
        self.last = None
        self.previous_angles = None
        self.goal = None
        self.reading = None

    def _configure(self, task):
        self.sides = ("left", "right") if task == "sort" else ("right",)
        if (task == "sort") != (self.mode == "dual_arm"):
            raise ValueError("Task prompt and selected arm mode disagree")
        self.arms = [ArmMap(self.profile["arms"][side]) for side in self.sides]
        for side, arm in zip(self.sides, self.arms):
            if "native_limits_deg" in self.profile["arms"][side]:
                limits = array(self.profile["arms"][side]["native_limits_deg"], (5,), "joint spans")
                arm.minimum[:5] = np.maximum(arm.minimum[:5], -limits)
                arm.maximum[:5] = np.minimum(arm.maximum[:5], limits)
        kinematics = UrdfKinematics(self.urdf)
        low, high = kinematics.limits.T.copy()
        for arm in self.arms:
            bounds = np.sort([arm.to_model(arm.minimum), arm.to_model(arm.maximum)], axis=0)
            low, high = np.maximum(low, bounds[0]), np.minimum(high, bounds[1])
        if np.any(low >= high):
            raise ValueError("Rig calibration and model joint limits do not overlap")
        self.cameras = {"front": Camera(self.profile["front"], "world_to_camera")}
        front = self.cameras["front"]
        args = (self.urdf, low, high, front.k, front.ex)
        if task == "stack":
            wrist = Camera(self.profile["wrist"], "wrist_from_tip")
            self.cameras["wrist"] = wrist
            self.controller = CameraStack(*args, wrist.k, kinematics=kinematics)
            self.controller.wrist_from_tip = wrist.ex
        elif task == "sort":
            spec = self.profile["sort"]
            origins = {s: array(spec["origins_m"][s], (3,), s+" base") for s in self.sides}
            centers = {s: array(spec["centers_m"][s], (2,), s+" region") for s in self.sides}
            if (not np.allclose(origins["right"], 0, atol=1e-5)
                    or abs(origins["left"][2]) > 1e-5 or origins["left"][1] <= 0
                    or centers["left"][1] <= centers["right"][1]):
                raise ValueError("Expected parallel tabletop bases in right-base coordinates (+y left)")
            self.controller = CameraSort(*args, origins, centers, kinematics=kinematics)
        else:
            self.controller = FrontPolicy(*args, kinematics=kinematics)
        self.task = task

    def _observe(self):
        # Rectify only observations actually requested by the visual planner.
        if self.reading is None:
            images = {name: camera.rectify(self.images[name]) for name, camera in self.cameras.items()}
            state = {"right_arm": self.measured[-1], "arm": self.measured.ravel()}
            self.reading = {"image": images, "state": state}
        return self.reading

    def _lift_center(self, rgb):
        locator = self.controller.locator
        xy = locator.locate(rgb)
        if xy is None:
            xy = locator.locate_oriented(rgb)
        if xy is not None:
            return xy
        # Compression can leave a thin spur on an otherwise valid outline.
        # Retry the same geometric checks only for a single dominant component.
        pixels = locator._colored_pixels(rgb, "red")
        if pixels is None:
            return None
        mask = np.zeros(rgb.shape[:2], np.uint8)
        u, v = pixels.astype(int).T
        mask[v, u] = 1
        clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(clean)
        if count < 2:
            return None
        best = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
        if stats[best, cv2.CC_STAT_AREA] < .90 * len(pixels):
            return None
        filtered = rgb.copy()
        filtered[labels != best] = 0
        xy = locator.locate(filtered)
        return xy if xy is not None else locator.locate_oriented(filtered)

    def _phases(self):
        if self.task != "lift":
            for waypoint in self.controller.phases(self._observe):
                if self.task == "sort" and waypoint.phase.endswith("_park"):
                    side = waypoint.phase.split("_")[0]
                    if self.phase == f"{side}_retreat":
                        # Already verified open and raised above this outer region.
                        # Hold here while the other arm moves in its workspace.
                        continue
                yield waypoint
            return
        rgb = self._observe()["image"]["front"]
        xy = self._lift_center(rgb)
        if xy is None:
            self.reason = "red cube not localized"
            return
        self.controller.pickup_xy = xy.tolist()
        phases, _ = self.controller.plan(xy)
        if not phases:
            self.reason = "target outside IK tolerance"
        for waypoint in phases:
            if waypoint.phase == "lift" and self.measured[-1, 5] < .05:
                self.reason = "closed jaw without grasp aperture"
                return
            yield waypoint

    def _hold(self, reason):
        self.phase = "hold"
        self.reason = self.reason or reason
        # Keep jaw pressure if a cube is held. Stop further arm motion.
        self.last[:, :5] = self.measured[:, :5]
        self.plan.close()
        print(f"[Track 1] {self.task} holding position: {self.reason}", file=sys.stderr, flush=True)

    def _next(self):
        waypoint = next(self.plan, None)
        if waypoint is None:
            self._hold("planner returned after " + self.phase)
            return
        self.phase = waypoint.phase
        self.active = 0
        self.motion = self.phase
        if self.task == "sort":
            side, self.motion = self.phase.split("_", 1)
            self.active = self.sides.index(side)
        self.goal = self.last.copy()
        target = np.asarray(waypoint.target, dtype=float).reshape(len(self.sides), 6)[self.active]
        # Park the moving arm at the console's episode start. Leave its partner still.
        dest = self.start[self.active] if self.motion == "park" else target
        arm = self.arms[self.active]
        native = arm.to_console(dest)
        if (not np.isfinite(native).all() or np.any(native < arm.minimum - 1e-4)
                or np.any(native > arm.maximum + 1e-4)):
            self._hold(f"{self.phase} exceeds the calibrated range")
            return
        self.goal[self.active] = dest
        self.ticks = self.dwell = 0
        self.timeout = max(90, waypoint.steps * 2)
        self.reference_steps = waypoint.steps
        if self.task == "sort":
            # Start the next transit once feedback confirms arrival. Allow
            # a short extra dwell for the jaw to grip or release the block.
            self.min_dwell = {"close": 4, "release": 2}.get(self.motion, 1)
        elif self.task == "stack":
            self.min_dwell = 1
        else:
            self.min_dwell = 6 if self.motion == "close" else 2

    def _arrived(self):
        index = self.active
        goal, measured = self.goal[index], self.measured[index]
        closing = abs(goal[5]) < 1e-6
        # A grasped cube prevents the jaw from reaching the closed setpoint.
        jaw_ok = measured[5] < .55 if closing else abs(measured[5] - goal[5]) < .045
        if not jaw_ok or np.max(abs(self.last[index] - goal)) > 1e-5:
            return False
        error = np.max(abs(measured[:5] - goal[:5]))
        if self.task == "stack":
            # Preserve the contact planner's timing, including the 5 mm
            # lift increments and the 9-tick check before opening. Under
            # load the measured angles can lag even at the correct tip pose.
            if self.motion in {"approach", "carry", "retreat"}:
                return self.ticks >= 4 and error < (.06 if closing else .025)
            return self.ticks >= self.reference_steps and error < (.10 if closing else .04)
        return error < (.035 if closing else .015)

    def get_action(self, observation):
        prompt = observation["prompt"].strip().lower()
        if prompt not in TASKS:
            raise ValueError(f"Unknown course task prompt: {prompt!r}")
        task = TASKS[prompt]
        if self.task is None:
            self._configure(task)
        elif self.task != task:
            raise ValueError("Reset the policy between tasks")
        self.images = observation["images"]
        roles = ("front", "left_wrist", "right_wrist") if task == "sort" else ("front", "wrist")
        for role in roles:
            rgb = self.images[role]
            if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
                raise ValueError(f"{role}: expected 480 x 640 uint8 RGB")
        values = np.stack([array(observation["state"][s+"_arm"], (6,), s+" state") for s in self.sides])
        # A negative gripper reading can occur at the physical stop.
        if np.any(values[:, :5] < CONSOLE_LOW[:5] - 1e-3) or np.any(values > CONSOLE_HIGH + 1e-3):
            raise ValueError("Measured joints exceed console limits")
        if np.any(values[:, 5] < -10):
            raise ValueError("Measured gripper below console range")
        values[:, 5] = np.maximum(0., values[:, 5])
        self.measured = np.stack([arm.to_model(q) for arm, q in zip(self.arms, values)])
        self.reading = None
        if self.last is None:
            self.last = self.measured.copy()
            self.start = self.measured.copy()
            self.plan = self._phases()
            self._next()
        elif self.phase != "hold":
            self.dwell = self.dwell + 1 if self._arrived() else 0
            if self.dwell >= self.min_dwell:
                self._next()
            elif self.ticks >= self.timeout:
                self._hold(f"tracking timeout at {self.phase}")
        if self.phase != "hold":
            delta = np.broadcast_to(TARGET_DELTA_LIMIT, self.last.shape).copy()
            # Also bound jaw travel in the console's native percent units.
            for i, arm in enumerate(self.arms):
                delta[i, 5] = min(delta[i, 5], 4. / arm.scale[5])
            cmd = self.last + np.clip(self.goal - self.last, -delta, delta)
            # If a motor falls behind, do not integrate an increasing error.
            angles = self.measured[:, :5]
            step = delta[:, :5]
            envelope = step
            if task == "stack":
                # Permit loaded-joint deflection while limiting commanded
                # movement to one slew increment per tick.
                envelope = 2 * step
            if task == "sort" and self.previous_angles is not None:
                # Follow the long dual-arm transits at the same command slew.
                # Give a moving joint up to three more measured increments of
                # lead; a stalled or reversing joint receives no extra lead.
                progress = np.sign(self.goal[:, :5] - angles) * (angles - self.previous_angles)
                envelope = step + 3 * np.clip(progress, 0, step)
            self.previous_angles = angles.copy()
            bounded = np.clip(cmd[:, :5], angles - envelope, angles + envelope)
            cmd[:, :5] = self.last[:, :5] + np.clip(bounded - self.last[:, :5], -step, step)
            self.last = cmd
            self.ticks += 1
        command = np.stack([arm.to_console(q) for arm, q in zip(self.arms, self.last)])
        return np.clip(command, CONSOLE_LOW, CONSOLE_HIGH).ravel().astype(np.float32)
