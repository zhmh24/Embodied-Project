"""Renderer-free sequential Swap planner in a calibrated common table frame."""
import numpy as np
from scipy.spatial.transform import Rotation

from track1.arm_spec import HOME, TARGET_DELTA_LIMIT, SWAP_PARK as PARK
from track1.swap_motion import CameraSort
from track1.scripted_lift import Waypoint
from track1.stack_inspection import fit_observed_cube
from track1.stack_v2 import ConsoleLocator, ConsoleStack, Rectifier, extrinsics, intrinsics


class LocalMotion(CameraSort):
    """Reuse Sort's grasp and transfer primitives in one arm's base frame."""
    def __init__(self, urdf, side, sl, calibration, low, high):
        # ConsoleStack parses the URDF and computes FK without SAPIEN.
        self.model = ConsoleStack(urdf, calibration, np.ones(6)*2,
                                  np.tile([-180., 180.], (6, 1)))
        self._tip_transform = self.model._tip_transform
        self.lower = np.maximum(self.model.lower, low[:5])
        self.upper = np.minimum(self.model.upper, high[:5])
        self.origins = {side: np.zeros(3)}
        self.slices = {side: sl}
        self.centers = {}

    def register(self, reading, side, color, source):
        joints = reading["state"]["arm"][self.slices[side]]
        tip = self._tip_transform(joints[:5])
        wrist = self.model.rectify["wrist"](reading["image"][side+"_wrist"])
        view = (wrist, self.model.wrist_intrinsics,
                self.model.wrist_from_tip @ np.linalg.inv(tip))
        result = fit_observed_cube(self, [view], color, source, tabletop=True)
        return None if result is None else result[:2] - source


class SwapV2:
    def __init__(self, urdf, low, high, k, ex, origins, *, wrists, distortion=None,
                 heading=None, buffer=(.220, .303)):
        self.k, self.ex = intrinsics(k), extrinsics(ex)
        self.rectify = Rectifier(self.k, distortion)
        self.locator = ConsoleLocator(self.k, self.ex)
        self.slices = {"left": slice(0, 6), "right": slice(6, 12)}
        self.arms, self.transforms = {}, {}
        self.buffer = np.asarray(buffer)
        for side, sl in self.slices.items():
            t = np.eye(4)
            t[:3, 3] = origins[side]
            t[:3, :3] = Rotation.from_euler("z", (heading or {}).get(side, 0.)).as_matrix()
            self.transforms[side] = t
            cfg = dict(wrists[side], front_K=k, front_from_base=self.ex @ t)
            self.arms[side] = LocalMotion(urdf, side, sl, cfg, low[sl], high[sl])
        self.views = ("front",)

    def _read(self, image, color):
        xy = self.locator.locate(image, color, max_residual_px=10)
        if xy is None:
            return None
        return fit_observed_cube(self, [(image, self.k, self.ex)], color, xy, tabletop=True)

    def _waypoint(self, side, wp):
        sl = self.slices[side]
        delta = np.abs(wp.target - self.last[sl])
        # Retain the exact slew limits. Take up slack only after short motions.
        ticks = int(np.ceil(np.max(delta / TARGET_DELTA_LIMIT)))
        minimum = dict(approach=26, descend=21, close=24, lift=15, carry=26,
                       lower=27, release=18, retreat=20, park=32, align=8)
        steps = max(minimum[wp.phase], ticks + (12 if wp.phase == "park" else 5))
        self.last[sl] = wp.target
        self.status = wp.phase
        return Waypoint(f"{side}_{wp.phase}", self.last.copy(), steps)

    def _transfer(self, observe, side, color, pose, goal):
        t = self.transforms[side]
        arm = self.arms[side]
        rot = t[:2, :2]
        source = rot.T @ (pose[:2] - t[:2, 3])
        yaw = pose[2] - np.arctan2(rot[1, 0], rot[0, 0])
        if abs(yaw) < .035:
            yaw = 0.
        arm.centers[side] = rot.T @ (goal - t[:2, 3])
        ex = self.ex @ t
        arm.locator = ConsoleLocator(self.k, ex)
        event = dict(side=side, color=color, source_m=pose[:2].tolist(),
                     goal_m=goal.tolist(), yaw_rad=float(yaw))
        self.events.append(event)
        def plan():
            return arm._phases(observe, color, side, source, yaw=yaw, height=.028, tilt_deg=0.)
        stream = plan()
        first = next(stream, None)
        if first is None:
            self.status = "no_pickup_plan"
            return False
        yield self._waypoint(side, first)
        self.views = ("front", side+"_wrist")
        delta = arm.register(observe(), side, color, source)
        self.views = ("front",)
        if delta is not None:
            event["wrist_delta_mm"] = (delta * 1000).tolist()
            if np.linalg.norm(delta) > .014:
                self.status = "view_disagreement"
                return False
            if np.linalg.norm(delta) > .0015:
                # Local translation maps BOTH the observed cube and the
                # remembered goal into the active base. Never change memory.
                source += delta
                arm.centers[side] += delta
                ex[:, 3] -= ex[:, :2] @ delta
                arm.locator = ConsoleLocator(self.k, ex)
                stream = plan()
                replanned = next(stream, None)
                if replanned is None:
                    self.status = "alignment_failed"
                    return False
                yield self._waypoint(side, Waypoint("align", replanned.target, 0))
        released = False
        for wp in stream:
            yield self._waypoint(side, wp)
            released |= wp.phase == "release"
        if not released:
            return False
        yield self._waypoint(side, Waypoint("park", PARK[self.slices[side]], 0))
        for _ in range(4):
            reading = observe()
            if np.max(abs(reading["state"]["arm"] - PARK)) < .025:
                break
            yield Waypoint(side+"_wait", PARK.copy(), 5)
        else:
            self.status = "park_failed"
            return False
        seen = self._read(reading["image"]["front"], color)
        if seen is None:
            self.status = "unverified"
            return False
        event["observed_error_m"] = float(np.linalg.norm(seen[:2] - goal))
        return True

    def phases(self, read, *, initial=None):
        self.last = np.tile(HOME, 2) if initial is None else initial.copy()
        self.starts, self.events = {}, []
        self.status = "clear"
        self.views = ("front",)
        def observe():
            data = read()
            data["image"]["front"] = self.rectify(data["image"]["front"])
            return data
        for side, sl in self.slices.items():
            steps = 22
            if initial is not None:
                travel = abs(PARK[sl][:5] - self.last[sl][:5])
                steps = max(32, int(np.ceil(np.max(travel / TARGET_DELTA_LIMIT[:5]))) + 16)
            self.last[sl] = PARK[sl]
            yield Waypoint(side+"_clear", self.last.copy(), steps)
            error = abs(read()["state"]["arm"] - self.last)
            # The untouched follower may deflect at the folded console reset.
            # Require the moving arm to reach park before switching control.
            if (np.max(error[sl]) > .025 or
                    np.max(error) > (.09 if initial is not None and side == "left" else .025)):
                self.status = "clear_failed"
                return
        image = observe()["image"]["front"]
        for color in ("red", "green"):
            seen = self._read(image, color)
            if seen is None:
                self.status = "initial_detection"
                return
            self.starts[color] = seen[:2].copy()
        moves = [("left", "red", self.buffer), ("right", "green", self.starts["red"]),
                 ("left", "red", self.starts["green"])]
        recovery = None
        while moves or recovery:
            if moves:
                side, color, goal = moves.pop(0)
            else:
                side, color, goal = recovery
                recovery = None
            pose = self._read(observe()["image"]["front"], color)
            if pose is None or np.linalg.norm(pose[:2]-goal) > .24:
                self.status = "invalid_source"
                return
            ok = yield from self._transfer(observe, side, color, pose, goal)
            if not ok:
                return
            if (len(self.events) in (2, 3) and recovery is None
                    and self.events[-1]["observed_error_m"] > .009):
                recovery = ("left" if color == "green" else "right", color, goal)
        yield Waypoint(side+"_settle", PARK.copy(), 35)
        self.status = "complete"
