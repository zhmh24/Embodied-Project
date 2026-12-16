"""Sequential swap from front RGB and joint readings. No scene handles."""
import numpy as np

from track1.arm_spec import HOME
from track1.swap_motion import CameraSort
from track1.scripted_lift import Waypoint
from track1.swap import PARK
from track1.stack_inspection import fit_observed_cube


MODES = ("open", "memory", "aligned", "feedback")


class CameraSwap(CameraSort):
    def __init__(self, urdf, low, high, intrinsics, extrinsics, origins, mode="feedback"):
        super().__init__(urdf, low, high, intrinsics, extrinsics, origins, {})
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        # Fixed shared frame in meters. Both base frames have parallel axes.
        self.buffer = origins["left"][:2] + [0.220, -0.055]

    def _read(self, image, color):
        xy = self.locator.locate(image, color, max_residual_px=10)
        if xy is None:
            return None
        view = (image, self.locator.intrinsics, self.locator.world_to_camera)
        fit = fit_observed_cube(self, [view], color, xy, tabletop=True)
        return np.r_[xy, 0.] if fit is None else fit

    def _refine(self, reading, color, tip, offset):
        if self.mode != "feedback":
            return offset
        return super()._refine(reading, color, tip, offset)

    def phases(self, observe):
        self.events = []
        self.starts = {}
        self.status = "initial_detection"
        target = np.tile(HOME, 2)
        for side in ("left", "right"):
            target[self.slices[side]] = PARK[self.slices[side]]
            yield Waypoint(f"{side}_clear", target.copy(), 26)
            if np.max(np.abs(observe()["state"]["arm"] - target)) > .025:
                self.status = "clear_failed"
                return
        image = observe()["image"]["front"]
        poses = {c: self._read(image, c) for c in ("red", "green")}
        if any(pose is None for pose in poses.values()):
            return
        # Remember both original goals before either disappears.
        self.starts = {c: pose[:2].copy() for c, pose in poses.items()}
        red, green = self.starts["red"], self.starts["green"]
        moves = [
            ("left", "red", red, self.buffer),
            ("right", "green", green, red),
            ("left", "red", self.buffer, green),
        ]
        correction = None
        for index in range(4):
            if index < 3:
                side, color, source, goal = moves[index]
            elif correction is not None:
                side, color, source, goal = correction
            else:
                break
            yaw = 0.
            if self.mode != "open" and self.events:
                pose = self._read(observe()["image"]["front"], color)
                if pose is None:
                    self.status = "lost_source"
                    return
                source = pose[:2]
                if self.mode in ("aligned", "feedback") and abs(pose[2]) > .035:
                    yaw = float(pose[2])
            self.events.append(dict(side=side, color=color, source_m=source.tolist(), yaw_rad=yaw,
                                    goal_m=goal.tolist()))
            self.centers[side] = goal
            released = False
            self.status = "no_pickup_plan"
            for waypoint in self._phases(observe, color, side, source, yaw=yaw):
                self.status = waypoint.phase
                target = PARK.copy()
                target[self.slices[side]] = waypoint.target
                yield Waypoint(f"{side}_{waypoint.phase}", target, waypoint.steps)
                released |= waypoint.phase == "release"
            if not released:
                return
            self.status = "park"
            yield Waypoint(f"{side}_park", PARK.copy(), 70)
            reading = observe()
            if np.max(np.abs(reading["state"]["arm"] - PARK)) > .025:
                self.status = "park_failed"
                return
            if self.mode == "feedback":
                seen = self._read(reading["image"]["front"], color)
                if seen is None:
                    self.status = "unverified"
                    return
                error = float(np.linalg.norm(seen[:2] - goal))
                self.events[-1]["observed_error_m"] = error
                # At most one corrective transfer, by the arm near the goal.
                # Allow 1 mm for image localization uncertainty.
                if index in (1, 2) and correction is None and error > .009:
                    near = "left" if color == "green" else "right"
                    correction = (near, color, seen[:2], goal)
        yield Waypoint(f"{side}_settle", PARK.copy(), 45)
        self.status = "complete"
