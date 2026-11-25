"""Stack and Sort policies using calibrated front RGB and joint readings."""

import numpy as np

from track1.front_cube import FrontCubeLocator
from track1.lift import CUBE_HALF, HOME
from track1.scripted_lift import ArmPlanner, Waypoint
from track1.scripted_sort import plan_sort_pickup
from track1.sort import SORT_TARGETS


def front_calibration(env):
    """Static simulation calibration, set once before the evaluation."""
    camera = env.cameras["front"]
    return camera.get_intrinsic_matrix(), camera.get_extrinsic_matrix()


def read_cameras(env, *views):
    observation = env._observation()
    observation["image"] = env.render_cameras(*views)
    return observation


class FrontPolicy(ArmPlanner):
    def __init__(self, urdf, low, high, intrinsics, extrinsics):
        super().__init__(urdf, low, high)
        self.locator = FrontCubeLocator(intrinsics, extrinsics)

    def _tip(self, joints, origin):
        tip = self._tip_transform(joints[:5]).astype(float)
        tip[:3, 3] += origin
        return tip

    def _grasp_offset(self, xy, tip):
        cube = np.eye(4)
        cube[:3, 3] = [*xy, CUBE_HALF]
        return np.linalg.solve(tip, cube)

    def _refine(self, reading, color, tip, offset):
        pose = tip @ offset
        estimate = self.locator.refine_held_xy(reading["image"]["front"], color, pose)
        if estimate is not None:
            pose[:2, 3] = estimate
            offset = np.linalg.solve(tip, pose)
        return offset


class CameraStack(FrontPolicy):
    # Tune on development starts to compensate for the arm sag and inward
    # displacement measured during lowering and jaw opening.
    placement_bias_m = 0.002
    max_opening_gap_m = 0.008

    def __init__(self, urdf, low, high, intrinsics, extrinsics, wrist_intrinsics):
        super().__init__(urdf, low, high, intrinsics, extrinsics)
        self.wrist_intrinsics = wrist_intrinsics
        # URDF camera-link pose with the identity camera mount used by the
        # environment. Map SAPIEN's camera axes to the pinhole projection axes.
        tip = self._tip_transform(HOME[:5])
        camera_link = next(link for link in self.model.links if link.name == "camera_link")
        wrist = camera_link.entity_pose.to_transformation_matrix()
        cv_from_sapien = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
        self.wrist_from_tip = cv_from_sapien @ np.linalg.solve(wrist, tip)[:3, :]

    def _read_held(self, reading, tip, offset):
        prior = tip @ offset
        wrist_extrinsics = self.wrist_from_tip @ np.linalg.inv(tip)
        measured = self.locator.refine_held_pose(
            reading["image"]["front"], reading["image"]["wrist"], prior,
            self.wrist_intrinsics, wrist_extrinsics,
        )
        return prior if measured is None else measured

    def phases(self, observe):
        image = observe()["image"]["front"]
        red = self.locator.locate(image)
        green = self.locator.locate(image, "green")
        if red is None:
            return
        pickup, _ = self.plan(red)
        if not pickup:
            return
        yield from pickup[:-1]
        origin = np.zeros(3)
        joints = observe()["state"]["right_arm"]
        if joints[5] < 0.05:
            return
        tip = self._tip(joints, origin)
        offset = self._grasp_offset(red, tip)
        yield Waypoint("lift", pickup[-1].target, 36)
        reading = observe()
        joints = reading["state"]["right_arm"]
        if joints[5] < 0.05:
            return
        tip = self._tip(joints, origin)
        held = self._read_held(reading, tip, offset)
        offset = np.linalg.solve(tip, held)
        green_update = self.locator.locate(reading["image"]["front"], "green")
        if green_update is not None:
            green = green_update
        if green is None:
            return
        carry, error = self._solve_held_position(tip, held, [*green, 0.115], joints[:5])
        if error > 0.025:
            return
        yield Waypoint("carry", np.r_[carry, 0.0], 55)
        reading = observe()
        joints = reading["state"]["right_arm"]
        if joints[5] < 0.05:
            return
        tip = self._tip(joints, origin)
        held = self._read_held(reading, tip, offset)
        offset = np.linalg.solve(tip, held)
        release_xy = green + self.placement_bias_m * green / np.linalg.norm(green)
        release_position = [*release_xy, 3 * CUBE_HALF + 0.003]
        lower, error = self._solve_held_position(
            tip, held, release_position, joints[:5],
        )
        if error > 0.006:
            return
        yield Waypoint("lower", np.r_[lower, 0.0], 40)
        reading = observe()
        tip = self._tip(reading["state"]["right_arm"], origin)
        lowered = self._read_held(reading, tip, offset)
        lowest = lowered[2, 3] - CUBE_HALF * np.abs(lowered[2, :3]).sum()
        if lowest - 2 * CUBE_HALF > self.max_opening_gap_m:
            return
        yield Waypoint("release", np.r_[lower, 0.65], 25)
        yield Waypoint("retreat", np.r_[carry, 0.65], 96)


class CameraSort(FrontPolicy):
    def __init__(self, urdf, low, high, intrinsics, extrinsics, origins, centers):
        super().__init__(urdf, low, high, intrinsics, extrinsics)
        self.origins = origins
        self.centers = centers
        self.slices = {"left": slice(0, 6), "right": slice(6, 12)}

    def _phases(self, observe, color, side, xy):
        origin = self.origins[side]
        arm_slice = self.slices[side]
        pickup = plan_sort_pickup(self, xy - origin[:2])
        if not pickup:
            return
        yield from pickup
        joints = observe()["state"]["arm"][arm_slice]
        if joints[5] < 0.05:
            return
        tip = self._tip(joints, origin)
        offset = self._grasp_offset(xy, tip)
        radial = xy - origin[:2]
        lift_xy = xy - 0.002 * radial / np.linalg.norm(radial)
        for height in (0.040, 0.075):
            lift, error = self._solve_held_position(
                tip, tip @ offset, [*lift_xy, height], joints[:5], origin, preserve_rotation=True,
            )
            if error > 0.014:
                return
            yield Waypoint("lift", np.r_[lift, 0.0], 29)
            reading = observe()
            joints = reading["state"]["arm"][arm_slice]
            if joints[5] < 0.05:
                return
            tip = self._tip(joints, origin)
            offset = self._refine(reading, color, tip, offset)
        center = self.centers[side]
        carry, error = self._solve_held_position(tip, tip @ offset, [*center, 0.115], joints[:5], origin)
        if error > 0.025:
            return
        yield Waypoint("carry", np.r_[carry, 0.0], 75)
        reading = observe()
        joints = reading["state"]["arm"][arm_slice]
        if joints[5] < 0.05:
            return
        tip = self._tip(joints, origin)
        offset = self._refine(reading, color, tip, offset)
        lower, error = self._solve_held_position(
            tip, tip @ offset, [*center, CUBE_HALF + 0.003], joints[:5], origin,
        )
        if error > 0.006:
            return
        yield Waypoint("lower", np.r_[lower, 0.0], 45)
        yield Waypoint("release", np.r_[lower, 0.65], 20)
        yield Waypoint("retreat", np.r_[carry, 0.65], 45)

    def phases(self, observe):
        for color in ("red", "green"):
            side = SORT_TARGETS[color]
            xy = self.locator.locate(observe()["image"]["front"], color)
            if xy is None:
                continue
            released = False
            arm_slice = self.slices[side]
            for waypoint in self._phases(observe, color, side, xy):
                target = np.tile(HOME, 2)
                target[arm_slice] = waypoint.target
                released |= waypoint.phase == "release"
                yield Waypoint(f"{side}_{waypoint.phase}", target, waypoint.steps)
            if not released and 0.05 < observe()["state"]["arm"][arm_slice][-1] < 0.55:
                return
            yield Waypoint(f"{side}_park", np.tile(HOME, 2), 55)
