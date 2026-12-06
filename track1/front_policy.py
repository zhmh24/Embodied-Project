"""Stack and Sort policies using calibrated front RGB and joint readings."""

import numpy as np
from scipy.spatial.transform import Rotation

from track1.front_cube import FrontCubeLocator
from track1.stack_inspection import fit_observed_cube, inspect_stack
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

    @staticmethod
    def _tracked_pose(prior, measured):
        # Damp a new outline fit when it implies a poorly reachable placement.
        gain = 0.3
        pose = prior.copy()
        delta = Rotation.from_matrix(measured[:3, :3] @ prior[:3, :3].T)
        pose[:3, :3] = Rotation.from_rotvec(gain * delta.as_rotvec()).as_matrix() @ prior[:3, :3]
        pose[:3, 3] += gain * (measured[:3, 3] - prior[:3, 3])
        return pose

    def _vertical_target(self, reference, height, seed):
        target = reference[:3, 3] + [0.0, 0.0, height]

        def pose_error(q):
            tip = self._tip_transform(q)
            return np.r_[tip[:3, 3] - target,
                         0.12 * (tip[:3, :3] - reference[:3, :3]).ravel()]

        return self._fit(pose_error, seed)

    def _plan_pickup(self, xy):
        # The benchmark resets cubes axis-aligned. Approach a pair of opposing faces.
        axis = np.zeros(3)
        major = np.argmax(np.abs(xy))
        axis[major] = np.sign(xy[major])
        target_xy = xy - 0.021 * axis[:2]
        for tilt in (0, -10, 10):
            approach, err = self._solve([*target_xy, 0.080], HOME[:5], tilt, axis)
            if err > 0.010:
                continue
            grasp, err = self._solve([*target_xy, 0.016], approach, tilt, axis)
            if err > 0.003:
                continue
            reference = self._tip_transform(grasp).astype(float)
            angles = grasp
            lift = []
            for height in np.arange(1, 9) * 0.005:
                angles, err = self._vertical_target(reference, height, angles)
                pose = self._tip_transform(angles)
                rotation = Rotation.from_matrix(pose[:3, :3] @ reference[:3, :3].T)
                if err > 0.001 or rotation.magnitude() > np.deg2rad(1):
                    break
                lift.append(Waypoint("lift", np.r_[angles, 0.0], 4))
            else:
                return (
                    Waypoint("approach", np.r_[approach, 0.60], 50),
                    Waypoint("descend", np.r_[grasp, 0.60], 35),
                    Waypoint("close", np.r_[grasp, 0.0], 26),
                ), lift
        return (), ()

    def _pickup_center(self, reading, prior):
        tip = self._tip_transform(reading["state"]["right_arm"][:5]).astype(float)
        wrist = self.locator.tabletop_red_center(
            reading["image"]["wrist"], self.wrist_intrinsics,
            self.wrist_from_tip @ np.linalg.inv(tip), prior,
        )
        front = self.locator.tabletop_red_center(
            reading["image"]["front"], self.locator.intrinsics,
            self.locator.world_to_camera, prior,
        )
        if wrist is not None and front is not None and np.linalg.norm(wrist - front) > .003:
            return None
        return front if wrist is None else wrist

    def _guarded_pickup(self, observe, red):
        for attempt in range(2):
            pickup, lift = self._plan_pickup(red)
            if not pickup:
                return
            approach, descend, close = pickup
            if attempt == 0:
                yield approach
            # After recovery the jaws are already above the block; start at the
            # new high waypoint so the correction takes place in free space.
            # Reuse the already verified fixed-attitude lift path in reverse.
            for target, steps in ((lift[-1].target, 14), (lift[3].target, 8),
                                  (lift[1].target, 6), (descend.target, 10)):
                yield Waypoint("descend", np.r_[target[:5], .60], steps)
                seen = self._pickup_center(observe(), red)
                if seen is None or np.linalg.norm(seen - red) > .0015:
                    break
            else:
                yield close
                return seen, lift
            # Leave the cube vertically with open jaws before lateral replanning.
            yield Waypoint("pickup_clear", np.r_[lift[-1].target[:5], .60], 18)
            if attempt == 0:
                reading = observe()
                actual = self._tip_transform(reading["state"]["right_arm"][:5])
                if actual[2, 3] < 2 * CUBE_HALF + .010:
                    return
                red = self._pickup_center(reading, red)
                if red is None:
                    return
        return

    def phases(self, observe):
        image = observe()["image"]["front"]
        red = self.locator.locate(image)
        green = self.locator.locate(image, "green")
        if red is None:
            return
        red = self.locator.tabletop_red_center(image, self.locator.intrinsics,
                                               self.locator.world_to_camera, red)
        if red is None:
            return
        result = yield from self._guarded_pickup(observe, red)
        if result is None:
            return
        red, lift = result
        origin = np.zeros(3)
        joints = observe()["state"]["right_arm"]
        if joints[5] < 0.05:
            return
        tip = self._tip(joints, origin)
        offset = self._grasp_offset(red, tip)
        yield from lift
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
        prior = tip @ offset
        held = self._read_held(reading, tip, offset)
        release_xy = green + self.placement_bias_m * green / np.linalg.norm(green)
        release_position = [*release_xy, 3 * CUBE_HALF + 0.003]
        placement_upper = self.upper.copy()
        placement_upper[3] -= 0.40  # Reserve wrist flexion for a constant-attitude vertical lift.
        lower, error = self._solve_held_position(
            tip, held, release_position, joints[:5], upper=placement_upper,
        )
        # At a wrist limit the local solver can leave a tilted or unreachable placement.
        # Try the same target from an unwound wrist before descending.
        if error > 0.006:
            neutral = joints[:5].copy()
            neutral[3:] = 0.0
            lower, error = self._solve_held_position(
                tip, held, release_position, neutral, upper=placement_upper,
            )
        use_tracking = False
        if error > 0.0015:
            tracked = self._tracked_pose(prior, held)
            candidate, residual = self._solve_held_position(
                tip, tracked, release_position, joints[:5], upper=placement_upper,
            )
            if residual < error:
                held, lower, error = tracked, candidate, residual
                use_tracking = True
        if error > 0.006:
            return
        offset = np.linalg.solve(tip, held)
        # Align in free space. All subsequent placement targets share this XY and rotation.
        reference = self._tip_transform(lower).astype(float)
        angles, residual = self._vertical_target(reference, 0.008, lower)
        if residual > 0.001:
            return
        yield Waypoint("align_above", np.r_[angles, 0.0], 68)
        alignment = yield from self._align_for_seat(observe, reference, angles, offset, green, use_tracking)
        if alignment is None:
            return
        reference, angles, actual = alignment
        # Compare vertical joint tracking against the free-space baseline. A supported
        # cube resists further descent; keep the jaws closed if this signal is absent.
        free_lag = actual[2, 3] - self._tip_transform(angles)[2, 3]
        for millimetres in range(7, -11, -1):
            angles, residual = self._vertical_target(reference, millimetres / 1000, angles)
            if residual > 0.001:
                return
            yield Waypoint("seat", np.r_[angles, 0.0], 4)
            actual = self._tip(observe()["state"]["right_arm"], origin)
            lag = actual[2, 3] - self._tip_transform(angles)[2, 3] - free_lag
            if millimetres <= 4 and lag > 0.0007:
                break
        else:
            return
        yield Waypoint("release", np.r_[angles, 0.65], 25)
        release_tip = self._tip_transform(angles).astype(float)
        for height in (0.005, 0.010, 0.015, 0.020, 0.025, 0.030):
            angles, residual = self._vertical_target(release_tip, height, angles)
            if residual > 0.003:
                return
            yield Waypoint("lift_clear", np.r_[angles, 0.65], 4)
        retreat_target = np.r_[carry, 0.65]
        samples = []
        for steps in (16, 7, 7):
            yield Waypoint("retreat", retreat_target, steps)
            samples.append(observe())
        verdict = inspect_stack(self, image, [s["image"]["front"] for s in samples],
                                [s["image"]["wrist"] for s in samples],
                                np.array([s["state"]["right_arm"] for s in samples]))
        if verdict["label"] == "offset":
            yield from self._reseat(observe, np.array(verdict["red_xy"]),
                                    np.array(verdict["green_xy"]), retreat_target)

    def _align_for_seat(self, observe, reference, angles, offset, green, use_tracking):
        origin = np.zeros(3)
        reading = observe()
        actual = self._tip(reading["state"]["right_arm"], origin)
        aligned = self._read_held(reading, actual, offset)
        if use_tracking:
            aligned = self._tracked_pose(actual @ offset, aligned)
        correction = green - aligned[:2, 3]
        if 0.003 < np.linalg.norm(correction) <= 0.012:
            reference[:2, 3] += correction
            angles, residual = self._vertical_target(reference, 0.008, angles)
            if residual > 0.001:
                return
            yield Waypoint("align_above", np.r_[angles, 0.0], 16)
            actual = self._tip(observe()["state"]["right_arm"], origin)
        return reference, angles, actual

    def _reseat(self, observe, red, green, retreat):
        """One local pick-and-place of a stable red cube atop the green cube."""
        axis = np.zeros(3)
        major = np.argmax(abs(red))
        axis[major] = np.sign(red[major])
        xy = red - .028 * axis[:2]
        seed = observe()["state"]["right_arm"][:5]
        # Approach the exposed red cube at stack height; green occupies z <= 30 mm.
        above, err = self._solve([*xy, .085], seed, 0, axis)
        if err > .006:
            return
        grip, err = self._solve([*xy, .050], above, 0, axis)
        if err > .003:
            return
        start = self._tip_transform(grip).astype(float)
        angles = grip
        lift = []
        for height in (.008, .016):
            angles, err = self._vertical_target(start, height, angles)
            if err > .0015:
                return
            lift.append(Waypoint("reseat_lift", np.r_[angles, 0.], 12))

        def placement(delta_xy):
            end = start.copy()
            end[:2, 3] += delta_xy
            q = lift[-1].target[:5]
            moves = []
            for height, count in ((.016, 20), (.006, 12), (.002, 8), (0., 10)):
                q, error = self._vertical_target(end, height, q)
                if error > .0015:
                    return None
                phase = "reseat_align" if height == .016 else "reseat_lower"
                moves.append(Waypoint(phase, np.r_[q, 0.], count))
            clear, error = self._vertical_target(end, .025, q)
            if error > .002:
                return None
            return [*moves, Waypoint("reseat_open", np.r_[q, .65], 25),
                    Waypoint("reseat_clear", np.r_[clear, .65], 24),
                    Waypoint("reseat_retreat", retreat, 25)]

        planned = placement(green - red)
        if planned is None:
            return
        yield Waypoint("reseat_approach", np.r_[above, .60], 28)
        yield Waypoint("reseat_descend", np.r_[grip, .60], 22)
        yield Waypoint("reseat_close", np.r_[grip, 0.], 24)
        if observe()["state"]["right_arm"][5] < .05:
            yield Waypoint("reseat_open", np.r_[grip, .65], 20)
            yield Waypoint("reseat_clear", np.r_[above, .65], 22)
            return
        yield from lift
        reading = observe()
        q = reading["state"]["right_arm"]
        tip = self._tip_transform(q[:5]).astype(float)
        views = [(reading["image"]["front"], self.locator.intrinsics, self.locator.world_to_camera),
                 (reading["image"]["wrist"], self.wrist_intrinsics, self.wrist_from_tip @ np.linalg.inv(tip))]
        seen_green = fit_observed_cube(self, views, "green", green)
        seen_red = fit_observed_cube(self, views, "red", red)
        if seen_green is not None and seen_red is not None:
            updated = placement(seen_green[:2] - seen_red[:2])
            if updated is not None:
                planned = updated
        yield from planned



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
