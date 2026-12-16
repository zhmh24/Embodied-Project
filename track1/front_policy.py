"""Stack and Sort policies using calibrated front RGB and joint readings."""

import numpy as np
from scipy.spatial.transform import Rotation

from track1.front_cube import FrontCubeLocator
from track1.stack_inspection import fit_observed_cube, inspect_stack
from track1.arm_spec import CUBE_HALF, HOME, SORT_TARGETS
from track1.scripted_lift import ArmPlanner, Waypoint


def front_calibration(env):
    """Static simulation calibration, set once before the evaluation."""
    camera = env.cameras["front"]
    return camera.get_intrinsic_matrix(), camera.get_extrinsic_matrix()


def read_cameras(env, *views):
    observation = env._observation()
    observation["image"] = env.render_cameras(*views)
    return observation


class FrontPolicy(ArmPlanner):
    def __init__(self, urdf, low, high, intrinsics, extrinsics, *, kinematics=None):
        super().__init__(urdf, low, high, kinematics=kinematics)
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
    visual_feedback = False
    placement_feedback = False
    _feedback_transform = None

    def _nominal_tip(self, angles):
        return super()._tip_transform(angles)

    def _tip_transform(self, angles):
        if self._feedback_transform is None:
            return self._nominal_tip(angles)
        bias, shift = self._feedback_transform
        tip = self._nominal_tip(angles - bias).astype(float)
        tip[:3, 3] += shift
        return tip

    # Nominal target offset before the measured near-seat correction.
    placement_bias_m = 0.002
    # Median stationary interval before opening in the 30 Hz Stack demos.
    settle_steps = 9
    # URDF fingertip frame height above the tabletop, not cube center height.
    pickup_height_m = 0.028
    wrist_reserve_rad = 0.25
    # Learned from 380 visually inspected placements (fit_release.py).
    # Drift in meters at 23 cm reach, radial slope and transverse drift.
    release_drift = (.001094, .010351, -.00025)

    def __init__(self, urdf, low, high, intrinsics, extrinsics, wrist_intrinsics, *, kinematics=None):
        super().__init__(urdf, low, high, intrinsics, extrinsics, kinematics=kinematics)
        self.wrist_intrinsics = wrist_intrinsics
        # URDF camera-link pose with the identity camera mount used by the
        # environment. Map SAPIEN's camera axes to the pinhole projection axes.
        tip = self._tip_transform(HOME[:5])
        if kinematics is None:
            camera_link = next(link for link in self.model.links if link.name == "camera_link")
            wrist = camera_link.entity_pose.to_transformation_matrix()
        else:
            wrist = kinematics.transform(HOME[:5], link="camera_link")
        cv_from_sapien = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
        self.wrist_from_tip = cv_from_sapien @ np.linalg.solve(wrist, tip)[:3, :]

    @staticmethod
    def _has_grip(joints):
        return joints[5] >= .05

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

    def _plan_pickup(self, xy, yaw=0.):
        # Approach the pair of opposing faces nearest the radial direction.
        axis = np.zeros(3)
        major = np.argmax(np.abs(xy))
        axis[major] = np.sign(xy[major])
        axis = Rotation.from_euler("z", yaw).apply(axis)
        target_xy = xy - 0.021 * axis[:2]
        for tilt in (0, -10, 10):
            approach, err = self._solve([*target_xy, 0.080], HOME[:5], tilt, axis)
            if err > 0.010:
                continue
            grasp, err = self._solve([*target_xy, self.pickup_height_m], approach, tilt, axis)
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

    def _pickup_center(self, reading, prior, yaw=0., calibration_samples=None):
        tip = self._tip_transform(reading["state"]["right_arm"][:5]).astype(float)
        wrist = self.locator.tabletop_red_center(
            reading["image"]["wrist"], self.wrist_intrinsics,
            self.wrist_from_tip @ np.linalg.inv(tip), prior, yaw,
        )
        front = self.locator.tabletop_red_center(
            reading["image"]["front"], self.locator.intrinsics,
            self.locator.world_to_camera, prior, yaw,
        )
        if (calibration_samples is not None and wrist is not None and front is not None
                and tip[2, 3] > .050 and np.linalg.norm(front - prior) < .0008):
            calibration_samples.append(wrist)
        if wrist is not None and front is not None and np.linalg.norm(wrist - front) > .003:
            return None
        return front if wrist is None else wrist

    def _correct_front_center(self, red, samples):
        """Estimate a small front-camera image shift while the open hand is clear."""
        if len(samples) != 2 or np.linalg.norm(samples[0] - samples[1]) >= .0005:
            return False
        wrist = np.mean(samples, axis=0)
        if np.linalg.norm(wrist-red) <= .0015:
            return False
        k = self.locator.intrinsics.copy()
        ex = self.locator.world_to_camera
        points = np.array([[*red, CUBE_HALF], [*wrist, CUBE_HALF]])
        pixels = self.locator._project(points, k, ex)
        delta = pixels[0] - pixels[1]
        if not 1.5 < np.linalg.norm(delta) <= 8:
            return False
        # The shift is unobservable from a single stationary front view.
        # Trust the wrist only for a local, per-episode principal point update.
        k[:2, 2] += delta
        self.locator = type(self.locator)(k, ex)
        self.front_shift_px = delta
        return True

    def _guarded_pickup(self, observe, red, yaw=0.):
        from track1.stack_feedback import sample, update_at_clearance

        reacquire = False
        for attempt in range(2):
            pickup, lift = self._plan_pickup(red, yaw)
            if not pickup:
                return
            approach, descend, close = pickup
            feedback = self.visual_feedback and (attempt == 0 or reacquire)
            samples = [] if attempt == 0 and self.cross_view_calibration and not feedback else None
            if attempt == 0:
                yield approach
                if feedback:
                    first = sample(self, observe())
                if samples is not None:
                    self._pickup_center(observe(), red, yaw, samples)
            elif reacquire:
                # A new discrepancy appeared after the first two views.
                # Start a fresh pair above the cube, never fit across a jump.
                if np.max(np.abs(approach.target[:5] - actual_q[:5])) > .18:
                    self.feedback_log.append(dict(status="recovery_limit"))
                    return
                yield Waypoint("visual_reacquire", approach.target, 18)
                first = sample(self, observe())
            # After recovery the jaws are already above the block; start at the
            # new high waypoint so the correction takes place in free space.
            # Reuse the already verified fixed-attitude lift path in reverse.
            for index, steps in enumerate((14, 8, 6, 10)):
                target = (lift[-1], lift[3], lift[1], descend)[index].target
                yield Waypoint("descend", np.r_[target[:5], .60], steps)
                if feedback and index == 0:
                    updated = yield from update_at_clearance(
                        self, observe, red, yaw, [first, sample(self, observe())], (pickup, lift))
                    if updated is None:
                        return
                    pickup, lift = updated
                    _, descend, close = pickup
                pair = samples if index == 0 else None
                seen = self._pickup_center(observe(), red, yaw, pair)
                if pair is not None and self._correct_front_center(red, pair):
                    # Use the existing open-jaw clearance and replan, preserving
                    # all descent checks and the two-attempt budget.
                    break
                if seen is None or np.linalg.norm(seen - red) > .0015:
                    break
            else:
                yield close
                return seen, lift
            # Leave the cube vertically with open jaws before lateral replanning.
            yield Waypoint("pickup_clear", np.r_[lift[-1].target[:5], .60], 18)
            if attempt == 0:
                reading = observe()
                actual_q = reading["state"]["right_arm"][:5]
                actual = self._tip_transform(actual_q)
                if actual[2, 3] < 2 * CUBE_HALF + .010:
                    return
                seen = self._pickup_center(reading, red, yaw)
                if seen is None and self.visual_feedback:
                    # A stationary front target plus conflicting wrist view
                    # permits one new calibration attempt within the old budget.
                    front = self.locator.tabletop_red_center(
                        reading["image"]["front"], self.locator.intrinsics,
                        self.locator.world_to_camera, red, yaw)
                    if front is None or np.linalg.norm(front - red) > .0015:
                        return
                    reacquire = True
                elif seen is None:
                    return
                else:
                    red = seen
        return

    cross_view_calibration = False

    def phases(self, observe):
        initial_locator = self.locator
        self.front_shift_px = np.zeros(2)
        self.feedback_log = []
        self.placement_log = []
        self._feedback_transform = None
        try:
            yield from self._stack_phases(observe)
        finally:
            self.locator = initial_locator
            self._feedback_transform = None

    def _stack_phases(self, observe):
        self.pickup_xy = self.goal_xy = self.inspection = None
        self.last_alignment = None
        image = observe()["image"]["front"]
        # A coarse red box is only a seed. Edge fitting and descent verification
        # below still have to accept it before the jaws can close.
        red = self.locator.locate(image, max_residual_px=10)
        green = self.locator.locate(image, "green", max_residual_px=10)
        if red is None:
            return
        view = (image, self.locator.intrinsics, self.locator.world_to_camera)
        fit = fit_observed_cube(self, [view], "red", red, tabletop=True)
        # Ignore sub-two-degree changes from pixel quantization.
        yaw = float(fit[2]) if fit is not None and abs(fit[2]) > .035 else 0.
        red = self.locator.tabletop_red_center(*view, red, yaw)
        if red is None and fit is not None:
            # Keep the robust pose seed through a partial occlusion. Recheck
            # the center from both cameras at each guarded descent step.
            red = fit[:2]
        if red is None:
            return
        self.pickup_xy = red.tolist()
        self.goal_xy = None if green is None else green.tolist()
        result = yield from self._guarded_pickup(observe, red, yaw)
        if np.any(self.front_shift_px):
            # Refresh the fallback as well: green can be hidden after lift.
            green = self.locator.locate(image, "green", max_residual_px=10)
        if result is None:
            return
        red, lift = result
        self.pickup_xy = red.tolist()
        origin = np.zeros(3)
        joints = observe()["state"]["right_arm"]
        if not self._has_grip(joints):
            return
        tip = self._tip(joints, origin)
        offset = self._grasp_offset(red, tip)
        offset[:3, :3] = offset[:3, :3] @ Rotation.from_euler("z", yaw).as_matrix()
        yield from lift
        reading = observe()
        joints = reading["state"]["right_arm"]
        if not self._has_grip(joints):
            return
        tip = self._tip(joints, origin)
        held = self._read_held(reading, tip, offset)
        offset = np.linalg.solve(tip, held)
        green_update = self.locator.locate(reading["image"]["front"], "green")
        if green_update is not None:
            green = green_update
        if green is None:
            return
        self.goal_xy = green.tolist()
        carry, error = self._solve_held_position(tip, held, [*green, 0.115], joints[:5])
        if error > 0.025:
            return
        yield Waypoint("carry", np.r_[carry, 0.0], 55)
        reading = observe()
        joints = reading["state"]["right_arm"]
        if not self._has_grip(joints):
            return
        tip = self._tip(joints, origin)
        prior = tip @ offset
        held = self._read_held(reading, tip, offset)
        release_xy = green + self.placement_bias_m * green / np.linalg.norm(green)
        release_position = [*release_xy, 3 * CUBE_HALF + 0.003]
        placement_upper = self.upper.copy()
        # Leave enough flexion to withdraw without excluding near-base stacks.
        placement_upper[3] -= self.wrist_reserve_rad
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
        if self.placement_feedback:
            from track1.stack_place import place
            angles = yield from place(self, observe, alignment, green)
            if angles is None:
                return
        else:
            seat = yield from self._seat(observe, reference, angles, actual)
            if seat is None:
                return
            angles, _, _ = seat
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
        self.inspection = verdict
        if verdict["label"] == "offset":
            yield from self._reseat(observe, np.array(verdict["red_xy"]),
                                    np.array(verdict["green_xy"]), retreat_target, yaw)

    def _seat(self, observe, reference, angles, actual, monitor=None):
        origin = np.zeros(3)
        # Compare vertical joint tracking against the free-space baseline. A supported
        # cube resists further descent; keep the jaws closed if this signal is absent.
        free_lag = actual[2, 3] - self._tip_transform(angles)[2, 3]
        for millimetres in range(7, -11, -1):
            angles, residual = self._vertical_target(reference, millimetres / 1000, angles)
            if residual > 0.001:
                return
            yield Waypoint("seat", np.r_[angles, 0.0], 4)
            reading = observe()
            joints = reading["state"]["right_arm"]
            if not self._has_grip(joints):
                return
            actual = self._tip(joints, origin)
            lag = actual[2, 3] - self._tip_transform(angles)[2, 3] - free_lag
            if millimetres <= 4 and lag > 0.0007:
                break
            if monitor is not None and millimetres in (6, 3, 0) and monitor(reading, millimetres):
                return angles, millimetres / 1000, False
        else:
            return
        if self.settle_steps:
            yield Waypoint("settle", np.r_[angles, 0.0], self.settle_steps)
        if not self._has_grip(observe()["state"]["right_arm"]):
            return
        return angles, millimetres / 1000, True

    def _align_for_seat(self, observe, reference, angles, offset, green, use_tracking):
        origin = np.zeros(3)
        reading = observe()
        actual = self._tip(reading["state"]["right_arm"], origin)
        if not self._has_grip(reading["state"]["right_arm"]):
            return
        aligned = self._read_held(reading, actual, offset)
        if use_tracking:
            aligned = self._tracked_pose(actual @ offset, aligned)
        correction = green - aligned[:2, 3]
        # Record the pre-compensation visual estimate for offline calibration.
        self.last_alignment = dict(
            applied=bool(0.0015 < np.linalg.norm(correction) <= 0.012),
            goal=green.tolist(), offset=(correction * 1000).tolist(),
            rot=aligned[:3, :3].tolist(), aperture=float(reading["state"]["right_arm"][5]),
        )
        if self.last_alignment["applied"]:
            radius = np.linalg.norm(green)
            intercept, slope, transverse = self.release_drift
            radial = np.clip(intercept + slope * (radius - .23), 0., .002)
            tangent = np.array([-green[1], green[0]])
            correction -= (radial * green + transverse * tangent) / radius
            reference[:2, 3] += correction
            angles, residual = self._vertical_target(reference, 0.008, angles)
            if residual > 0.001:
                return
            yield Waypoint("align_above", np.r_[angles, 0.0], 16)
            actual = self._tip(observe()["state"]["right_arm"], origin)
        return reference, angles, actual

    def _reseat(self, observe, red, green, retreat, yaw=0.):
        """One local pick-and-place of a stable red cube atop the green cube."""
        axis = np.zeros(3)
        major = np.argmax(abs(red))
        axis[major] = np.sign(red[major])
        axis = Rotation.from_euler("z", yaw).apply(axis)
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
        if not self._has_grip(observe()["state"]["right_arm"]):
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
    def __init__(self, urdf, low, high, intrinsics, extrinsics, origins, centers, *, kinematics=None):
        super().__init__(urdf, low, high, intrinsics, extrinsics, kinematics=kinematics)
        self.origins = origins
        self.centers = centers
        self.slices = {"left": slice(0, 6), "right": slice(6, 12)}

    def _phases(self, observe, color, side, xy, *, yaw=0., height=.024, tilt_deg=None):
        origin = self.origins[side]
        arm_slice = self.slices[side]
        from track1.scripted_sort import plan_sort_pickup
        pickup = plan_sort_pickup(self, xy - origin[:2], yaw=yaw, height=height, tilt_deg=tilt_deg)
        if not pickup:
            return
        yield from pickup
        joints = observe()["state"]["arm"][arm_slice]
        if joints[5] < 0.05:
            return
        tip = self._tip(joints, origin)
        offset = self._grasp_offset(xy, tip)
        if yaw:
            offset[:3, :3] = offset[:3, :3] @ Rotation.from_euler("z", yaw).as_matrix()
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
