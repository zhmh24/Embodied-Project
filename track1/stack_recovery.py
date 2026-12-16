"""Bounded recovery for the Stack V2 geometry controller."""
from collections import deque
from itertools import combinations

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from track1.scripted_lift import Waypoint
from track1.stack_inspection import _edges
from track1.stack_v2 import ConsoleStack
from track1.stack_tracking import reproject_center, retry_wrist, wrist_center


def nearby_center(locator, image, intrinsics, extrinsics, prior, yaw):
    """A small depth discrepancy changes edge scale. Fit it as a nuisance,
    and require two constrained image directions before returning any XY.
    The vertical fit is never used to lower the gripper.
    """
    edges = _edges(locator, image, "red")
    if edges is None or len(edges) < 80 or min(np.ptp(edges, axis=0)) < 55:
        return None
    cube = locator.corners - [0, 0, .015]
    def errors(x):
        rot = Rotation.from_euler("xyz", [x[3], x[4], yaw+x[5]])
        xy = np.r_[prior, .015] + x[:3]*.001
        uv = locator._project(rot.apply(cube)+xy, intrinsics, extrinsics)
        planes = ConvexHull(uv).equations
        return (edges @ planes[:, :2].T + planes[:, 2]).max(axis=1) + .45
    def residual(x):
        return np.r_[errors(x), x[:3] * .8, x[3:] * 40]
    limit = np.array([8., 8., 5., .06, .06, .08])
    fit = least_squares(residual, np.zeros(6), loss="soft_l1", bounds=(-limit, limit),
                        x_scale="jac", max_nfev=32)
    if (not fit.success or np.any(abs(fit.x) >= .98*limit)
            or np.percentile(abs(errors(fit.x)), 80) > 2.0):
        return None
    # Unregularized image derivatives must also constrain the center.
    singular = np.linalg.svd(fit.jac[:-6, :3], compute_uv=False)
    if singular[-1] < 1.5 or singular[0] > 50*singular[-1]:
        return None
    return prior + fit.x[:2]*.001


class RecoveryStack(ConsoleStack):
    def __init__(self, urdf, calibration, scale, limits):
        super().__init__(urdf, calibration, scale, limits)
        opts = calibration["geometry_recovery"]
        allowed = {"active_view", "grip_evidence", "seat_confirmation"}
        if (not isinstance(opts, dict) or set(opts) - allowed
                or any(type(value) is not bool for value in opts.values())):
            raise ValueError("Expected boolean geometry recovery settings")
        if not (self.cross_view_calibration and self.rigid_tracking and self.encoder_contact):
            raise ValueError("Recovery requires cross-view geometry and encoder contact")
        self.active_view = opts.get("active_view", False)
        self.grip_evidence = opts.get("grip_evidence", False)
        self.seat_confirmation = opts.get("seat_confirmation", False)
        self.recovery_log = []
        self.base_z = 0.
        self.auto_height = calibration.get("auto_base_height", False)
        if type(self.auto_height) is not bool:
            raise ValueError("auto_base_height must be boolean")
        self.samples = deque(maxlen=300)
        self.phase = "ready"
        self.clock = 0
        self.reading = None
        self.width_anchor = None
        self.grip_offset = None
        self.pickup_yaw = 0.

    def align_front(self, cfg, rgb, task):
        try:
            return super().align_front(cfg, rgb, task)
        except ValueError:
            if (task != "stack" or not self.active_view or cfg.get("recorded_view") not in (None, "stack")
                    or not cfg.get("auto_table") or np.any(cfg.get("correction_mm", [0, 0]))):
                raise
            return self._refit_front(rgb, task)

    def _refit_front(self, rgb, task):
        from track1.real_front import _match
        from track1.table_alignment import align_table
        if self.recorded_stack:
            name, delta = _match(rgb, task)
            if name != "stack" or delta > 29:
                raise ValueError("Unexpected Stack view during wide alignment")
        loc, report = align_table(self.locator, self.rectify["front"](rgb), wide=True)
        if not report["applied"]:
            raise ValueError("Wide Stack alignment did not confirm an update")
        self.locator = loc
        self._log("wide_table", **report)
        return report

    def _log(self, kind, **fields):
        self.recovery_log.append(dict(kind=kind, phase=self.phase, step=self.clock-1, **fields))

    def record_state(self, q, phase):
        self.phase = phase
        self.clock += 1
        self.samples.append((phase, q.copy(), self._sent_arm_rad))

    def phases(self, observe):
        def current():
            self.reading = observe()
            return self.reading
        yield from super().phases(current)

    def _wrist_xy(self, reading, prior, yaw):
        tip = self._tip_transform(reading["state"]["right_arm"][:5])
        args = (reading["image"]["wrist"], self.wrist_intrinsics,
                self.wrist_from_tip @ np.linalg.inv(tip), prior, yaw)
        center = self.locator.tabletop_red_center(*args)
        if center is None:
            center = retry_wrist(self.locator, *args)
        if center is None:
            center = nearby_center(self.locator, *args)
        return center

    def _tip_transform(self, angles):
        tip = super()._tip_transform(angles)
        tip[2, 3] += self.base_z
        return tip

    def _height_sample(self, reading, red, yaw):
        """Estimate apparent table height from the known 30 mm cube silhouette."""
        q = reading["state"]["right_arm"]
        tip = self._tip_transform(q[:5])
        if q[5] < self.release_minimum or tip[2, 3] < .055:
            return None
        edges = _edges(self.locator, reading["image"]["wrist"], "red")
        if edges is None or len(edges) < 80 or min(np.ptp(edges, axis=0)) < 55:
            return None
        ex = self.wrist_from_tip @ np.linalg.inv(tip)
        corners = Rotation.from_euler("z", yaw).apply(self.locator.corners) + [*red, 0.]

        def error(delta):
            points = corners
            if len(delta) == 4:
                points = Rotation.from_euler("z", yaw+delta[3]).apply(self.locator.corners) + [*red, 0.]
            uv = self.locator._project(points + .001*delta[:3], self.wrist_intrinsics, ex)
            planes = ConvexHull(uv).equations
            return (edges @ planes[:, :2].T + planes[:, 2]).max(axis=1) + .45

        fit = least_squares(error, np.zeros(3), bounds=(-8., 8.), loss="soft_l1", max_nfev=24)
        # A small front yaw error can dominate the high-resolution wrist outline.
        if np.percentile(abs(fit.fun), 80) > 1.:
            bounds = np.array([8., 8., 8., .07])
            fit = least_squares(error, np.r_[fit.x, 0.], bounds=(-bounds, bounds),
                                loss="soft_l1", x_scale="jac", max_nfev=24)
            if abs(fit.x[3]) >= .069:
                return None
        if (not fit.success or np.linalg.norm(fit.x[:2]) > 3
                or np.percentile(abs(fit.fun), 80) > 1.
                or np.linalg.svd(fit.jac, compute_uv=False)[-1] < 4):
            return None
        return fit.x[:3], tip[2, 3]

    def _height_pickup(self, observe, red, yaw):
        path = super()._guarded_pickup(observe, red, yaw)
        if not self.active_view or not self.auto_height:
            return (yield from path)
        samples = []
        for phase in ("approach", "descend"):
            waypoint = next(path, None)
            if waypoint is None:
                return
            yield waypoint
            if waypoint.phase != phase:
                return
            samples.append(self._height_sample(observe(), red, yaw))
        if all(s is not None for s in samples):
            (a, z1), (b, z2) = samples
            height = -(a[2]+b[2])/2
            if abs(height) > 6:
                self._log("height_reject", mm=height)
                return
            if z1-z2 > .006 and np.linalg.norm(a-b) < .65 and 1.5 <= abs(height) <= 5.6:
                # Replan from open clearance, never add a downward step to a live path.
                path.close()
                self.base_z = float(height)*.001
                self._log("height_refit", mm=height)
                return (yield from super()._guarded_pickup(observe, red, yaw))
        return (yield from path)

    def _guarded_pickup(self, observe, red, yaw=0.):
        self.pickup_yaw = yaw
        original = self.locator
        result = yield from self._height_pickup(observe, red, yaw)
        if result is not None or not self.active_view or self.phase != "pickup_clear":
            return result
        reading = observe()
        q = reading["state"]["right_arm"]
        pose = self._tip_transform(q[:5])
        if pose[2, 3] < .060 or q[5] < self.release_minimum:
            return
        if self.locator is not original:
            red = reproject_center(original, self.locator, red)
            if red is None:
                return
        elif self.local_shift_mm is not None:
            red = red + np.array(self.local_shift_mm) / 1000
        self._log("rescan")
        # Two elevated, laterally separated views, with the jaws still open.
        # Neither a missing measurement nor a single plausible fit permits closure.
        initial = self._wrist_xy(reading, red, yaw)
        points = [] if initial is None or np.linalg.norm(initial-red) > .007 else [initial]
        pair = None
        angles = q[:5]
        for dx, dz in ((-.005, .005), (.005, .010), (0., -.006)):
            ref = pose.copy()
            ref[:2, 3] += dx * pose[:2, 0]
            candidate, error = self._vertical_target(ref, dz, angles)
            if error > .001 or np.max(abs(candidate - angles)) > .30:
                continue
            angles = candidate
            yield Waypoint("rescan", np.r_[angles, .60], 13)
            reading = observe()
            state = reading["state"]["right_arm"]
            if state[5] < self.release_minimum or self._tip_transform(state[:5])[2, 3] < .050:
                return
            xy = self._wrist_xy(reading, red, yaw)
            if xy is not None and np.linalg.norm(xy-red) <= .007:
                points.append(xy)
            pair = next((p for p in combinations(points, 2)
                         if np.linalg.norm(p[0]-p[1]) < .0005), None)
            if pair:
                break
        if pair is None:
            self._log("rescan_uncertain", count=len(points), offsets=[1000*(p-red) for p in points])
            return
        center = np.mean(pair, axis=0)
        delta = np.linalg.norm(center-red)
        if delta > .0015:
            # No accumulating camera shifts across retries.
            if self.locator is not original or not self._correct_front_center(
                    red, pair, reading["image"]["front"], yaw):
                self._log("rescan_conflict", shift_mm=delta*1000)
                return
        if not .15 <= center[0] <= .314 or abs(center[1]) > .083:
            return
        target = center if delta > .0015 else red
        if .001 < delta <= .0015:
            target = (center + red) / 2
        pickup, lift = self._plan_pickup(target, yaw)
        if not pickup or np.max(abs(lift[-1].target[:5]-angles)) > .4:
            return
        self._log("rescan_pair", shift_mm=1000*delta)
        # Stagger the intermediate observation heights by 5 mm relative
        # to the original descent. Keep the original final verification.
        for index, (wp, steps) in enumerate(((lift[-1], 18), (lift[4], 9),
                                             (lift[2], 8), (lift[0], 7), (pickup[1], 7))):
            yield Waypoint("rescan_descend", np.r_[wp.target[:5], .60], steps)
            reading = observe()
            seen = self._pickup_center(reading, target, yaw)
            if seen is None:
                front = self.locator.tabletop_red_center(
                    reading["image"]["front"], self.locator.intrinsics,
                    self.locator.world_to_camera, target, yaw)
                # Only recover a missing view. Conflicting observations
                # still stop the descent, even after the extra measurement.
                if front is None:
                    seen = self._wrist_xy(reading, target, yaw)
            if (seen is None or np.linalg.norm(seen-target) > .0015 or
                    reading["state"]["right_arm"][5] < self.release_minimum):
                self._log("rescan_reject", level=index, missing=seen is None)
                yield Waypoint("pickup_clear", np.r_[lift[-1].target[:5], .60], 18)
                return
        yield pickup[2]
        self._log("rescan_close")
        return seen, lift

    def _width_stable(self, center, radius):
        w = np.array([q[5] for _, q, _ in list(self.samples)[-6:]])
        return (len(w) == 6 and np.ptp(w) <= .5 and np.max(abs(w-center)) <= radius
                and w.min() > self.profile["close"] + 5)

    def _held_evidence(self, offset, *, robust_retry=False):
        if self.reading is None:
            return None
        return wrist_center(self.locator, self.reading["image"]["wrist"],
                            self.wrist_intrinsics, self.wrist_from_tip, offset, fine=True,
                            robust_retry=robust_retry)

    def _has_grip(self, joints):
        normal = super()._has_grip(joints)
        if normal or not self.grip_evidence:
            return normal
        if self.width_anchor is not None:
            if not self._width_stable(self.width_anchor, .85):
                return False
            if self.phase in ("lift", "carry", "align_above"):
                held = self._held_evidence(self.grip_offset)
                if held is None:
                    return False
                self.grip_offset = held
            return self.phase in ("lift", "carry", "align_above", "seat", "settle")
        if self.phase not in ("close", "lift", "carry") or self.reading is None:
            return False
        if not self._width_stable(self.profile["width"], 2.45):
            self._log("grip_unstable", width=float(joints[5]))
            return False
        if self.phase == "close":
            pose = self._tip_transform(joints[:5])
            offset = self._grasp_offset(np.asarray(self.pickup_xy), pose)
            offset[:3, :3] = offset[:3, :3] @ Rotation.from_euler("z", self.pickup_yaw).as_matrix()
        else:
            offset = self.grip_offset
        if offset is None:
            return False
        observed = self._held_evidence(offset)
        if observed is None:
            self._log("grip_unseen")
            return False
        self.grip_offset = observed
        self.width_anchor = float(np.median([q[5] for _, q, _ in list(self.samples)[-6:]]))
        self._log("grip_candidate", width=self.width_anchor)
        return True

    def _checked_lift(self, observe, lift, offset):
        if self.width_anchor is None:
            self.grip_offset = offset
            return (yield from super()._checked_lift(observe, lift, offset))
        # A stable borderline aperture plus a consistent wrist silhouette
        # permits a 10 mm trial lift only. Recheck before the full transfer.
        yield from lift[:2]
        reading = observe()
        held = self._held_evidence(self.grip_offset)
        if (held is None or not self._width_stable(self.width_anchor, .85)
                or np.linalg.norm(held[:3, 3]-self.grip_offset[:3, 3]) > .003):
            self._log("probe_reject")
            return False
        self.grip_offset = held
        self._log("probe_ok")
        yield from lift[2:]
        return True

    def _confirm_support(self, angles, millimetres, free_lag, lag):
        if not self.seat_confirmation:
            return True
        # Compare like with like: stationary samples after the same encoder
        # target, never a moving measurement against a newer target. Discard
        # the initial part of each hold to absorb action/measurement delay.
        def stationary(phase):
            values = [(q, sent) for ph, q, sent in self.samples if ph == phase and sent is not None]
            if not values:
                return []
            target = values[-1][1]
            return [float(self._tip_transform(q[:5])[2, 3]-self._tip_transform(sent)[2, 3])
                    for q, sent in values[-6:] if np.array_equal(sent, target)]
        free, held = stationary("align_above"), stationary("settle")
        if len(held) < 4:
            self._log("short_hold", count=len(held))
            return False
        ref = float(np.median(free)) if len(free) >= 4 else free_lag
        residual = np.asarray(held)-ref
        steady = float(np.median(residual))
        # The existing 0.7 mm trigger and its free-space checks still apply.
        # Require sustained evidence after the hold, then continue only
        # within the original 1 mm descent increments and maximum depth.
        confirmed = steady >= .0005 and np.count_nonzero(residual > .0002) >= 4
        self._log("support_ok" if confirmed else "support_retry",
                  command=millimetres, trigger=1000*lag, steady_mm=1000*steady)
        return confirmed
