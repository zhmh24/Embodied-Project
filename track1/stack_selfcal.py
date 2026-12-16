"""Episode-local Stack calibration from table lines and wrist silhouettes."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from track1.stack_recovery import RecoveryStack
from track1.stack_inspection import _edges
from track1.scripted_lift import Waypoint
from track1.table_alignment import LINES, _project_lines


def tape_points(rgb, k, pose):
    """Find paired tape edges in the rectified frame. Exclude intersections."""
    gray = rgb.max(axis=2)
    dark = gray < np.clip(.61*np.percentile(gray[::8, ::8], 90), 65., 155.)
    h = k @ pose[:, [0, 1, 3]]
    hits = []
    for i, (a, b, c) in enumerate(LINES):
        run = np.arange(-.063, .425, .005) if a else np.arange(.170, .297, .003)
        for j, x in enumerate(run):
            if a and min(abs(x-.092), abs(x-.266)) < .032:
                continue
            ray = h @ ([-c, x, 1.] if a else [x, -c, 1.])
            u, v = ray[:2]/ray[2]
            cross, along, view = (u, v, dark) if b else (v, u, dark.T)
            column = int(along)
            if not 0 <= column < len(view):
                continue
            scan = view[column]
            runs = np.flatnonzero(np.diff(np.r_[False, scan, False].astype(int))).reshape(-1, 2)
            candidates = [(abs((l+r)/2-cross), (l+r)/2) for l, r in runs
                          if l > 0 and r < len(scan) and 9 <= r-l <= 22]
            if candidates and min(candidates)[0] <= 33:
                mid = min(candidates)[1]
                px = (mid, column+.5) if b else (column+.5, mid)
                hits.append((i, j//4 % 3 == 1, *px, 1.))
    return np.asarray(hits, float).reshape(-1, 5)


def fit_front(locator, image):
    """Conservative fallback after normal preflight fails. Fit only visible lines."""
    k, t = locator.intrinsics, locator.world_to_camera
    pts = tape_points(image, k, t)
    line = pts[:, 0].astype(int)
    valid = pts[:, 1].astype(bool)
    counts = np.bincount(line, minlength=4)
    if (np.any(counts < [35, 35, 18, 18])
            or np.any(np.bincount(line[valid], minlength=4) < 5)
            or np.any(np.bincount(line[~valid], minlength=4) < 12)):
        raise ValueError("Incomplete front tape in extended check")

    def camera(x):
        pose = Rotation.from_rotvec(np.deg2rad(x[3:6])).as_matrix() @ t
        pose[:, 3] -= pose[:, :3] @ (x[:3] * .001)
        lens = k.copy()
        lens[:2, :2] *= 1 + x[6]*.01
        return lens, pose

    def errors(x):
        coeff = _project_lines(*camera(x))[line]
        return (coeff*pts[:, 2:]).sum(axis=1)

    zero = np.zeros(7)
    before = np.median(abs(errors(zero)[valid]))
    bounds = np.array([18.,18.,18.,3.,3.,3.,7.])
    solutions = []
    for model, indices in (("focal", [6]), ("rotation", [3,4,5]), ("translation", [0,1,2]),
                           ("combined", list(range(7)))):
        def unpack(delta):
            x = zero.copy()
            x[indices] = delta
            return x

        def train(delta):
            x = unpack(delta)
            return np.r_[errors(x)[~valid], 2*x/bounds]

        lim = bounds[indices]
        fit = least_squares(train, zero[indices], bounds=(-lim,lim), loss="soft_l1",
                            f_scale=.5, x_scale="jac", max_nfev=35)
        x = unpack(fit.x)
        if (not fit.success or np.any(abs(x) > .97*bounds) or np.linalg.norm(x[:3]) > 17.5
                or np.linalg.norm(x[3:6]) > 2.9):
            continue
        # Select with training points. Reserve whole scan strips for verification.
        score = np.mean(np.minimum(abs(errors(x)[~valid]), 2.)**2) + .009*len(indices)
        solutions.append((score,model,x))
    if not solutions:
        raise ValueError("No bounded front update")
    _, model, x = min(solutions, key=lambda item:item[0])
    residual = abs(errors(x))
    after,p90 = np.percentile(residual[valid], [50,90])
    if (not np.isfinite(residual).all() or after > .6 or p90 > 1.35 or before-after < .55
            or any(np.percentile(residual[valid & (line==i)], 80) > 1.1 for i in range(4))):
        raise ValueError("Front update failed held-out line validation")
    updated = type(locator)(*camera(x))
    return updated, dict(applied=True, method=model, count=counts.tolist(), before_px=before,
                         after_px=after, p90_px=p90, delta_mm_deg_pct=x.tolist())


@dataclass
class View:
    joints: np.ndarray
    edges: np.ndarray

    @classmethod
    def observe(cls, policy, reading):
        edges = _edges(policy.locator, reading["image"]["wrist"], "red")
        if edges is None or len(edges)<80 or min(np.ptp(edges, axis=0))<60:
            return None
        return cls(reading["state"]["right_arm"][:5].copy(), edges)


def projected_error(corners, edges, k, ex):
    xyz = corners @ ex[:, :3].T + ex[:, 3]
    if np.min(xyz[:, 2]) < .012:
        raise ValueError("Camera depth outside observable volume")
    p = xyz @ k.T
    planes = ConvexHull(p[:, :2]/p[:, 2:]).equations
    return (edges @ planes[:, :2].T + planes[:, 2]).max(axis=1) + .45


def box_points(policy, red, yaw):
    return Rotation.from_euler("z", yaw).apply(policy.locator.corners) + [*red, 0.]


def measure(policy, view, red, yaw):
    """Infer apparent displacement of a known-size block in the nominal base."""
    tip = policy._tip_transform(view.joints)
    ex = policy.wrist_from_tip @ np.linalg.inv(tip)
    box = box_points(policy, red, yaw)
    k = policy.wrist_intrinsics
    def errors(delta):
        return projected_error(box+delta*.001, view.edges, k, ex)

    fit = least_squares(errors, np.zeros(3), loss="soft_l1", f_scale=2., max_nfev=18,
                        bounds=(-24.,24.), x_scale="jac")
    singular = np.linalg.svd(fit.jac, compute_uv=False)
    if not fit.success or singular[-1] < 2. or singular[0] > 40*singular[-1]:
        return None
    return fit.x, float(np.percentile(abs(fit.fun), 75))


# Degrees for joint and camera rotations, mm for base height and offsets.
# The 3 nuisance coordinates are a correction to front XY (mm) and yaw (deg).
_LIMIT = np.array([4.]*5 + [7.] + [7.]*3 + [4.]*3 + [13., 1.5, 1.5, 3.])
_SCALE = np.array([1.6]*5 + [3.] + [3.]*3 + [1.5]*3 + [5., .21, .21, .45])


def wrist_model(policy, x):
    wrist = Rotation.from_rotvec(np.deg2rad(x[9:12])).as_matrix() @ policy.wrist_from_tip
    wrist[:, 3] += x[6:9]*.001
    k = policy.wrist_intrinsics.copy()
    k[:2, :2] *= 1+x[12]*.01
    return wrist, k


def bundle(policy, views, red, yaw, multi=True, height=True):
    """Fit on separated arm poses, validate on a new pose before applying an update.

    Fit a small set of nested, regularized models. Single-cube views do not
    in general identify every joint bias, camera transform and table height.
    Keep the least complex explanation consistent with a withheld view.
    """
    if len(views) < 3:
        return None
    models = []
    if height:
        models.append(("height", [5]))
    if multi:
        models += [("lens", [12]), ("mount_xyz", [6,7,8]), ("mount_angle", [9,10,11]),
                   ("joints", [0,1,2,3,4])]
    if not models:
        return None
    nominal = [policy._tip_transform(v.joints) for v in views]
    def errors(x, count):
        wrist, k = wrist_model(policy, x)
        world = box_points(policy, red+x[13:15]*.001, yaw+np.deg2rad(x[15]))
        world[:, 2] -= x[5]*.001
        residuals = []
        for i in range(count):
            v = views[i]
            pose = (policy._tip_transform(v.joints+np.deg2rad(x[:5]))
                    if x[:5].any() else nominal[i])
            residuals.append(projected_error(world, v.edges, k, wrist @ np.linalg.inv(pose)))
        return residuals

    zero = np.zeros(16)
    initial = errors(zero, len(views))
    def quality(res):
        return np.array([np.percentile(abs(r), 75) for r in res])

    raw = quality(initial)
    if np.median(raw) < 2.6:
        return None
    choices = []
    def optimize(name, active, train, init):
        indices = active + [13,14,15]
        def pack(delta):
            full = np.zeros(16)
            full[indices] = delta
            return full

        def objective(delta):
            x = pack(delta)
            return np.concatenate(errors(x, train) + [np.tile(delta/_SCALE[indices], 3)])

        limits = _LIMIT[indices]
        fit = least_squares(objective, init[indices], bounds=(-limits,limits),
                            loss="soft_l1", f_scale=1.3, x_scale="jac", max_nfev=25,
                            ftol=1e-5, xtol=1e-5)
        if not fit.success or np.any(abs(fit.x) >= .985*limits):
            return None
        x = pack(fit.x)
        e = quality(errors(x, len(views)))
        if not np.isfinite(e).all():
            return None
        penalty = .045*len(active) + .018*np.linalg.norm(x/_SCALE)
        score = np.mean(e[:-1]) + .6*e[-1] + penalty
        return score, name, active, x, e

    for name, active in models:
        result = optimize(name, active, len(views)-1, zero)
        if result is not None:
            choices.append(result)
    if not choices:
        return None
    best = min(choices, key=lambda item:item[0])
    # Mixed hypotheses require four distinct observations. Regularization
    # avoids large compensating changes to the encoder and camera frames.
    if multi and len(views) >= 4 and np.max(best[4]) > 1.15:
        active = list(range(5)) + ([5] if height else []) + list(range(6,12))
        mixed = optimize("joint_mount", active, len(views)-1, best[3])
        if mixed is not None and mixed[0] < best[0]*.80:
            best = mixed
    _, name, active, x, err = best
    if (err[-1] > 1.55 or max(err) > 2.0 or np.median(err) > 1.0
            or np.median(err) > np.median(raw)*.40):
        return None
    complete = optimize(name, active, len(views), x)
    if complete is None or max(complete[4]) > 1.8:
        return None
    fit = complete[3]
    if (np.linalg.norm(fit[6:9]) > 6.5 or np.linalg.norm(fit[9:12]) > 3.75
            or np.max(abs(fit[:5])) > 3.6 or abs(fit[5]) > 6.1
            or np.linalg.norm(fit[13:15]) > .95):
        return None
    return dict(model=name, estimate=fit.tolist(), before_px=raw.tolist(),
                heldout_px=float(err[-1]), after_px=complete[4].tolist())


class SelfCalStack(RecoveryStack):
    """Use calibration only for this episode. Geometry recovery stays available."""

    def __init__(self, urdf, calibration, scale, limits):
        super().__init__(urdf, calibration, scale, limits)
        flags = calibration["geometry_calibration"]
        if (not isinstance(flags, dict) or set(flags)-{"front", "multi_view", "table_height"}
                or any(type(x) is not bool for x in flags.values())):
            raise ValueError("Expected boolean geometry calibration options")
        self.front_fit = flags.get("front", False)
        self.multi_view = flags.get("multi_view", False)
        self.table_height = flags.get("table_height", False)
        if self.auto_height:
            raise ValueError("Choose either geometry_calibration or auto_base_height")
        if not self.active_view:
            raise ValueError("Self-calibration requires active_view")
        if self.front_fit and not calibration.get("auto_table"):
            raise ValueError("Front fit requires auto_table")
        self._bias = None
        self.lift_offset = None

    def _read_held(self, reading, tip, offset):
        held = super()._read_held(reading, tip, offset)
        if self.phase == "lift" and self._held_visible:
            self.lift_offset = np.linalg.solve(tip, held)
        return held

    def _held_evidence(self, offset):
        observed = super()._held_evidence(offset, robust_retry=self.phase == "carry")
        if observed is not None or self.phase != "carry" or self.lift_offset is None:
            return observed
        # A verified lift pose is only a second initialization. Require a fit
        # in the current frame and bound total motion since the original grasp.
        observed = super()._held_evidence(self.lift_offset, robust_retry=True)
        if observed is None:
            return None
        delta = Rotation.from_matrix(observed[:3, :3] @ offset[:3, :3].T).as_rotvec()
        if (np.linalg.norm(observed[:3, 3]-offset[:3, 3]) > .00475
                or abs(delta[1]) >= .30 or np.max(abs(delta[[0, 2]])) > .03):
            return None
        self._log("lift_prior")
        return observed

    def _refit_front(self, rgb, task):
        # The standard narrow alignment has already rejected this frame.
        # Use exactly one fallback, with the same guards on measured profiles.
        if not self.front_fit:
            return super()._refit_front(rgb, task)
        self.locator, report = fit_front(self.locator, self.rectify["front"](rgb))
        self._log("front_fit", **report)
        return report

    def _tip_transform(self, angles):
        if self._bias is not None:
            angles = np.asarray(angles)+self._bias
        return super()._tip_transform(angles)

    def _suspect(self, views, red, yaw):
        if len(views) != 2 or not all(views):
            return False
        box = box_points(self, red, yaw)
        # Compensate for foreshortening. A mean residual across both high
        # views can justify checking a consistent depth error. A single bad
        # frame must never count as evidence of a problem.
        transforms = [self.wrist_from_tip @ np.linalg.inv(self._tip_transform(v.joints))
                      for v in views]

        def mismatch(i, points):
            errors = projected_error(points, views[i].edges, self.wrist_intrinsics, transforms[i])
            return np.percentile(abs(errors), 75)

        errors = [mismatch(i, box) for i in range(len(views))]
        if min(errors) < 1.5 or np.mean(errors) < 2.6:
            return False
        estimates = [measure(self, v, red, yaw) for v in views]
        if any(item is None for item in estimates):
            # A translation-only solver can fail at large projection errors.
            # Test a successful estimate against the *other* image before
            # requesting extra poses. The normal multi-view fit is mandatory.
            if not self.multi_view or min(errors) < 2 * 2.6:
                return False
            for i, item in enumerate(estimates):
                if item is not None and np.linalg.norm(item[0]) > 2.1:
                    other = 1 - i
                    predicted = mismatch(other, box + .001*item[0])
                    return predicted < .6*errors[other]
            return False
        delta = np.array([e[0] for e in estimates])
        shift = np.mean(delta, axis=0)
        if np.linalg.norm(delta[0]-delta[1]) > 3.8:
            return False
        z = abs(shift[2])
        xy = np.linalg.norm(shift[:2])
        # A coherent apparent height shift can also be caused by a
        # wrist or shoulder error. Require the full survey to resolve it.
        if (self.table_height and self.multi_view and 1.5 <= z <= 5.6
                and np.linalg.norm(delta[0]-delta[1]) < .65 and max(e[1] for e in estimates) < 1.):
            return True
        if min(errors) < 2.6:
            return False
        return ((self.table_height and z > 1.85 and xy < .9)
                or (self.multi_view and (xy > 2.1 or z > 2.15 or min(e[1] for e in estimates) > 1.5)))

    def _probes(self, base, current):
        # Move only with fully open jaws, in the high part of the original
        # approach. Excite pitch and roll independently, not just camera Z.
        poses = []
        for pitch, roll in ((-.13,-.22),(-.04,.27)):
            q = base.copy()
            q[3] += pitch
            q[4] += roll
            if np.any(q < self.lower+.002) or np.any(q > self.upper-.002):
                return []
            if np.max(abs(q-current)) > .56:
                return []
            for f in np.linspace(0.,1.,8):
                p = self._tip_transform(f*q+(1-f)*current)[:3, 3]
                if p[2] < .058 or not .09 < p[0] < .35 or abs(p[1]) > .15:
                    return []
            poses.append(q)
            current = q
        return poses

    def _apply_fit(self, report, position):
        x = np.asarray(report["estimate"])
        if not np.isfinite(x).all():
            return False
        bias = np.deg2rad(x[:5])
        before = self._tip_transform(position)
        revised = self._tip_transform(position+bias)
        revised[2, 3] += x[5]*.001
        if revised[2, 3] < .05 or np.linalg.norm(revised[:3, 3]-before[:3, 3]) > .028:
            return False
        self._bias, self.base_z = bias, x[5]*.001
        self.wrist_from_tip, self.wrist_intrinsics = wrist_model(self, x)
        self.lower = np.maximum(self.lower, self.lower-bias)
        self.upper = np.minimum(self.upper, self.upper-bias)
        self._log("bundle", **report)
        return True

    def _guarded_pickup(self, observe, red, yaw=0.):
        original = super()._guarded_pickup(observe, red, yaw)
        if not (self.multi_view or self.table_height):
            return (yield from original)
        views = []
        for name in ("approach","descend"):
            try:
                wp = next(original)
            except StopIteration as stop:
                return stop.value
            yield wp
            if wp.phase != name:
                return (yield from original)
            reading = observe()
            state = reading["state"]["right_arm"]
            if state[5] < self.release_minimum or self._tip_transform(state[:5])[2,3] < .055:
                return (yield from original)
            views.append(View.observe(self, reading))
            if name == "approach":
                base = wp.target[:5]
        try:
            suspect = self._suspect(views, red, yaw)
        except (ValueError, QhullError, np.linalg.LinAlgError):
            suspect = False
        if not suspect:
            return (yield from original)
        probes = self._probes(base, state[:5])
        if not probes:
            return (yield from original)
        self._log("survey")
        for q in probes:
            yield Waypoint("calibrate", np.r_[q, .60], 20)
            reading = observe()
            current = reading["state"]["right_arm"]
            if current[5] < self.release_minimum or self._tip_transform(current[:5])[2,3] < .05:
                return
            view = View.observe(self, reading)
            if view is not None:
                views.append(view)
        try:
            report = bundle(self, views, red, yaw, self.multi_view, self.table_height)
        except (ValueError, QhullError, np.linalg.LinAlgError):
            report = None
        if report and self._apply_fit(report, current[:5]):
            original.close()
            return (yield from super()._guarded_pickup(observe, red, yaw))
        self._log("survey_rejected")
        yield Waypoint("descend", wp.target.copy(), 21)
        return (yield from original)
