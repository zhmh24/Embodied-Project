"""Estimate recording consistency from contact proxies. Never exports arm commands."""
from types import SimpleNamespace

import numpy as np
from scipy.optimize import least_squares

from track1.arm_spec import CUBE_HALF
from track1.real_front import LowContrastLocator, profile, silhouette_pose
from track1.stack_inspection import fit_observed_cube
from track1.stack_tracking import silhouette_overlap
from track1.stack_v2 import PrintedStackLocator, Rectifier


def final_red_estimator():
    """Project the visible red outline assuming it rests on a 30 mm support.

    This assumed height makes the estimate unsuitable for classifying
    successful stacks. Use it only to examine sensitivity to the label.
    """
    cfg = profile("stack")
    k = np.asarray(cfg["rectified_K"])
    t = np.asarray(cfg["front_from_base"])
    t[:, 3] += t[:, 2] * (2 * CUBE_HALF)
    rectify = Rectifier(np.asarray(cfg["front_K"]), cfg["front_dist"], k)
    locator = PrintedStackLocator(k, t)
    policy = SimpleNamespace(locator=locator)

    def estimate(raw):
        rgb = rectify(raw)
        xy = locator.locate(rgb, "red", max_residual_px=10)
        if xy is None:
            return None
        pose = fit_observed_cube(policy, [(rgb, k, t)], "red", xy, tabletop=True)
        score = 0. if pose is None else silhouette_overlap(locator, rgb, "red", pose[:2], pose[2])
        if score < .82:
            line = silhouette_pose(locator, rgb, xy)
            if line is None:
                line = silhouette_pose(locator, rgb, xy, mask=LowContrastLocator)
            if line is not None:
                quality = silhouette_overlap(locator, rgb, "red", *line)
                if quality > score:
                    score, pose = quality, np.r_[line[0], line[1]]
        return pose[:2] if score >= .80 else None

    return estimate


def stationary_center(samples):
    if len(samples) < 2 or np.max(np.ptp(samples, axis=0)) > .002:
        return None
    return np.median(samples, axis=0)


def _transforms(frames, tip, angles):
    """Vectorized equivalent of ConsoleStack._tip_transform for offline fitting."""
    pose = np.repeat(np.eye(4)[None], len(angles), axis=0)
    for origin, joint in zip(frames, angles.T, strict=True):
        pose = pose @ origin
        c, s = np.cos(joint), np.sin(joint)
        rotation = np.stack([np.stack([c, -s], 1), np.stack([s, c], 1)], axis=1)
        pose[:, :, :2] = pose[:, :, :2] @ rotation
    return pose @ tip


def cross_validate(controller, anchors, wrist):
    """Compare held-out discrepancies with no fit, a geometry fit and wrist features.

    The pickup anchor is the initial red center. The placement anchor is
    either the initial green center plus one cube height or a final red
    center fitted at that height. Both are proxies, without ground truth.
    """
    ids = np.array(sorted(i for i in anchors if i in wrist and all(
        wrist[i].get(stage) is not None for stage in ("close", "seat"))))
    if len(ids) < 25:
        raise ValueError("Insufficient recording coverage")
    joints = np.array([anchors[i][0] for i in ids])
    target = np.array([anchors[i][1] for i in ids]) * 1000
    raw = np.array([[wrist[i][s] for s in ("close", "seat")] for i in ids])
    nominal = 1000 * np.array([-controller.pickup_offset_m, 0., controller.pickup_height_m-.015])
    # Penalty scales for 5 angular zeros (degrees), base and tip displacements
    # (mm), and a linear tip adjustment (mm per 10 pixels).
    sigma = np.array([5.]*5 + [15., 10., 8., 8., 5., 10.] + [1.25]*9)
    models = {"nominal": 0, "translation": 3, "kinematic": 11, "kinematic_and_wrist": 20}
    errors = {name: np.full_like(target, np.nan) for name in models}

    for fold in range(5):
        test = ids % 5 == fold
        train = ~test
        features = (raw - np.median(raw[train], axis=(0, 1))) / 10

        def predict(x):
            q = np.deg2rad(joints + x[:5]).reshape(-1, 5)
            fk = _transforms(controller.frames, controller.tip_frame, q).reshape(-1, 2, 4, 4)
            offset = nominal + x[8:11] + features @ x[11:].reshape(3, 3)
            return ((fk[:, :, :3, :3] @ offset[..., None])[..., 0]
                    + 1000 * fk[:, :, :3, 3] + x[5:8])

        for name, n in models.items():
            params = np.arange(5, 8) if name == "translation" else np.arange(n)

            def residual(z):
                x = np.zeros(20)
                x[params] = z
                delta = (predict(x) - target)[train]
                return np.r_[delta.ravel()/3, x/sigma]

            x = np.zeros(20)
            if n:
                fit = least_squares(residual, np.zeros(n), loss="soft_l1", max_nfev=80)
                if not fit.success:
                    raise RuntimeError(f"Fit failed on fold {fold} for {name}")
                x[params] = fit.x
            errors[name][test] = (predict(x) - target)[test]

    report = {"episodes": len(ids), "fold_sizes": [int(sum(ids % 5 == j)) for j in range(5)]}
    for name, delta in errors.items():
        assert np.isfinite(delta).all()
        report[name] = {}
        for stage, diff in zip(("close", "seat"), delta.transpose(1, 0, 2), strict=True):
            xy = np.linalg.norm(diff[:, :2], axis=1)
            xyz = np.linalg.norm(diff, axis=1)
            report[name][stage] = dict(xy_p50_p90_mm=np.percentile(xy, [50, 90]).round(3).tolist(),
                                       xyz_p50_p90_mm=np.percentile(xyz, [50, 90]).round(3).tolist())
    return report
