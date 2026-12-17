"""Small, per-episode front-camera pose updates from the marked tabletop."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


# Two horizontal and two interior vertical tape centerlines in right-base metres.
# The outside stripes are often clipped by rectification or hidden by a robot.
LINES = np.array([[1., 0., -.141], [1., 0., -.323], [0., 1., -.092], [0., 1., -.266]])


def _project_lines(k, pose):
    h = k @ pose[:, [0, 1, 3]]
    lines = np.linalg.solve(h.T, LINES.T).T
    return lines / np.linalg.norm(lines[:, :2], axis=1, keepdims=True)


def _samples(rgb, k, pose, *, wide=False):
    """Read opposite edge pairs, avoiding tape crossings and clipped borders."""
    gray = rgb.max(axis=2)
    cutoff = np.clip(.61*np.percentile(gray[::8, ::8], 90), 65., 155.)
    dark = gray < cutoff
    if wide:
        # Do not treat a colored block touching a stripe as part of its edge.
        color = np.ptp(rgb, axis=2) > 40
    h = k @ pose[:, [0, 1, 3]]
    hits = []
    radius = 36 if wide else 24
    window = 2*radius + 1
    for i, (a, b, c) in enumerate(LINES):
        axis = int(b)
        for j, x in enumerate(np.arange(-.059, .422, .007) if a else np.arange(.166, .304, .005)):
            if a and min(abs(x-.092), abs(x-.266)) < .024:
                continue
            position = h @ ([-c, x, 1.] if a else [x, -c, 1.])
            u, v = position[:2]/position[2]
            cross, along = (u, v) if axis else (v, u)
            column = int(along)
            mask = dark if axis else dark.T
            start = int(cross)-radius
            if column < 0 or column >= len(mask) or start < 0 or start+window > mask.shape[1]:
                continue
            line = mask[column, start:start+window]
            edges = np.flatnonzero(line[1:] != line[:-1])+1
            edges = edges[int(line[0]):]
            for lo, hi in zip(edges[::2], edges[1::2]):
                mid = start+(lo+hi)*.5
                if 9 <= hi-lo <= 21 and abs(mid-cross) < (24 if wide else 13):
                    if wide:
                        tint = color if axis else color.T
                        if tint[column, start+lo-1:start+hi+1].any():
                            continue
                    px = (mid, column+.5) if axis else (column+.5, mid)
                    hits.append([i, (j//3) % 3 == 1, *px, 1.])
                    break
    return np.asarray(hits, float).reshape(-1, 5)


def align_table(locator, rgb, *, wide=False):
    """Return an updated locator and diagnostics, without changing any stored calibration."""
    k, t = locator.intrinsics, locator.world_to_camera
    hits = _samples(rgb, k, t, wide=wide)
    group, test = hits[:, 0].astype(int), hits[:, 1].astype(bool)
    count = np.bincount(group, minlength=4)
    if (np.any(count < [21, 21, 12, 12]) or np.any(np.bincount(group[test], minlength=4) < 3)
            or np.any(np.bincount(group[~test], minlength=4) < 6)):
        raise ValueError(f"Insufficient tape for auto alignment {count.tolist()}. Check front view")

    def transform(delta):
        dr = Rotation.from_rotvec(delta[3:]).as_matrix()
        return dr @ np.c_[t[:, :3], t[:, 3]-t[:, :3] @ delta[:3]]

    def errors(pose):
        return (_project_lines(k, pose)[group]*hits[:, 2:]).sum(axis=1)

    def residual(x):
        return np.r_[errors(transform(x))[~test], x[:3]/.006, x[3:]/.014]

    initial = np.abs(errors(t)[test])
    before = float(np.median(initial))
    report = dict(count=count.tolist(), before_px=before, applied=False)
    if before < .65 and np.percentile(initial, 90) < 1.8:
        return locator, report
    fit = least_squares(residual, np.zeros(6), loss="soft_l1", f_scale=.65, max_nfev=25)
    updated = transform(fit.x)
    held = abs(errors(updated)[test])
    after = float(np.median(held))
    # Check the induced displacement over all three regions, in millimetres.
    grid = np.array([[x, y, 1] for x in (.15, .314) for y in (-.083, .092, .266, .441)])
    old = np.linalg.solve(t[:, [0, 1, 3]], updated[:, [0, 1, 3]] @ grid.T).T
    shift = 1000*np.linalg.norm(old[:, :2]/old[:, 2:] - grid[:, :2], axis=1)
    report.update(after_px=after, p90_px=float(np.percentile(held, 90)), max_mm=float(shift.max()))
    if wide:
        # Wider search requires better agreement on EVERY unseen stripe.
        if (np.any(count < [26, 26, 14, 14]) or before < 1.5 or after > .65
                or any(np.percentile(held[group[test] == i], 90) > 1.4 for i in range(4))):
            raise ValueError("Unconfirmed wide Stack table fit")
        report["wide"] = True
    if (not fit.success or report["p90_px"] > 1.8 or shift.max() > (25 if wide else 12)
            or np.linalg.norm(fit.x[3:]) > np.deg2rad(2.5) or np.linalg.norm(fit.x[:3]) > .018):
        raise ValueError("Inconsistent or excessive front shift. Check calibration before moving")
    if before-after < .35 or after > .7*before:
        if before > 1.3 or np.percentile(initial, 90) > 2.5:
            raise ValueError("Unconfirmed table alignment. Check calibration before moving")
        return locator, report
    report["applied"] = True
    return type(locator)(k, updated), report


def align_view(locator, rectify, rgb, task, view):
    """Only a verified fit may recover a view beyond the original six-pixel limit."""
    delta = 0.
    if view:
        from track1.real_front import _match
        name, delta = _match(rgb, task)
        if view != name or delta > 13:
            raise ValueError(f"Unexpected {name} view or tape shift {delta:.1f} px. Refit front camera")
    corrected, report = align_table(locator, rectify(rgb))
    if delta > 6 and not report["applied"]:
        raise ValueError("Unexpected table alignment without a verified correction")
    return corrected, report


def align_rig(cfg, rgb):
    """Fit the first V2 frame on the course tape detector's rectified grid."""
    import cv2
    from track1.front_cube import FrontCubeLocator
    from track1.stack_v2 import intrinsics, extrinsics, matrix

    if not isinstance(rgb,np.ndarray) or rgb.shape != (480,640,3) or rgb.dtype != np.uint8:
        raise ValueError("Auto-table needs the original 640x480 RGB frame")
    raw = intrinsics(cfg["front_K"])
    dist = matrix(cfg.get("front_dist", [0.]*5), (5,))
    k = np.array([[330.,0,320.],[0,330.,240.],[0,0,1.]])
    if np.any(dist) or not np.allclose(k,raw):
        rgb = cv2.undistort(rgb, raw, dist, None, k)
    locator = FrontCubeLocator(k,extrinsics(cfg["front_from_base"]))
    active, report = align_table(locator,rgb)
    return active.world_to_camera, report
