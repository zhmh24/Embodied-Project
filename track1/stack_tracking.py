"""Stack pose updates from RGB silhouettes and a rigid grasp in tool coordinates."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from track1.arm_spec import CUBE_HALF
from track1.stack_inspection import _edges, fit_observed_cube


def silhouette_overlap(locator, rgb, color, xy, yaw):
    """Approximate mask IoU with a 30 mm cube resting on the table."""
    if xy is None:
        return 0.
    pixels = locator._colored_pixels(rgb, color)
    if pixels is None:
        return 0.
    corners = Rotation.from_euler("z", yaw).apply(locator.corners) + [*xy, 0.]
    uv = locator._project(corners, locator.intrinsics, locator.world_to_camera)
    hull = ConvexHull(uv)
    planes = hull.equations
    inside = np.count_nonzero((pixels @ planes[:, :2].T + planes[:, 2]).max(axis=1) <= 0)
    # ConvexHull.volume is the continuous area in 2D. Round-off and raster
    # sampling can put a few more pixel centers inside the polygon.
    return min(1., inside / max(len(pixels) + hull.volume - inside, 1.))


def _green_fit(policy, rgb):
    """Return a planar support center and its silhouette agreement."""
    locator = policy.locator
    seed = locator.locate(rgb, "green", max_residual_px=10)
    if seed is None:
        return None, 0.
    view = (rgb, locator.intrinsics, locator.world_to_camera)
    fit = fit_observed_cube(policy, [view], "green", seed, tabletop=True)
    if fit is not None and np.linalg.norm(fit[:2] - seed) < .009:
        return fit[:2], silhouette_overlap(locator, rgb, "green", fit[:2], fit[2])
    return seed, silhouette_overlap(locator, rgb, "green", seed, 0.)


def green_pose(policy, rgb):
    """Choose the support outline with better projected area agreement.

    Chroma subsampling can tint a ring around the block. Estimate the ring
    from this component's own color separation and discard weak pixels only
    when the resulting projection better explains a nearby cube.
    """
    xy, score = _green_fit(policy, rgb)
    if score >= .93:
        return xy, score
    pixels = policy.locator._colored_pixels(rgb, "green")
    if pixels is None:
        return xy, score
    cols, rows = pixels.astype(int).T
    colors = rgb[rows, cols].astype(np.int16)
    chroma = colors[:, 1] - np.maximum(colors[:, 0], colors[:, 2])
    weak = chroma < .5 * np.median(chroma)
    if np.count_nonzero(weak) < 8:
        return xy, score
    cleaned = rgb.copy()
    cleaned[rows[weak], cols[weak]] = 0
    center, quality = _green_fit(policy, cleaned)
    if quality > score and (xy is None or np.linalg.norm(center - xy) < .006):
        return center, quality
    return xy, score


def reproject_center(old, new, xy):
    """Reproject a previously accepted center after a principal point update."""
    pixel = old._project(np.array([[*xy, CUBE_HALF]]), old.intrinsics, old.world_to_camera)[0]
    ray = new.pixel_to_world_ray @ [*pixel, 1.]
    if ray[2] >= -1e-6:
        return None
    point = new.camera_origin + (CUBE_HALF - new.camera_origin[2]) / ray[2] * ray
    if not np.isfinite(point).all() or np.linalg.norm(point[:2] - xy) > .012:
        return None
    return point[:2]


def retry_wrist(locator, rgb, intrinsics, extrinsics, prior, yaw):
    """Retry a rejected tabletop center with a small heading uncertainty.

    A sub-two-degree angle too small to resolve in front RGB can move wrist
    edges by several pixels. Only a broad, consistent wrist outline may vote.
    The same two-view calibration, descent and replan bounds still apply.
    """
    pixels = _edges(locator, rgb, "red")
    if pixels is None or len(pixels) < 80 or min(np.ptp(pixels, axis=0)) < 60:
        return None

    def errors(delta):
        corners = Rotation.from_euler("z", yaw + delta[2]).apply(locator.corners)
        xy = prior + delta[:2] / 1000
        uv = locator._project(corners + [*xy, 0], intrinsics, extrinsics)
        planes = ConvexHull(uv).equations
        distance = (pixels @ planes[:, :2].T + planes[:, 2]).max(axis=1) + .45
        return np.r_[distance, delta[:2] * .5, delta[2] * 10]

    bounds = np.array([10., 10., .07])
    fit = least_squares(errors, np.zeros(3), bounds=(-bounds, bounds), loss="soft_l1",
                        x_scale="jac", max_nfev=35)
    if not fit.success or abs(fit.x[2]) > .065 or np.percentile(abs(fit.fun[:-3]), 80) > 2.:
        return None
    return prior + fit.x[:2] / 1000


def wrist_center(locator, image, intrinsics, wrist_from_tip, prior, *, fine=False, robust_retry=False):
    """Measure the cube in tip coordinates, normally updating translation only.

    The table fixes the initial up vector. Unconstrained rotation from a
    clipped silhouette can tip the block during placement. If translation
    alone fails, first test pitch from rolling between the jaws. Allow
    small cross-axis errors only for an independently well-resolved fit.
    Reject ambiguous measurements without changing the kinematic prediction.
    """
    edges = _edges(locator, image, "red")
    if edges is None or len(edges) < 36:
        return None
    relative = (locator.corners - [0., 0., CUBE_HALF]) @ prior[:3, :3].T
    points = relative + prior[:3, 3]
    if (points @ wrist_from_tip[2, :3] + wrist_from_tip[2, 3]).min() < .015:
        return None

    def residual(delta):
        # Translation parameters are in mm. Optional pitch is in radians.
        xyz = points
        if len(delta) > 3:
            correction = (Rotation.from_euler("y", delta[3]) if len(delta) == 4
                          else Rotation.from_rotvec(delta[3:])).as_matrix()
            xyz = relative @ correction.T + prior[:3, 3]
        uv = locator._project(xyz + delta[:3] / 1000, intrinsics, wrist_from_tip)
        planes = ConvexHull(uv).equations
        # Pixel centers lie just inside the silhouette. Only measured edges
        # vote, so the image border cannot become a fictitious cube edge.
        distance = (edges @ planes[:, :2].T + planes[:, 2]).max(axis=1) + .45
        if len(delta) > 3:
            return np.r_[distance, delta[:3] * 2, delta[3:] * 25]
        return np.r_[distance, delta * 2]

    fit = least_squares(residual, np.zeros(3), bounds=(-5., 5.), loss="soft_l1",
                        f_scale=1.5, max_nfev=25)
    measured = prior.copy()
    if (fit.success and np.percentile(abs(fit.fun[:-3]), 75) <= 2
            and np.linalg.norm(fit.x) <= 4.5):
        measured[:3, 3] += fit.x / 1000
        return measured

    # A slip must explain a broad, well-resolved outline. A single visible
    # edge or an optimizer near its bounds is insufficient to change pitch.
    if len(edges) < 100 or np.min(np.ptp(edges, axis=0)) < 80:
        return None
    bounds = np.array([5., 5., 5., .32])
    fit = least_squares(residual, np.zeros(4), bounds=(-bounds, bounds), loss="soft_l1",
                        f_scale=1.5, max_nfev=35)
    if (fine and fit.success and abs(fit.x[3]) <= .04 and np.linalg.norm(fit.x[:3]) <= 4.5
            and np.percentile(abs(fit.fun[:-4]), 90) <= 2.5):
        # Tiny rotations are nuisance variables here. Require a subpixel
        # explanation of the broad contour and agreement on translation,
        # and leave the grasp orientation unchanged.
        bounds = np.array([5., 5., 5., .04, .05, .04])
        start = np.r_[fit.x[:3], 0., fit.x[3], 0.]
        refined = least_squares(residual, start, bounds=(-bounds, bounds),
                                loss="soft_l1", f_scale=1.5, max_nfev=25)
        shift = refined.x[:3]
        if (refined.success and np.linalg.norm(refined.x[3:]) < .04
                and np.linalg.norm(shift) <= 4.5 and np.linalg.norm(shift - fit.x[:3]) <= .8
                and np.percentile(abs(refined.fun[:-6]), 90) <= 1.):
            measured[:3, 3] += shift / 1000
            return measured
    if (not fit.success or not .04 < abs(fit.x[3]) < .30
            or np.linalg.norm(fit.x[:3]) > 4.75):
        return None
    quality = np.percentile(abs(fit.fun[:-4]), 90)
    adjustment = np.array([0., fit.x[3], 0.])
    if quality > 2.:
        # Tiny cross-axis offsets can displace long projected edges by a few
        # pixels. Test this only when the pitch candidate already nearly fits.
        if quality > 4.:
            return None
        bounds = np.array([5., 5., 5., .035, .32, .035])
        start = np.r_[fit.x[:3], adjustment]
        refined = least_squares(residual, start, bounds=(-bounds, bounds),
                                loss="soft_l1", f_scale=1.5, max_nfev=25)
        if (robust_retry and refined.success
                and np.percentile(abs(refined.fun[:-6]), 90) > 1.):
            # Isolated occluded edges can pull the fit away from the contour.
            # Re-score every original edge with the same acceptance limits.
            refined = least_squares(residual, refined.x, bounds=(-bounds, bounds),
                                    loss="cauchy", f_scale=1., max_nfev=25)
        shift = refined.x[:3]
        adjustment = refined.x[3:]
        if (not refined.success or abs(adjustment[1] - fit.x[3]) > .015
                or not .04 < abs(adjustment[1]) < .30
                or np.max(abs(adjustment[[0, 2]])) > .03
                or np.linalg.norm(shift) > 4.75 or np.linalg.norm(shift - fit.x[:3]) > .8
                or np.percentile(abs(refined.fun[:-6]), 90) > 1.):
            return None
        fit = refined
    measured[:3, :3] = Rotation.from_rotvec(adjustment).as_matrix() @ prior[:3, :3]
    measured[:3, 3] += fit.x[:3] / 1000
    return measured


def transfer_target(policy, gripper, cube, target, joint_seed, upper=None):
    """Try a shorter roll if the nominal arm path spins a held cube over 90°."""
    angles, error = policy._solve_held_position(gripper, cube, target, joint_seed, upper=upper)
    if not policy.rigid_tracking or abs(angles[4] - joint_seed[4]) <= np.pi / 2:
        return angles, error

    # Keep the same gripper-relative center, up vector and joint limits.
    # On the high transfer only, lower the intermediate goal to reduce
    # flexion. The center is still 60 mm above the support's top surface.
    rotation = gripper[:3, :3]
    center = rotation.T @ (cube[:3, 3] - gripper[:3, 3])
    up = rotation.T @ cube[:3, 2]
    carrying = upper is None
    goal = np.array(target, dtype=float)
    if carrying:
        goal[2] = .090

    def residual(q):
        tip = policy._tip_transform(q)
        return np.r_[tip[:3, 3] + tip[:3, :3] @ center - goal,
                     .065 * (tip[:3, :3] @ up - [0, 0, 1]), .010 * (q[4] - joint_seed[4])]

    alternative, distance = policy._fit(residual, joint_seed, upper)
    if abs(alternative[4] - joint_seed[4]) < np.pi / 2 and distance < (.022 if carrying else .006):
        return alternative, distance
    return angles, error


def seating_shift(up, radial, drift):
    """Extra XY shift as a tilted cube settles, bounded to 2 mm.

    The existing release calibration includes the usual inward tilt. Only
    compensate its excess, using the half side as the lever arm. If the
    tilt reverses, blend out the inward model over the first degree.
    """
    outward = float(up @ radial)
    if outward > 0:
        scale = min(1., outward / np.sin(np.deg2rad(1.)))
        return min(.002, CUBE_HALF * outward + drift * scale) * radial
    magnitude = np.linalg.norm(up)
    excess = max(0., magnitude - np.sin(np.deg2rad(6.)))
    return up * (min(.002, CUBE_HALF * excess) / max(magnitude, 1e-6))


def temporary_resistance(height_mm, lag, settled, free_samples):
    """Reject an early, transient encoder excursion as evidence of contact.

    At positive offsets, demand either agreement with the median free-space
    readings or persistence through the stationary hold. The descent limits
    and the original resistance threshold still apply.
    """
    return (height_mm > 0 and settled < .0007
            and lag - np.median(free_samples) < .0007)


def rotated_support(locator, image, intrinsics, extrinsics, goal):
    """Measure the support in the same wrist image after a large tool rotation.

    This cancels a small camera-origin error shared by both blocks. Require
    a broad outline with edges constraining both axes and a nearby tabletop
    solution. An ambiguous view leaves the front-camera goal unchanged.
    """
    from types import SimpleNamespace

    edges = _edges(locator, image, "green")
    if edges is None or len(edges) < 80 or np.min(np.ptp(edges, axis=0)) < 80:
        return goal
    frame = (image, intrinsics, extrinsics)
    fit = fit_observed_cube(SimpleNamespace(locator=locator), [frame], "green", goal, tabletop=True)
    if fit is None or np.linalg.norm(fit[:2] - goal) > .004:
        return goal
    corners = Rotation.from_euler("z", fit[2]).apply(locator.corners) + [*fit[:2], 0]
    if (corners @ extrinsics[2, :3] + extrinsics[2, 3]).min() < .015:
        return goal
    uv = locator._project(corners, intrinsics, extrinsics)
    planes = ConvexHull(uv).equations
    distances = edges @ planes[:, :2].T + planes[:, 2]
    if np.percentile(abs(np.max(distances, axis=1) + .5), 90) > 2.5:
        return goal
    normals = planes[np.argmax(distances, axis=1), :2]
    if np.linalg.eigvalsh(normals.T @ normals / len(normals))[0] < .12:
        return goal
    return fit[:2]


def palm_center(tip):
    """Approximate the center of the gripper body, 60 mm behind the fingertip."""
    return tip[:3, 3] - .060 * tip[:3, 2]


def visible_pose(policy, image, joints, color, seed):
    """Fit a partially covered table cube from the exposed side of the arm.

    Project the palm from measured joints and fit arcs facing away from it.
    Changing the camera mount does not move the palm. No simulator mask,
    depth or object pose is used.
    """
    if seed is None:
        return None
    locator = policy.locator
    pixels = locator._colored_pixels(image, color)
    if pixels is None:
        return None
    if color == "green":
        u, v = pixels.astype(int).T
        rgb = image[v, u].astype(np.int16)
        chroma = rgb[:, 1] - np.maximum(rgb[:, 0], rgb[:, 2])
        pixels = pixels[chroma >= .5 * np.median(chroma)]
    if (not 450 <= len(pixels) <= 2200 or min(np.ptp(pixels, axis=0)) < 18
            or max(np.ptp(pixels, axis=0)) > 70):
        return None
    k, ex = locator.intrinsics, locator.world_to_camera
    tip = policy._tip_transform(joints[:5])
    palm = palm_center(tip)
    if tip[2, 3] < .065 or palm[2] < .075 or ex[2, :3] @ palm + ex[2, 3] < .025:
        return None
    away = pixels.mean(axis=0) - locator._project(palm[None], k, ex)[0]
    distance = np.linalg.norm(away)
    if not 25 < distance < 210:
        return None
    away /= distance

    theta = np.arange(64) * np.pi / 32
    directions = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    observed = (pixels @ directions.T).max(0) + .45
    visible = directions @ away
    # Coarse search over distinct headings of a square. Each arc fits the
    # pixel translation of the projected shape in one small linear solve.
    yaws = np.arange(-15, 15) * np.pi / 60
    poses = Rotation.from_euler("z", yaws[:, None]).as_matrix()
    xyz = locator.corners @ poses.transpose(0, 2, 1) + [*seed, 0.]
    uv = locator._project(xyz.reshape(-1, 3), k, ex).reshape(len(yaws), 8, 2)
    support = (uv @ directions.T).max(1)
    arcs = np.stack([np.roll(np.arange(64) < 29, j) for j in range(0, 64, 2)])
    arcs = arcs[(arcs @ visible) > 12]
    bases = np.linalg.pinv(arcs[:, :, None] * directions[None])
    shifts = (observed - support) @ bases.transpose(0, 2, 1)

    def loss(error):
        # Missing pixels may only shorten the support on the hidden side.
        robust = error / np.sqrt(1 + (error/1.5)**2)
        return np.where((error < 0) | (visible > .53), error, robust)

    def project(x):
        corners = Rotation.from_euler("z", x[2]).apply(locator.corners)
        return locator._project(corners + [*x[:2], 0], k, ex)

    def residual(x):
        return (project(x) @ directions.T).max(0) - observed

    errors = (support - observed)[None] + shifts @ directions.T
    costs = np.mean(loss(errors)**2, axis=-1)
    origin = locator._project(np.array([[*seed, CUBE_HALF]]), k, ex)[0]
    starts, fits = [], []
    for index in np.argsort(costs.ravel()):
        i, j = np.unravel_index(index, costs.shape)
        shift, angle = shifts[i, j], yaws[j]
        if any(np.linalg.norm(shift-a) < 2 and abs((angle-b+np.pi/4) % (np.pi/2)-np.pi/4) < .15
               for a, b in starts):
            continue
        starts.append((shift, angle))
        ray = locator.pixel_to_world_ray @ [*(origin + shift), 1]
        if ray[2] >= -1e-6:
            continue
        xyz = locator.camera_origin + (CUBE_HALF - locator.camera_origin[2]) / ray[2] * ray
        fit = least_squares(lambda x: loss(residual(x)), np.r_[xyz[:2], angle], max_nfev=35)
        if fit.success:
            fits.append(fit)
        if len(starts) >= 4:
            break
    if not fits:
        return None
    best = min(fits, key=lambda f: f.cost)
    x = best.x
    err = residual(x)
    if (np.mean(best.fun**2) > 1.35 or np.mean(abs(err) < 1.5) < .5
            or not .15 <= x[0] <= .314 or abs(x[1]) > .083
            or np.linalg.norm(x[:2] - seed) > .019):
        return None
    hull = ConvexHull(project(x))
    planes = hull.equations
    margin = (pixels @ planes[:, :2].T + planes[:, 2]).max(1)
    if np.mean(margin <= .75) < .97 or len(pixels) < .45 * hull.volume:
        return None
    # Require two independently constrained directions on the visible arc.
    normals = directions[(visible > .25) & (abs(err) < 1.5)]
    if len(normals) < 17 or np.linalg.eigvalsh(normals.T @ normals / len(normals))[0] < .12:
        return None
    return x[:2], (x[2]+np.pi/4) % (np.pi/2) - np.pi/4
