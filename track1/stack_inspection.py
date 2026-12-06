"""Passive Stack inspection using calibrated RGB, joint angles and cube size."""
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from track1.lift import CUBE_HALF


def _edges(locator, image, colour):
    pixels = locator._colored_pixels(image, colour)
    if pixels is None:
        return None
    mask = np.zeros(image.shape[:2], bool)
    cols, rows = pixels.astype(int).T
    mask[rows, cols] = True
    boundary = mask & ~ndimage.binary_erosion(mask)
    if colour == 'green':
        # Where the red cube covers green, the colour boundary is inside
        # the green silhouette and supplies no observed green outer edge.
        red = locator._colored_pixels(image, 'red')
        if red is not None:
            occluder = np.zeros_like(mask)
            u, v = red.astype(int).T
            occluder[v, u] = True
            boundary &= ~ndimage.binary_dilation(occluder, iterations=3)
    boundary[[0, -1], :] = False
    boundary[:, [0, -1]] = False
    rows, cols = np.where(boundary)
    if len(rows) < 16:
        return None
    stride = max(1, len(rows) // 180)
    return np.column_stack((cols[::stride], rows[::stride])) + 0.5


def fit_observed_cube(policy, frames, colour, initial_xy):
    locator = policy.locator
    views = []
    for rgb, intrinsics, extrinsics in frames:
        pixels = _edges(locator, rgb, colour)
        if pixels is not None:
            views.append((pixels, intrinsics, extrinsics))
    if not views:
        return None
    red = colour == 'red'
    height = (3 if red else 1) * CUBE_HALF
    corners = locator.corners - [0, 0, CUBE_HALF]

    def residual(params):
        xy = initial_xy + params[:2]
        z = height + (params[3] if red else 0)
        rot = Rotation.from_euler('zyx', [params[2], *(params[4:] if red else [0, 0])])
        world = rot.apply(corners) + [*xy, z]
        errors = []
        for pixels, intrinsics, extrinsics in views:
            projected = locator._project(world, intrinsics, extrinsics)
            planes = ConvexHull(projected).equations
            # Signed distance to the closest silhouette edge. Hidden edges need no pixels.
            errors.extend((pixels @ planes[:, :2].T + planes[:, 2]).max(axis=1))
        return np.asarray(errors)

    bounds = np.array([.09, .09, np.pi/2] + ([.065, .9, .9] if red else []))
    best = None
    for yaw in (0., np.pi/4):
        seed = np.zeros(len(bounds))
        seed[2] = yaw
        fit = least_squares(residual, seed, bounds=(-bounds, bounds), loss='soft_l1',
                            x_scale='jac', max_nfev=75)
        if best is None or fit.cost < best.cost:
            best = fit
    x = best.x
    if not best.success or np.percentile(abs(best.fun), 80) > 2:
        return None
    tilt = np.rad2deg(np.arccos(np.clip(np.cos(x[4])*np.cos(x[5]), -1, 1))) if red else 0
    return np.r_[initial_xy + x[:2], height + (x[3] if red else 0), tilt]


def inspect_stack(policy, initial, front, wrist, joints):
    def verdict(label, reason, **details):
        return dict(label=label, reason=reason, **details)

    if len(joints) < 3 or np.any(joints[:, -1] < .5):
        return verdict('unclear', 'release unconfirmed')
    locator = policy.locator
    green_start = locator.locate(initial, 'green')
    if green_start is None:
        return verdict('unclear', 'green reference unavailable')
    estimates = []
    green_positions = []
    for image, wrist_image, q in zip(front, wrist, joints, strict=True):
        tip = policy._tip_transform(q[:5]).astype(float)
        views = [(image, locator.intrinsics, locator.world_to_camera),
                 (wrist_image, policy.wrist_intrinsics, policy.wrist_from_tip @ np.linalg.inv(tip))]
        green = fit_observed_cube(policy, views, 'green', green_start)
        if green is None:
            return verdict('unclear', 'green outline unreliable')
        red = fit_observed_cube(policy, views, 'red', green[:2])
        if red is None:
            return verdict('unclear', 'red outline unreliable')
        estimates.append(red - green)
        green_positions.append(green[:2])
    samples = np.array(estimates)
    if np.max(np.ptp(samples[:, :3], axis=0)) > .0015:
        return verdict('unclear', 'relative position changing')
    xy = np.linalg.norm(samples[:, :2], axis=1) * 1000
    height = samples[:, 2] * 1000
    tilt = samples[:, 3]
    details = dict(xy_mm=float(np.median(xy)), height_mm=float(np.median(height)), tilt_deg=float(np.median(tilt)))
    # A provisional 1 mm horizontal guard band, plus vertical and attitude checks.
    if np.min(xy) > 5 and np.all(abs(height - 30) <= 2) and max(tilt) < 8:
        green_xy = np.median(green_positions, axis=0)
        red_xy = np.median(np.asarray(green_positions) + samples[:, :2], axis=0)
        return verdict('offset', 'lateral offset', green_xy=green_xy.tolist(),
                       red_xy=red_xy.tolist(), **details)
    if np.max(xy) < 3 and np.all(abs(height - 30) <= 2) and max(tilt) < 8:
        return verdict('good', 'stable centered stack', **details)
    return verdict('unclear', 'near boundary or unsupported geometry', **details)
