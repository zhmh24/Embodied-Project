"""Front RGB checks for the normalized Lift and Sort approaches."""
import numpy as np

from track1.front_cube import FrontCubeLocator
from track1.stack_inspection import fit_observed_cube
from track1.stack_tracking import silhouette_overlap, visible_pose


def face_axis(xy, yaw):
    """Choose the face direction closest to the local radial reach."""
    a = np.arctan2(xy[1], xy[0])
    theta = yaw + np.rint((a-yaw)/(np.pi/2)) * (np.pi/2)
    return np.array([np.cos(theta), np.sin(theta), 0.])


def table_pose(arm, image, color, joints, *, lift=False, initial=False):
    loc = arm.locator
    seed = FrontCubeLocator.locate(loc, image, color, max_residual_px=10,
                                   allow_hidden_top=lift, allow_hidden_left=lift)
    if seed is None:
        return None
    view = (image, loc.intrinsics, loc.world_to_camera)
    fit = fit_observed_cube(arm, [view], color, seed, tabletop=True)
    if fit is not None and np.linalg.norm(fit[:2]-seed) < .009:
        xy, yaw = fit[:2], fit[2]
        if silhouette_overlap(loc, image, color, xy, yaw) >= (.80 if initial else .90):
            return xy, float(yaw) if abs(yaw) > .035 else 0.
    if initial and lift:
        return visible_pose(arm, image, joints, color, seed)
    return None


def recheck(arm, image, color, joints, xy, yaw):
    """Update at most once in free space, never chase an obscured target."""
    if arm._tip_transform(joints[:5])[2, 3] < .065:
        return None
    seen = table_pose(arm, image, color, joints)
    if seen is None:
        return None
    pos, heading = seen
    mm = np.linalg.norm(pos-xy)*1000
    angle = abs((heading-yaw+np.pi/4) % (np.pi/2)-np.pi/4)
    if mm > 7 or angle > .20:
        raise RuntimeError(f"{color} moved or camera inconsistent before descent")
    if mm > 1.5 and angle < .10:
        return pos
    return None
