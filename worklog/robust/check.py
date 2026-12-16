"""Small offline regressions for the three V2 tasks. No gym or physical device."""
import numpy as np
from scipy.spatial import ConvexHull
from types import SimpleNamespace

from track1.front_cube import FrontCubeLocator
from track1.front_policy import CameraStack
from track1.pickup_feedback import face_axis, recheck
from track1.real_front import TableLocator, profile
from track1.table_alignment import align_table, align_view


def rejected(fn):
    try:
        fn()
    except (ValueError, RuntimeError):
        return
    raise AssertionError("Expected an invalid observation to stop the operation")


def cube(loc, xy, rgb=(200, 20, 20)):
    corners = loc._project(loc.corners+[*xy, 0], loc.intrinsics, loc.world_to_camera)
    v, u = np.indices((480, 640))
    inside = np.ones_like(u, dtype=bool)
    for a, b, c in ConvexHull(corners).equations:
        inside &= (u+.5)*a+(v+.5)*b+c <= 0
    image = np.full((480, 640, 3), [175, 202, 173], dtype=np.uint8)
    image[inside] = rgb
    return image


def table():
    # 1 pixel per millimetre, +X down, +Y right. All four stripes visible.
    k = np.array([[400., 0, 320.], [0, 400., 240.], [0., 0., 1.]])
    t = np.array([[0., 1., 0., -.18], [1., 0., 0., -.23], [0., 0., -1., .4]])
    loc = FrontCubeLocator(k, t)
    image = np.full((480, 640, 3), 212, np.uint8)
    for row in (151, 333):
        image[row-9:row+9] = 38
    for col in (232, 406):
        image[:, col-9:col+9] = 38
    same, info = align_table(loc, image)
    assert same is loc and not info["applied"]
    moved = np.roll(image, (-3, 5), axis=(0, 1))
    corrected, info = align_table(loc, moved)
    assert info["applied"] and info["p90_px"] < .3 and 5 < info["max_mm"] < 7
    # Test the tabletop projection. A plane alone does not tightly identify
    # camera translation independently of a small change in tilt.
    points = np.array([[.18, -.06, .015], [.22, .18, .015], [.28, .39, .015]])
    uv = loc._project(points, k, t)
    after = corrected._project(points, k, corrected.world_to_camera)
    np.testing.assert_allclose(after, uv+[5, -3], atol=.4)
    np.testing.assert_allclose(loc.camera_origin[:2], [.23, .18])
    rejected(lambda: align_table(loc, np.full_like(image, 85)))
    rejected(lambda: align_table(loc, np.roll(image, 23, axis=1)))
    hidden = image.copy()
    hidden[:, 210:255] = 220
    rejected(lambda: align_table(loc, hidden))
    # Require the selected recording family even if the unwarped table fits.
    rejected(lambda: align_view(loc, lambda _: image, image, "sort", "sort_late"))
    print("Table fit, held-out stripes, rejection and input immutability passed")


def observations():
    cfg = profile("lift")
    loc = TableLocator(cfg["rectified_K"], cfg["front_from_base"])
    xy = np.array([.224, .01])
    green = cube(loc, xy, (39, 173, 37))
    assert np.linalg.norm(loc.locate(green, "green")-xy) < .001
    assert TableLocator._colored_pixels(np.full_like(green, [175, 202, 173]), "green") is None
    pose = np.eye(4)
    pose[2, 3] = .080
    arm = SimpleNamespace(locator=loc, _tip_transform=lambda q: pose)
    arm_q = np.zeros(6)
    assert recheck(arm, cube(loc, xy), "red", arm_q, xy, 0.) is None
    new = xy+[0., .005]
    update = recheck(arm, cube(loc, new), "red", arm_q, xy, 0.)
    assert update is not None and np.linalg.norm(update-new) < .001
    rejected(lambda: recheck(arm, cube(loc, xy+[0., .012]), "red", arm_q, xy, 0.))
    pose[2, 3] = .04
    assert recheck(arm, cube(loc, new), "red", arm_q, xy, 0.) is None
    for reach in (np.array([.23, .17]), np.array([.19, -.22])):
        for yaw in np.linspace(-np.pi/4, np.pi/4, 15):
            axis = face_axis(reach, yaw)
            assert abs(np.linalg.norm(axis)-1) < 1e-8
            assert axis[:2] @ reach > .70*np.linalg.norm(reach)
            assert abs(np.sin(2*(np.arctan2(axis[1], axis[0])-yaw))) < 1e-6
    stack = object.__new__(CameraStack)
    stack.locator, stack.visual_feedback = loc, True
    assert not stack._correct_front_center(xy, [new, new], cube(loc, new), 0.)
    assert stack.locator is loc
    np.testing.assert_allclose(stack.local_shift_mm, [0., 5.], atol=1e-6)
    far = xy+[0., .012]
    rejected(lambda: stack._correct_front_center(xy, [far, far], cube(loc, far), 0.))
    assert stack._correct_front_center(xy, [new, new], cube(loc, xy), 0.)
    assert stack.locator is not loc
    print("Tint, pickup yaw, bounded update, low-arm rejection and target motion passed")


if __name__ == "__main__":
    table()
    observations()
