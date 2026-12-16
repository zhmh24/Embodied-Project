"""Deterministic Stack tracking checks. No renderer, robot or course data required."""
from types import SimpleNamespace
from io import BytesIO

import numpy as np
from PIL import Image
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from track1.arm_spec import CUBE_HALF
from track1.front_cube import FrontCubeLocator
from track1.front_policy import CameraStack
from track1.stack_tracking import (
    green_pose, reproject_center, retry_wrist, rotated_support, seating_shift,
    silhouette_overlap, temporary_resistance, transfer_target, visible_pose, wrist_center,
)


def frame(locator, pose, color):
    corners = (locator.corners - [0, 0, CUBE_HALF]) @ pose[:3, :3].T + pose[:3, 3]
    uv = locator._project(corners, locator.intrinsics, locator.world_to_camera)
    planes = ConvexHull(uv).equations
    rows, cols = np.indices((480, 640))
    mask = np.ones(rows.shape, bool)
    for a, b, c in planes:
        mask &= a * (cols + .5) + b * (rows + .5) + c <= 0
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    image[mask] = color
    return image


def support():
    k = np.array([[330., 0, 320], [0, 330., 240], [0, 0, 1.]])
    ex = np.array([[0, 1., 0, -.16], [1., 0, 0, -.25], [0, 0, -1., .39]])
    loc = FrontCubeLocator(k, ex)
    p = SimpleNamespace(locator=loc)
    pose = np.eye(4)
    pose[:3, 3] = [.219, -.042, .015]
    for yaw in [-.58, 0., .29, .7]:
        pose[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
        image = frame(loc, pose, [10, 180, 30])
        xy, score = green_pose(p, image)
        assert score >= .90 and np.linalg.norm(xy - pose[:2, 3]) < .0007
        masked = image.copy()
        masked[:int(np.median(np.where(masked[:, :, 1])[0])), :] = 0
        assert silhouette_overlap(loc, masked, "green", xy, yaw) < .70
        assert green_pose(p, masked)[1] < .8
        payload = BytesIO()
        Image.fromarray(image).save(payload, format="JPEG", quality=70)
        payload.seek(0)
        with Image.open(payload) as decoded:
            compressed = np.array(decoded)
        before = compressed.copy()
        xy, score = green_pose(p, compressed)
        assert score >= .80 and np.linalg.norm(xy-pose[:2, 3]) < .001
        np.testing.assert_array_equal(before, compressed)
    assert green_pose(p, np.zeros_like(image)) == (None, 0.)
    shifted = k.copy()
    shifted[:2, 2] += [1.8, -1.7]
    corrected = FrontCubeLocator(shifted, ex)
    center = reproject_center(loc, corrected, xy)
    prior = loc._project(np.array([[*xy, .015]]), k, ex)
    actual = loc._project(np.array([[*center, .015]]), shifted, ex)
    np.testing.assert_allclose(prior, actual)
    shifted[:2, 2] += 30
    assert reproject_center(loc, FrontCubeLocator(shifted, ex), xy) is None


def pickup():
    k = np.array([[612., 0., 320.], [0., 612., 240.], [0., 0., 1.]])
    ex = np.array([[1., 0, 0, -.21], [0, -1., 0, .03], [0, 0, -1., .12]])
    locator = FrontCubeLocator(k, ex)
    pose = np.eye(4)
    pose[:3, 3] = [.215, .025, .015]
    xy = pose[:2, 3]
    for delta in [-.031, .029]:
        pose[:3, :3] = Rotation.from_euler("z", delta).as_matrix()
        rgb = frame(locator, pose, [220, 35, 35])
        center = retry_wrist(locator, rgb, k, ex, xy + [.002, -.002], 0.)
        assert center is not None and np.linalg.norm(center-xy) < .00025
    assert retry_wrist(locator, np.zeros_like(rgb), k, ex, xy, 0.) is None


def occluded():
    # Looking straight down gives a known wrist occlusion direction.
    k = np.array([[330., 0., 320.], [0., 330., 240.], [0., 0., 1.]])
    ex = np.array([[0., 1., 0., 0.], [1., 0., 0., -.23], [0., 0., -1., .39]])
    loc = FrontCubeLocator(k, ex)
    tip = np.eye(4)
    tip[:3, 3] = [.23, -.055, .15]
    policy = SimpleNamespace(locator=loc, _tip_transform=lambda q: tip, wrist_from_tip=np.eye(3, 4))
    pose = np.eye(4)
    pose[:3, 3] = [.23, 0., CUBE_HALF]
    xy = pose[:2, 3]
    joints = np.zeros(6)
    for color, rgb in (("red", [220, 35, 35]), ("green", [20, 200, 30])):
        for yaw in [-.70, -.50, -.26, 0., .29, .47, .76]:
            pose[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
            image = frame(loc, pose, rgb)
            left = np.where(image[:, :, 1])[1].min()
            for gap in (5, 9):
                image[:, :left+gap] = 0
                seed = loc.locate(image, color, max_residual_px=10)
                assert np.linalg.norm(seed-xy) > .002
                estimate = visible_pose(policy, image, joints, color, seed)
                assert estimate is not None
                assert np.linalg.norm(estimate[0]-xy) < .0005
                assert abs(estimate[1]-yaw) < .025
        # Unknown direction, low wrist, and a large uncalibrated projection.
        for y, z in ((.001, .15), (-.055, .064), (-.20, .15)):
            tip[1:3, 3] = [y, z]
            assert visible_pose(policy, image, joints, color, seed) is None
        tip[1:3, 3] = [-.055, .15]
        assert visible_pose(policy, image, joints, color, None) is None
        image[:, :left+20] = 0
        assert visible_pose(policy, image, joints, color, seed) is None
        assert visible_pose(policy, np.zeros_like(image), joints, color, seed) is None

    from track1.stack_v2 import ConsoleStack
    assert not ConsoleStack.occlusion_tracking and not ConsoleStack.rescan_home

    # The same 1.6 mm discrepancy projects to less than 1.5 pixels in this
    # view. Still require a consistent pair and bounded camera correction.
    model = object.__new__(CameraStack)
    model.locator = loc
    measured = xy + [.0016, 0.]
    assert not model._correct_front_center(xy, [measured, measured])
    model.occlusion_tracking = True
    for samples in ([measured], [measured, measured + [.0007, 0.]],
                    [xy, xy + [.0001, 0.]], [xy + [.012, 0.]] * 2):
        assert not model._correct_front_center(xy, samples)
        assert model.locator is loc
    assert model._correct_front_center(xy, [measured, measured])
    assert 1. < np.linalg.norm(model.front_shift_px) < 1.5
    np.testing.assert_array_equal(loc.intrinsics, k)


def tracking():
    k = np.array([[515., 0., 320.], [0., 515., 240.], [0., 0., 1.]])
    ex = np.c_[Rotation.from_euler("x", 25., degrees=True).as_matrix(),
               [.0079, .02178, .0434]]
    loc = FrontCubeLocator(k, ex)
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("xyz", [179.7, -1.5, 179.6], degrees=True).as_matrix()
    pose[:3, 3] = [-.0176, -.0002, .0127]
    image = frame(loc, pose, [190, 25, 25])
    assert np.any(image[-1]) and np.any(image[:, 0])
    prior = pose.copy()
    for dx in [-.0023, .0015]:
        prior[:3, 3] = pose[:3, 3] + [dx, -.0004, -.0005]
        original = prior.copy()
        result = wrist_center(loc, image, k, ex, prior)
        assert result is not None and np.linalg.norm(result[:3, 3] - pose[:3, 3]) < .00025
        np.testing.assert_array_equal(result[:3, :3], prior[:3, :3])
        np.testing.assert_array_equal(prior, original)

    other = pose.copy()
    other[0, 3] += .012
    wrong = frame(loc, other, [190, 25, 25])
    assert wrist_center(loc, wrong, k, ex, pose) is None
    assert wrist_center(loc, image, k, np.eye(3, 4), pose) is None
    blank = np.zeros_like(image)
    assert wrist_center(loc, blank, k, ex, pose) is None
    policy = object.__new__(CameraStack)
    policy.locator, policy.wrist_intrinsics, policy.wrist_from_tip = loc, k, ex
    policy.rigid_tracking = True
    tip = np.eye(4)
    tip[:3, :3] = Rotation.from_euler("y", -.2).as_matrix()
    tip[:3, 3] = [.18, -.03, .12]
    held = policy._read_held({"image": {"wrist": blank}}, tip, prior)
    assert not policy._held_visible
    np.testing.assert_allclose(held, tip @ prior)
    held = policy._read_held({"image": {"wrist": image}}, tip, prior)
    assert policy._held_visible
    np.testing.assert_allclose(held[:3, :3], (tip @ prior)[:3, :3])
    assert np.linalg.norm((held - tip @ pose)[:3, 3]) < .00025

    # Rolling between the two jaws changes both the outline and its center.
    for angle in [.18, -.16]:
        slipped = pose.copy()
        slipped[:3, :3] = Rotation.from_euler("y", angle).as_matrix() @ pose[:3, :3]
        slipped[:3, 3] += [-.0004, -.0001, .003]
        rgb = frame(loc, slipped, [190, 25, 25])
        estimate = wrist_center(loc, rgb, k, ex, pose)
        assert estimate is not None
        delta = Rotation.from_matrix(estimate[:3, :3] @ slipped[:3, :3].T)
        assert delta.magnitude() < .01
        assert np.linalg.norm(estimate[:3, 3] - slipped[:3, 3]) < .00025

    # A large apparent rotation around the other axes is not a pitch slip.
    wrong = pose.copy()
    wrong[:3, :3] = Rotation.from_rotvec([.09, .18, .05]).as_matrix() @ pose[:3, :3]
    assert wrist_center(loc, frame(loc, wrong, [210, 25, 25]), k, ex, pose) is None
    assert wrist_center(loc, frame(loc, wrong, [210, 25, 25]), k, ex, pose, fine=True) is None

    # A small tilt can warp a long visible edge enough to lose translation.
    # Use it only to explain pixels. Never apply that rotation as a slip.
    for delta in ([.017, -.021, -.009], [-.022, .026, .008], [.021, -.022, -.012]):
        moved = pose.copy()
        moved[:3, :3] = Rotation.from_rotvec(delta).as_matrix() @ pose[:3, :3]
        moved[:3, 3] += [.002, .0002, .001]
        rgb = frame(loc, moved, [210, 25, 25])
        measured = wrist_center(loc, rgb, k, ex, pose, fine=True)
        assert measured is not None
        np.testing.assert_array_equal(measured[:3, :3], pose[:3, :3])
        assert np.linalg.norm((measured - moved)[:3, 3]) < .0001


def transfer():
    # The second solve is permitted only when the first one flips the wrist.
    seed = np.zeros(5)
    flip = np.r_[np.zeros(4), np.pi*.8]
    limit = np.ones(5)
    attempts = []

    def fit(residual, q, upper):
        np.testing.assert_array_equal(q, seed)
        vector = residual(q)
        np.testing.assert_allclose(vector[:3], [-.23, .03, -.090 if upper is None else -.048])
        np.testing.assert_array_equal(vector[3:], np.zeros(4))
        attempts.append(upper)
        return np.zeros(5), fit.distance

    policy = SimpleNamespace(_tip_transform=lambda q: np.eye(4), _fit=fit,
                             _solve_held_position=lambda *a, **k: (flip, .001),
                             rigid_tracking=False)

    def solve(upper):
        target = [.23, -.03, .115 if upper is None else .048]
        result = transfer_target(policy, np.eye(4), np.eye(4), target, seed, upper)
        assert target[2] == (.115 if upper is None else .048)
        return result[0][4]

    assert solve(None) == flip[4] and not attempts
    policy.rigid_tracking = True
    fit.distance = .002
    assert solve(None) == 0 and attempts[-1] is None
    assert solve(limit) == 0 and attempts[-1] is limit
    fit.distance = .007
    assert solve(limit) == flip[4]
    fit.distance = .023
    assert solve(None) == flip[4]
    flip[4] = np.pi / 2
    assert solve(None) == flip[4] and len(attempts) == 4

    radial = np.array([1., 0.])
    np.testing.assert_array_equal(seating_shift(np.zeros(2), radial, .001), [0., 0.])
    np.testing.assert_array_equal(seating_shift(np.array([-.08, 0]), radial, .001), [0., 0.])
    for outward in (.001, .02, .12, .5):
        shift = seating_shift(np.array([outward, 0]), radial, .001)
        assert shift[1] == 0 and 0 < shift[0] <= .002
    np.testing.assert_allclose(seating_shift(np.array([-.5, 0]), radial, .001), [-.002, 0.])


def contact():
    free = [0., .0002, .00025, .0003]
    assert temporary_resistance(3, .00075, .00053, free)
    assert not temporary_resistance(0, .00075, .00053, free)
    assert not temporary_resistance(3, .00075, .00071, free)
    assert not temporary_resistance(3, .00110, .00053, free)

    k = np.array([[612., 0., 320.], [0., 612., 240.], [0., 0., 1.]])
    ex = np.array([[1., 0, 0, -.21], [0, -1., 0, .03], [0, 0, -1., .12]])
    loc = FrontCubeLocator(k, ex)
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("z", -.21).as_matrix()
    pose[:3, 3] = [.215, .025, .015]
    frame_rgb = frame(loc, pose, [25, 200, 30])
    actual = pose[:2, 3]
    goal = actual + [.0018, -.0011]
    observed = rotated_support(loc, frame_rgb, k, ex, goal)
    np.testing.assert_allclose(observed, actual, atol=.0002)
    bad = goal + [.007, 0.]
    np.testing.assert_array_equal(rotated_support(loc, frame_rgb, k, ex, bad), bad)
    for missing in (np.zeros_like(frame_rgb), frame_rgb.copy()):
        missing[:, 300:] = 0
        np.testing.assert_array_equal(rotated_support(loc, missing, k, ex, goal), goal)

    # A correction outside IK reach must leave the original goal intact.
    policy = object.__new__(CameraStack)
    policy.locator, policy.wrist_intrinsics, policy.wrist_from_tip = loc, k, ex
    policy.rigid_tracking = policy.cross_view_calibration = policy._held_visible = True
    policy._tip = lambda *_: np.eye(4)
    reading = {"image": {"wrist": frame_rgb}, "state": {"right_arm": np.ones(6)}}
    # The center of the held red block is independent of the green image.
    red = pose.copy()
    red[0, 3] -= .004
    policy._read_held = lambda *_: red
    for flipped, visible, feasible, attempts in (
        (False, True, True, 1), (True, False, True, 1),
        (True, True, True, 1), (True, True, False, 2),
    ):
        policy._held_visible = visible
        axis = np.array([-1., 0.] if flipped else [1., 0.])
        targets = []

        def solve(proposed, height, angles):
            targets.append(proposed.copy())
            return angles, .002 if not feasible and len(targets) == 1 else 0.

        reference = np.eye(4)
        policy._vertical_target = solve
        path = policy._align_for_seat(lambda: reading, reference, np.zeros(5),
                                      np.eye(4), goal, False, axis)
        assert [step.phase for step in path] == ["align_above"]
        assert len(targets) == attempts
        expected = goal + (observed-goal)/3 if flipped and visible and feasible else goal
        np.testing.assert_allclose(policy.last_alignment["goal"], expected)
        if not flipped:
            original = reference.copy()
        if attempts == 2:
            np.testing.assert_allclose(reference, original)


if __name__ == "__main__":
    support()
    pickup()
    occluded()
    tracking()
    transfer()
    contact()
    print("Passed support, compression, occlusion, pickup, clipped wrist, slip, transfer, contact and IK fallback.")
