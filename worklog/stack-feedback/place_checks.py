"""Offline Stack placement checks. Run python -B worklog/stack-feedback/place_checks.py.

Synthetic frames exercise both silhouette fits. A separate linear arm fixture
keeps the real placement controller and contact detector, with repeatable
measurements for each failure case. No simulator or hardware is needed.
"""
import sys
import unittest
from unittest.mock import patch
from itertools import product

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from check import BLANK, K, URDF
from track1 import stack_place
from track1.feedback_policy import CameraStack, FrontCubeLocator

GOAL = np.array([.22, 0.])
VIEW = Rotation.from_euler('x', 135, degrees=True).as_matrix()
EXTRINSICS = np.column_stack([VIEW, [-.22, 0., .38]])


def frame(x, y, z):
    """Draw two opaque 30 mm cubes with a shared pinhole camera."""
    image = BLANK.copy()
    vertices = np.array(list(product((-.015, .015), repeat=3)))
    for centre, yaw, colour in [([*GOAL, .015], -.15, [0, 220, 0]),
                                ([x, y, z], .16, [220, 0, 0])]:
        xyz = Rotation.from_euler('z', yaw).apply(vertices) + centre
        camera = xyz @ VIEW.T + EXTRINSICS[:, 3]
        uv = camera[:, :2] * 500 / camera[:, 2:] + [320, 240]
        u, v = np.floor(uv.min(axis=0)).astype(int)
        end_u, end_v = np.ceil(uv.max(axis=0)).astype(int)
        rows, cols = np.mgrid[v:end_v, u:end_u]
        inside = np.ones_like(rows, dtype=bool)
        for a, b, c in ConvexHull(uv).equations:
            inside &= a*(cols + .5) + b*(rows + .5) + c <= 0.
        image[rows[inside], cols[inside]] = colour
    return image


class SilhouetteTests(unittest.TestCase):
    def setUp(self):
        self.locator = FrontCubeLocator(K, EXTRINSICS)

    def test_oblique_view_with_partial_green_occlusion(self):
        for supported, z in [(False, .056), (True, .045)]:
            with self.subTest(supported=supported):
                centre = [.226, .002, z]
                image = frame(*centre)
                green = stack_place.locate_green(self.locator, image, GOAL + [.001, -.001])
                red = stack_place.locate_red(self.locator, image, np.r_[GOAL, z],
                                             np.eye(3), supported)
                self.assertIsNotNone(green)
                self.assertIsNotNone(red)
                np.testing.assert_allclose(green, GOAL, atol=.0008)
                np.testing.assert_allclose(red[0], centre, atol=.001)

    def test_ambiguous_depth_with_yaw_error(self):
        for supported, z in ((False, .056), (True, .045)):
            centre = np.r_[GOAL, z]
            red = stack_place.locate_red(self.locator, frame(*centre), centre.copy(),
                                         np.eye(3), supported)
            self.assertIsNotNone(red)
            self.assertLess(np.linalg.norm(red[0][:2] - GOAL), .002)

    def test_absent_or_tiny_silhouettes(self):
        tiny = BLANK.copy()
        tiny[200:206, 300:306, 0] = 220
        tiny[260:266, 300:306, 1] = 220
        for image in [BLANK, tiny]:
            self.assertIsNone(stack_place.locate_green(self.locator, image, GOAL))
            self.assertIsNone(stack_place.locate_red(self.locator, image, np.r_[GOAL, .045],
                                                     np.eye(3), True))


class LinearArm(CameraStack):
    """First three joint coordinates encode the measured Cartesian tip."""
    release_drift = (0., 0., 0.)

    def __init__(self):
        self.locator = FrontCubeLocator(K, EXTRINSICS)
        self.last_alignment = {"rot": np.eye(3)}
        self.placement_log = []

    def _tip_transform(self, angles):
        tip = np.eye(4)
        tip[:3, 3] = angles[:3]
        return tip

    def _vertical_target(self, reference, height, seed):
        q = seed.copy()
        q[:3] = reference[:3, 3] + [0., 0., height]
        return q, 0.


class PlacementTests(unittest.TestCase):
    def drive(self, *, support=True, retry_support=True, lose_at=None, stuck=False,
              confirm_shift=0., retry_visible=True, slip=.006, stuck_lift=False):
        arm = LinearArm()
        q = np.r_[GOAL, .056, 0., 0.]
        reference = arm._tip_transform(q)
        reference[2, 3] = .048
        self.steps = []
        self.phases = []
        self.log = arm.placement_log

        def observe():
            grip = 0. if lose_at in self.phases else .22
            return dict(state=dict(right_arm=np.r_[q, grip]), image=dict(front=BLANK))

        def red(locator, image, centre, attitude, supported):
            # The cube slips on first contact. It follows the arm during
            # correction unless the measurement is deliberately held fixed.
            pos = np.array(centre)
            if supported:
                if "place_correct" in self.phases and not retry_visible:
                    return None
                pos[0] = (GOAL[0] if stuck else q[0]) + slip
                if self.phases[-1] == "place_confirm":
                    pos[0] += confirm_shift
            return pos, attitude, .1

        alignment = (reference, q, arm._tip_transform(q))
        plan = stack_place.place(arm, observe, alignment, GOAL)
        with patch.object(stack_place, "locate_green", return_value=GOAL.copy()), \
                patch.object(stack_place, "locate_red", side_effect=red):
            for _ in range(100):
                try:
                    waypoint = next(plan)
                except StopIteration as done:
                    # CameraStack opens the gripper only for a returned pose.
                    return done.value
                self.steps.append(waypoint)
                self.phases.append(waypoint.phase)
                self.assertEqual(waypoint.target[5], 0.)
                q = waypoint.target[:5].copy()
                if support and ("place_correct" not in self.phases or retry_support):
                    q[2] = max(q[2], .045)
                if stuck_lift and waypoint.phase == "place_lift":
                    q[2] = .045
        self.fail("Placement did not terminate")

    def test_lift_before_translation_and_recheck_before_release(self):
        result = self.drive()
        self.assertIsNotNone(result)
        confirm = self.phases.index("place_confirm")
        correct = self.phases.index("place_correct")
        self.assertIn("settle", self.phases[:confirm])
        lifted = self.steps[confirm + 1:correct]
        self.assertTrue(lifted)
        for step in lifted:
            np.testing.assert_allclose(step.target[:2], GOAL)
            self.assertEqual(step.phase, "place_lift")
        self.assertGreater(lifted[-1].target[2], .05)
        self.assertLess(self.steps[correct].target[0], GOAL[0])
        self.assertIn("seat", self.phases[correct + 1:])
        checks = [event for event in self.log if event["stage"] == "supported"]
        self.assertEqual(len(checks), 2)
        self.assertLess(np.linalg.norm(checks[-1]["error_mm"]), 3.)

    def test_unverified_placement_never_permits_release(self):
        for failure in [dict(support=False), dict(retry_support=False), dict(stuck=True),
                        dict(retry_visible=False), dict(stuck_lift=True), dict(confirm_shift=.005)]:
            with self.subTest(**failure):
                self.assertIsNone(self.drive(**failure))
                if "confirm_shift" in failure or "stuck_lift" in failure:
                    self.assertNotIn("place_correct", self.phases)
                if "retry_support" in failure or "retry_visible" in failure:
                    self.assertIn("place_correct", self.phases)

    def test_grip_loss_stops_motion(self):
        for phase in ("seat", "settle", "place_confirm", "place_lift", "place_correct"):
            with self.subTest(phase=phase):
                self.assertIsNone(self.drive(lose_at=phase))
                self.assertEqual(self.phases[-1], phase)
                self.assertEqual(self.phases.count(phase), 1)

    def test_aligned_contact_needs_no_retry(self):
        self.assertIsNotNone(self.drive(slip=0.))
        self.assertIn("settle", self.phases)
        self.assertNotIn("place_correct", self.phases)

    @unittest.skipUnless(URDF.is_file(), "Course SO101 URDF required")
    def test_v2_placement_is_opt_in(self):
        from track1.feedback_v2 import ConsoleStack
        cfg = dict(front_K=K, wrist_K=K, front_from_base=EXTRINSICS)
        scale = np.r_[np.array([2558, 2318, 2227, 2380, 4095]) * (360/4095/200), 1.]
        limits = np.tile([-180., 180.], (6, 1))
        for option, enabled in [({}, False), ({"placement_feedback": True}, True),
                                ({"placement_feedback": False}, False)]:
            controller = ConsoleStack(URDF, {**cfg, **option}, scale, limits)
            self.assertIs(controller.placement_feedback, enabled)
            self.assertFalse(controller.visual_feedback)
        self.assertNotIn("sapien", sys.modules)


if __name__ == "__main__":
    unittest.main(verbosity=2)
