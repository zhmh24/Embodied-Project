"""Offline invariants for Stack geometry recovery. Does not open a device."""
from collections import deque
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from stack_v2_policy import DummyPolicy, DummyPolicyConfig
from track1.stack_mount import nominal_wrist, stack_urdf
from track1.stack_recovery import RecoveryStack, nearby_center
from track1.real_front import profile
from track1.stack_v2 import ConsoleStack
from worklog.robust.run import Encoders


def fixture():
    ctrl = RecoveryStack.__new__(RecoveryStack)
    ctrl.samples = deque(maxlen=300)
    ctrl.phase = "close"
    ctrl.clock = 0
    ctrl.profile = {"band": [30., 32.], "close": 20., "width": 31.}
    ctrl.held_ticks = 0
    ctrl.grip_evidence = ctrl.active_view = ctrl.seat_confirmation = True
    ctrl.pickup_xy = [.2, .02]
    ctrl.pickup_yaw = 0.
    ctrl.width_anchor = ctrl.grip_offset = None
    ctrl.recovery_log = []
    ctrl.reading = {}

    def tip(q):
        pose = np.eye(4)
        pose[:3, 3] = [.18, .02, .028 + q[0]]
        return pose
    ctrl._tip_transform = tip
    return ctrl


def add(ctrl, value=0., width=32.7, phase="close", target=0.):
    ctrl._sent_arm_rad = np.array([target, 0, 0, 0, 0])
    q = np.array([target+value, 0, 0, 0, 0, width])
    ctrl.record_width(width)
    ctrl.record_state(q, phase)
    return q


class Checks(unittest.TestCase):
    def test_normal_grip_does_not_require_extra_image(self):
        c = fixture()
        for _ in range(6):
            q = add(c, width=31.)
        c.reading = None
        self.assertTrue(c._has_grip(q))
        self.assertFalse(c.recovery_log)

    def test_no_evidence_no_trial(self):
        c = fixture()
        for _ in range(6):
            q = add(c)
        c._held_evidence = lambda prior: None
        self.assertFalse(c._has_grip(q))
        self.assertIsNone(c.width_anchor)

    def test_uncertain_jaw_rejected(self):
        for widths in ([32.5]*5, [32.5]*5+[33.2], [20.1]*6, [34.]*6):
            c = fixture()
            c._held_evidence = lambda prior: prior
            for width in widths:
                q = add(c, width=width)
            self.assertFalse(c._has_grip(q))

    def test_trial_lift_checks_before_transport(self):
        c = fixture()
        for _ in range(6):
            q = add(c)
        c._held_evidence = lambda prior: prior
        self.assertTrue(c._has_grip(q))
        c._held_evidence = lambda prior: None
        moves = [SimpleNamespace(number=i) for i in range(8)]
        it = c._checked_lift(lambda: {}, moves, np.eye(4))
        self.assertEqual([next(it), next(it)], moves[:2])
        with self.assertRaises(StopIteration) as done:
            next(it)
        self.assertFalse(done.exception.value)

    def test_disabled_recovery_keeps_old_checks(self):
        c = fixture()
        c.grip_evidence = c.seat_confirmation = False
        for _ in range(6):
            q = add(c)
        c._held_evidence = lambda prior: prior
        self.assertFalse(c._has_grip(q))
        self.assertTrue(c._confirm_support(q[:5], 0, 0., .001))

    def test_static_load_required_after_transient(self):
        for offsets,expected in (([0.]*6, False), ([0.]*5+[.004], False),
                                 ([.0009]*6, True), ([.0009]*3+[0.]*3, False)):
            c = fixture()
            for _ in range(6):
                add(c, -.0003, phase="align_above")
            for err in offsets:
                add(c, -.0003+err, phase="settle", target=-.008)
            self.assertEqual(c._confirm_support(None, 0, -.0003, .001), expected)

    def test_different_targets_cannot_confirm(self):
        c = fixture()
        for i in range(6):
            add(c, .001, phase="settle", target=-.001*i)
        self.assertFalse(c._confirm_support(None, 0, 0., .001))

    def test_empty_view_cannot_locate(self):
        with patch("track1.stack_recovery._edges", return_value=None):
            self.assertIsNone(nearby_center(None, None, None, None, None, 0))

    def test_two_consistent_height_views_required(self):
        c = fixture()
        c.auto_height = True
        for first, second, expected in [
            (None, 4., 0.), (3., -3., 0.), (0., .2, 0.),
            (3., 3.1, -.00305), (-5., -5., .005), (7., 7., 0.)
        ]:
            c.base_z = 0.
            def sample(mm, z):
                return None if mm is None else (np.array([0., 0., mm]), z)
            def path(*args):
                yield SimpleNamespace(phase="approach")
                yield SimpleNamespace(phase="descend")
                yield SimpleNamespace(phase="close")
            with patch.object(ConsoleStack, "_guarded_pickup", side_effect=path), \
                    patch.object(c, "_height_sample", side_effect=[
                        sample(first, .08), sample(second, .068)]):
                phases = [w.phase for w in c._height_pickup(lambda: {}, None, 0.)]
            self.assertAlmostEqual(c.base_z, expected)
            self.assertEqual(phases.count("approach"), 2 if expected else 1)
            if first == 7.:
                self.assertNotIn("close", phases)

    def test_wide_alignment_requires_all_stripes(self):
        from track1.table_alignment import align_table
        from track1.front_cube import FrontCubeLocator
        k = np.array([[400., 0, 320.], [0, 400., 240.], [0., 0., 1.]])
        pose = np.array([[0., 1., 0., -.18], [1., 0., 0., -.23], [0., 0., -1., .4]])
        loc = FrontCubeLocator(k, pose)
        image = np.full((480, 640, 3), 212, np.uint8)
        for row in (151, 333):
            image[row-9:row+9] = 38
        for col in (232, 406):
            image[:, col-9:col+9] = 38
        moved = np.roll(image, 15, axis=0)
        with self.assertRaises(ValueError):
            align_table(loc, moved)
        self.assertTrue(align_table(loc, moved, wide=True)[1]["applied"])
        moved[:, 210:255] = 212
        with self.assertRaises(ValueError):
            align_table(loc, moved, wide=True)

    def test_geometry_defaults_and_reset(self):
        from track1.stack_selfcal import SelfCalStack
        cfg = dict(profile("stack"), stack_mode="geometry", rigid_tracking=True, cross_view=True,
                   auto_table=True, visual_feedback=True, recorded_view="stack", offline_only=True,
                   wrist_K=[[514.68,0,320],[0,514.68,240],[0,0,1]],
                   wrist_from_tip=nominal_wrist(stack_urdf()).tolist())
        policy = DummyPolicy(DummyPolicyConfig())
        bus = Encoders("stack")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"offline.json"
            def load():
                path.write_text(json.dumps(cfg))
                policy.reset()
                policy.enable_normalized()
                with patch.dict(os.environ, {"STACK_V2_CALIBRATION": str(path)}):
                    policy.set_normalized_scales(bus.scales)
            load()
            ctrl = policy.controller
            self.assertIs(type(ctrl), SelfCalStack)
            self.assertTrue(ctrl.active_view and ctrl.grip_evidence and ctrl.seat_confirmation)
            self.assertFalse(ctrl.auto_height)
            self.assertTrue(ctrl.front_fit and ctrl.multi_view and ctrl.table_height)
            ctrl.base_z = .004
            load()
            self.assertEqual(policy.controller.base_z, 0.)
            cfg["geometry_recovery"] = {}
            load()
            self.assertFalse(policy.controller.active_view or policy.controller.grip_evidence
                             or policy.controller.seat_confirmation)
            cfg.pop("geometry_recovery")
            cfg["cross_view"] = False
            load()
            self.assertIs(type(policy.controller), ConsoleStack)
            cfg["cross_view"] = True
            cfg["geometry_recovery"] = {"active_view": True, "grip_evidence": True,
                                        "seat_confirmation": True}
            load()
            self.assertIs(type(policy.controller), SelfCalStack)
            policy.controller.width_anchor = 32.7
            load()
            self.assertIsNone(policy.controller.width_anchor)
            self.assertFalse(policy.controller.placement_feedback)
            cfg["geometry_recovery"]["active_view"] = 1
            with self.assertRaises(ValueError):
                load()
            cfg["geometry_recovery"] = {}
            cfg["stack_mode"] = "fusion"
            with self.assertRaises(ValueError):
                load()


if __name__ == "__main__":
    unittest.main()
