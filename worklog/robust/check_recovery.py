"""Offline invariants for opt-in Stack geometry recovery. Does not open a device."""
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

    def test_opt_in_and_reset(self):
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
            self.assertIs(type(policy.controller), ConsoleStack)
            cfg["geometry_recovery"] = {"active_view": True, "grip_evidence": True,
                                        "seat_confirmation": True}
            load()
            self.assertIs(type(policy.controller), RecoveryStack)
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
