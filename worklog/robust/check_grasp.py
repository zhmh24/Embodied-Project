import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from track1.front_policy import CameraStack
from worklog.robust.run import grasp_metrics


class GraspTests(unittest.TestCase):
    def test_no_support_no_transfer(self):
        q = np.zeros(6)
        def transform(a):
            t = np.eye(4)
            t[2, 3] = .085+a[0]
            return t
        p = SimpleNamespace(_tip_transform=transform, _has_grip=lambda q: True,
                            _vertical_target=lambda ref, dz, seed: (np.r_[dz, np.zeros(4)], 0))
        obs = lambda: {"state":{"right_arm": q}}
        path = CameraStack._raise_and_hold(p, obs, q, transform(q), np.eye(4), None)
        phases = []
        for wp in path:
            q[:] = wp.target
            phases.append(wp.phase)
        self.assertEqual(phases, ["lift"]*5+["hold_red"])

    def test_no_credit_for_drop_or_contact(self):
        start = [[.20,0,.015],[.28,0,.015]]
        data = dict(start=start, centers=[[10,[.20,0,.08]], [40,[.23,0,.08]]], contact=False)
        def score():
            return grasp_metrics(data, [[10, "hold_red"]], "hold_red")
        self.assertTrue(score()["toward"])
        data["contact"] = True
        self.assertFalse(score()["red_held"])
        data["contact"] = False
        data["centers"][-1][1][2] = .015
        self.assertFalse(score()["red_held"])
