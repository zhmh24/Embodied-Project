"""Deterministic policy tests. Geometry integration is covered by test_stack_station."""
from types import SimpleNamespace
import unittest

import numpy as np

from track1.stack_startup import FoldedStart


def fold_fixture(station, live=True):
    """An elbow-only path has a narrow obstacle at the second degree of travel."""
    start = np.r_[np.deg2rad([3., -90., 87., 65., 3.]), 24.]
    centers = np.array([[.206, .022], [.25, -.050]])
    fold = object.__new__(FoldedStart)
    fold.policy = SimpleNamespace(live=live, lower=np.full(5, -2.), upper=np.full(5, 2.),
                                  _tip_transform=tip)
    fold.arm = SimpleNamespace(offset=np.r_[np.zeros(5), 24.], scale=np.ones(6),
                               minimum=np.zeros(6), maximum=np.full(6, 100.))
    fold.elbow_limit = 2.
    fold.start = fold.blocked = fold.route = fold.retreat_model = None
    fold.adaptive = station
    fold.index = fold.wait = 0
    fold.near = fold.full_clearance = False

    def clearance(q, xy):
        pan, _, elbow = np.rad2deg(q[:3]-start[:3])
        gap = .007 + .0006*(elbow+2.)**2 + .0016*abs(pan)
        return np.array([.009 - .003*elbow, .001, gap])
    fold.clearance = clearance
    return fold, start, centers


def tip(q):
    t = np.eye(4)
    t[:3, 3] = [.16, 0., .025 + .21*(np.deg2rad(87.)-q[2])]
    return t


class TestUnfold(unittest.TestCase):
    def test_keep_original_when_it_passes(self):
        for station in (None, "241", "233"):
            f, q, xy = fold_fixture(station)
            f.clearance = lambda a, b: np.array([.013, .002, .020])
            self.assertTrue(f.plan(q, xy))
            self.assertEqual(f.route, "elbow")
            t = np.linspace(0., 1., 65)[::2]
            expected = np.tile(q, (33, 1))
            expected[:, 2] -= np.deg2rad(16)*t*t*(3.-2.*t)
            np.testing.assert_array_equal(f.path, expected)

    def test_station_detours_and_feedback(self):
        ref, q, xy = fold_fixture(None)
        self.assertFalse(ref.plan(q, xy))
        bends = {}
        for station in ("241", "233"):
            f, q, xy = fold_fixture(station)
            self.assertTrue(f.plan(q, xy))
            self.assertEqual(f.route, "detour")
            self.assertEqual(f.plan_report["samples"], 113)
            bends[station] = f.plan_report["bend_deg"]
            self.assertGreaterEqual(f.minimum[2], .008)
            np.testing.assert_allclose(f.path[-1]-q, [0, 0, -np.deg2rad(16.), 0, 0, 0], atol=1e-12)
            np.testing.assert_allclose(f.path[:, 5], q[5])
            for i in range(len(f.path)-1):
                np.testing.assert_array_equal(f.advance(f.path[i]), f.path[i+1])
            self.assertIsNone(f.advance(f.path[-1]))
            self.assertIsNone(f.blocked)
        self.assertNotEqual(bends["241"], bends["233"])

    def test_no_motion_if_proximity_or_limits_unverified(self):
        for station in ("241", "233"):
            for gap in ([.004, .002, .02], [.009, .0007, .02], [.009, .002, .007]):
                f, q, xy = fold_fixture(station)
                f.clearance = lambda a, b: np.array(gap)
                f.retreat_model = lambda a, b: .015
                self.assertFalse(f.plan(q, xy))
                self.assertIsNone(f.start)
            f, q, xy = fold_fixture(station)
            f.policy.lower[1] = q[1]+.01
            self.assertFalse(f.plan(q, xy))
            self.assertIsNone(f.start)

    def test_holds_on_jaw_slip_and_lag(self):
        for axis, change in ((5, 1.1), (0, .04)):
            f, q, xy = fold_fixture("241")
            self.assertTrue(f.plan(q, xy))
            q[axis] += change
            np.testing.assert_array_equal(f.advance(q), q)
            self.assertEqual(f.blocked, "fold_tracking_or_clearance")
        f, q, xy = fold_fixture("233")
        self.assertTrue(f.plan(q, xy))
        for _ in range(35):
            f.advance(q)
        self.assertEqual(f.blocked, "fold_no_progress")

    def test_offline_latch_and_live_veto(self):
        def fixture():
            f, q, xy = fold_fixture("241", live=False)
            def gap(a, b):
                return .003 + .003*np.rad2deg(q[2]-a[2])
            f.retreat_model = gap
            f.clearance = lambda a, b: np.array([.012, .002, gap(a, b)])
            self.assertTrue(f.plan(q, xy))
            self.assertTrue(f.near)
            return f, q
        f, q = fixture()
        f.policy.live = True
        np.testing.assert_array_equal(f.advance(q), q)
        self.assertEqual(f.blocked, "unverified_retreat")
        f, q = fixture()
        for i in range(f.clear_index+1):
            f.advance(f.path[i])
        self.assertTrue(f.full_clearance)
        f.clearance = lambda a, b: np.array([.012, .002, .0079])
        now = f.path[f.index]
        np.testing.assert_array_equal(f.advance(now), now)
        self.assertEqual(f.blocked, "fold_tracking_or_clearance")
