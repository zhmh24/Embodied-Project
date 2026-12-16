"""Offline regression checks. Run with python -B worklog/stack-feedback/check.py.

For the optional V2 check put the course console and track1_details next to
the repository, or set STACK_V2_CONSOLE (package root) and STACK_V2_URDF.
All camera frames and calibration values are synthetic, held in memory.
"""
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from track1 import stack_feedback as feedback
from track1.arm_spec import COURSE_URDF
from track1.feedback_policy import CameraStack, FrontCubeLocator
from track1.scripted_lift import Waypoint

CONSOLE = Path(os.getenv("STACK_V2_CONSOLE", ROOT.parent / "track1_robot_console_v2"))
SCRIPTS = CONSOLE / "robot_console/scripts"
URDF = Path(os.getenv("STACK_V2_URDF", COURSE_URDF if COURSE_URDF.is_file()
                      else ROOT.parent / "track1_details/track1_reference_scripts/assets/SO101/so101.urdf"))
K = np.array([[500., 0, 320], [0, 500., 240], [0, 0, 1]])
DOWN = np.diag([1., -1., -1.])
BLANK = np.zeros((480, 640, 3), np.uint8)


def square(u=320, v=240):
    # A 30 mm top face, 250 mm below the camera, spans exactly 60 pixels.
    frame = BLANK.copy()
    frame[v-30:v+30, u-30:u+30, 0] = 220
    return frame


def reading(x, shift=0):
    wrist = square(320 - round(2000*x) + shift)
    return dict(state=dict(right_arm=np.array([x, 0, 0, 0, 0, .60])),
                image=dict(wrist=wrist, front=square()))


class Fixture(CameraStack):
    """Linear synthetic FK and known waypoints, real RGB fit and descent gates."""
    def __init__(self):
        self.locator = FrontCubeLocator(K, np.column_stack([DOWN, [0, 0, .28]]))
        self.wrist_intrinsics = K
        self.wrist_from_tip = np.eye(3, 4)
        self.visual_feedback = True
        self.height = .28
        self.replan_dx = .005

    def _nominal_tip(self, angles):
        tip = np.eye(4)
        tip[:3, :3] = DOWN
        tip[:3, 3] = [angles[0], 0, self.height]
        return tip

    def _plan_pickup(self, xy, yaw):
        x = .010 + (self.replan_dx if self._feedback_transform is not None else 0.)
        q = np.array([x, 0, 0, 0, 0])
        pickup = (Waypoint("approach", np.r_[-q, .60], 50),
                  Waypoint("descend", np.r_[q, .60], 35),
                  Waypoint("close", np.r_[q, 0.], 26))
        return pickup, [Waypoint("lift", np.r_[q, 0.], 4)] * 8

    def _stack_phases(self, observe):
        yield from self._guarded_pickup(observe, np.zeros(2))


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.p = Fixture()
        self.a, self.b = reading(-.010, 4), reading(.010, 4)

    def collect(self, frames, status):
        steps = list(self.p.phases(iter(frames).__next__))
        self.assertEqual(self.p.feedback_log[-1]["status"], status)
        self.assertIsNone(self.p._feedback_transform)
        if status not in ("aligned", "verified"):
            self.assertTrue(all(w.target[5] == .60 for w in steps))
        return steps

    def test_real_fit_and_replanned_descent(self):
        for shift in (4, -12):
            with self.subTest(shift=shift):
                first, second, check = [reading(x, shift) for x in (-.010, .010, .015)]
                steps = self.collect([first, second] + [check]*5, "verified")
                entry, = self.p.feedback_log
                self.assertGreater(entry["before_px"], 3)
                self.assertLess(max(entry["fit_px"], entry["verify_px"]), .5)
                self.assertTrue(np.all(np.abs(entry["correction"]) <= feedback._LIMITS))
                self.assertEqual([w.phase for w in steps], ["approach", "descend",
                                 "visual_correct", "descend", "descend", "descend", "close"])
                self.assertTrue(all(w.target[0] == .015 for w in steps[2:]))
                self.assertEqual(steps[2].target[5], .60)

    def test_disagreement_after_descent_refreshes_pair_only_once(self):
        nominal = [reading(-.010), reading(.010), reading(.010)]
        jump = reading(.010, 12)
        recovery = [reading(-.010, 12), jump, reading(.015, 12)]
        steps = self.collect(nominal + [jump, jump] + recovery + [recovery[-1]]*4, "verified")
        phases = [w.phase for w in steps]
        self.assertEqual(phases.count("visual_reacquire"), 1)
        self.assertEqual(phases[-1], "close")
        self.assertEqual([e["status"] for e in self.p.feedback_log], ["aligned", "verified"])
        # A second jump cannot grant a third attempt.
        steps = self.collect(nominal + [jump, jump] + recovery + [reading(.015, -12)], "verified")
        self.assertEqual(steps[-1].phase, "pickup_clear")
        self.assertTrue(all(w.target[5] == .60 for w in steps))

    def test_aligned_and_disabled(self):
        b = reading(.010)
        steps = self.collect([reading(-.010)] + [b]*5, "aligned")
        self.p.visual_feedback = False
        with patch.object(feedback, "sample", side_effect=AssertionError("feedback disabled")):
            baseline = list(self.p.phases(lambda: b))
        self.assertEqual(self.p.feedback_log, [])
        self.assertEqual([w.phase for w in baseline], ["approach"] + ["descend"]*4 + ["close"])
        np.testing.assert_array_equal([w.target for w in steps], [w.target for w in baseline])

    def test_missing_bad_or_stale_pair(self):
        bad = reading(.010)
        bad["state"]["right_arm"][1] = np.nan
        stale = dict(self.b, image=self.a["image"])
        for frame in [None, {}, dict(image=self.b["image"]), dict(state=self.b["state"]),
                      dict(self.b, image=dict(wrist=BLANK)), bad, stale, reading(-.009)]:
            self.assertEqual(len(self.collect([self.a, frame], "no_pair")), 2)
        self.collect([None, self.b], "no_pair")

    def test_failed_remeasurement_stays_open(self):
        for check in [None, self.b, self.a]:
            steps = self.collect([self.a, self.b, check], "lost")
            self.assertEqual(steps[-1].phase, "visual_correct")

    def test_no_third_correction_on_inconsistent_views(self):
        steps = self.collect([self.a, self.b, reading(.015, 7), reading(.015, 13)],
                             "not_converged")
        self.assertEqual([w.phase for w in steps], ["approach", "descend"] + ["visual_correct"]*2)
        self.assertEqual([e["status"] for e in self.p.feedback_log], ["not_converged"]*2)

    def test_rejection_guards(self):
        for status, height, dx, cost in [("invalid_fit", .28, 0., np.nan),
                                        ("unreliable", .28, 0., 3.),
                                        ("low_clearance", .039, 0., .1),
                                        ("step_limit", .28, .19, .1)]:
            self.p.height, self.p.replan_dx = height, dx
            with patch.object(feedback, "fit", return_value=(np.zeros(8), 4., cost)):
                self.assertEqual(len(self.collect([self.a, self.b], status)), 2)

    def test_interrupted_episode(self):
        initial = self.p.locator
        plan = self.p.phases(iter([self.a, self.b]).__next__)
        self.assertEqual([next(plan).phase for _ in range(3)][-1], "visual_correct")
        self.assertIsNotNone(self.p._feedback_transform)
        self.p.locator = None
        plan.close()
        self.assertIsNone(self.p._feedback_transform)
        self.assertIs(self.p.locator, initial)
        self.collect([None, None], "no_pair")
        self.assertEqual(self.p.feedback_log, [{"status": "no_pair"}])

    @unittest.skipUnless((SCRIPTS / "policy_adapter.py").is_file() and URDF.is_file(),
                         "Course V2 console and SO101 URDF required")
    def test_v2_normalized_adapter(self):
        sys.path.insert(0, str(SCRIPTS))
        from policy_adapter import PolicyFileAdapter
        from joint_units import normalized_to_degrees
        adapter = PolicyFileAdapter(ROOT / "stack_v2_policy.py")
        scale = np.r_[np.array([2558, 2318, 2227, 2380, 4095]) * (360/4095/200), 1.]
        cfg = dict(front_K=K.tolist(), wrist_K=K.tolist(),
                   front_from_base=np.column_stack([DOWN, [-.22, 0, .28]]).tolist())
        path = ROOT / "synthetic-in-memory.json"
        read = Path.read_text

        def configure(normalized):
            adapter.reset("stack", normalized=normalized)
            with patch.dict(os.environ, STACK_V2_CALIBRATION=str(path), STACK_V2_URDF=str(URDF)), \
                    patch.object(Path, "read_text", lambda p: json.dumps(cfg) if p == path else read(p)):
                adapter.set_normalized_scales({"right_arm": scale})
            return adapter.policy

        native = np.array([10., -43., 22., -11., 14., 42.])
        obs = dict(task=dict(prompt="stack the red cube on the green cube"),
                   state=dict(right_arm=native), images=dict(front=square(280, 320), wrist=BLANK))
        configure(False)
        with self.assertRaises(RuntimeError):
            adapter.get_action(obs)
        self.assertFalse(configure(True).controller.visual_feedback)
        cfg["visual_feedback"] = True
        p = configure(True)
        self.assertTrue(p.controller.visual_feedback)
        for _ in range(80):
            target = adapter.get_action(obs)
            self.assertTrue(np.isfinite(target).all())
            if p.finished:
                break
        self.assertTrue(p.finished)
        self.assertEqual(p.phase, "descend")
        self.assertEqual(p.controller.feedback_log, [{"status": "no_pair"}])
        degrees = normalized_to_degrees(native, scale)
        np.testing.assert_allclose(p.hold[:5], np.deg2rad(degrees[:5].astype(float)))
        self.assertAlmostEqual(p.hold[5], p.controller.profile["approach"])
        self.assertEqual(p.joints[5], native[5])
        cfg["cross_view"] = True
        with self.assertRaisesRegex(ValueError, "visual_feedback"):
            configure(True)
        cfg.update(cross_view=False, visual_feedback=False, async_feedback=True)
        with self.assertRaisesRegex(ValueError, "async_feedback"):
            configure(True)
        cfg.update(visual_feedback=True)
        for changed in (False, True):
            p = configure(True)
            try:
                for _ in range(50):
                    previous = adapter.get_action(obs)
                self.assertEqual(p.remaining, 0)
                # Hold a job in the queue to ensure no scheduling race in the test.
                from threading import Event
                gate = Event()
                p.worker.submit(gate.wait, 2.)
                try:
                    np.testing.assert_array_equal(adapter.get_action(obs), previous)
                    job = p.pending
                    np.testing.assert_array_equal(adapter.get_action(obs), previous)
                    self.assertIs(job, p.pending)
                    self.assertFalse(np.shares_memory(p.images["wrist"], BLANK))
                finally:
                    gate.set()
                job.result(timeout=5.)
                latest = native.copy()
                if changed:
                    latest[0] += 6.
                else:
                    p.started -= 1.
                adapter.get_action(dict(obs, state=dict(right_arm=latest)))
                self.assertTrue(p.finished)
                self.assertEqual(p.controller.feedback_log[-1]["status"], "stale_plan")
            finally:
                p.reset()
            self.assertIsNone(p.worker)
        self.assertNotIn("sapien", sys.modules)


if __name__ == "__main__":
    unittest.main(verbosity=2)
