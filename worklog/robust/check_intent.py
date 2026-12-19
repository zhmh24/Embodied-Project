import unittest
import numpy as np
from track1.front_cube import recover_dim_rgb
from track1.stack_field import FrontFrame
from worklog.robust.run import intent_metrics


class IntentTests(unittest.TestCase):
    def test_exposure_does_not_invent_signal(self):
        a = np.zeros((480,640,3), np.uint8).view(FrontFrame)
        self.assertIs(recover_dim_rgb(a), a)
        a[:,320:] = [80,40,20]
        b = recover_dim_rgb(a)
        self.assertIsInstance(b, FrontFrame)
        self.assertEqual(a.max(), 80)
        self.assertEqual(b.max(), 175)
        self.assertIs(recover_dim_rgb(b), b)

    def test_sort_requires_both_directions_and_green_held(self):
        r = dict(start=[[.2,.2,.015],[.2,.15,.015]], contact=False,
                 centers=[[1,[.2,.2,.10],[.2,.15,.015]],
                          [2,[.2,.02,.015],[.2,.31,.10]]])
        self.assertTrue(intent_metrics('sort',r)['intent_met'])
        r['centers'][-1][2][2] = .015
        self.assertFalse(intent_metrics('sort',r)['intent_met'])
        r['centers'][-1][2] = [.2,.05,.10]
        self.assertFalse(intent_metrics('sort',r)['intent_met'])

    def test_lift_drop(self):
        r = dict(start=[[.2,0,.015]], contact=False,
                 centers=[[1,[.2,0,.1]],[2,[.2,0,.015]]])
        self.assertFalse(intent_metrics('lift',r)['intent_met'])


class WristHintTests(unittest.TestCase):
    def test_bounded_and_optional(self):
        from types import SimpleNamespace
        from track1.stack_field import FieldStack
        top = np.zeros(2)
        ctrl = SimpleNamespace(last_hint_frame=None, wrist_hints=0,
                               _log=lambda *a, **kw: None,
                               _wrist_xy=lambda *a: np.array([.001, 0]))
        images = {}
        def blend():
            return FieldStack._blend_hint(ctrl, {"image": images}, top, 0, top)
        self.assertIs(blend(), top)
        images["wrist"] = np.zeros((10,10,3), np.uint8)
        self.assertIs(blend(), top)
        images["wrist"][0] = 100
        np.testing.assert_allclose(blend(), [.00015, 0])
        self.assertIs(blend(), top)
        for i, x in enumerate([.003, np.nan, np.inf]):
            images["wrist"][1] = i + 1
            ctrl._wrist_xy = lambda *a: np.array([x, 0])
            self.assertIs(blend(), top)
        self.assertEqual(ctrl.wrist_hints, 1)
