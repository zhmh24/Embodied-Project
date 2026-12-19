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
