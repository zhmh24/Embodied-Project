import os
import unittest
from unittest.mock import patch

import numpy as np

from track1.stack_field import exposure_mask
from worklog.robust.rescue import Rescue


class RecoveryTests(unittest.TestCase):
    def test_front(self):
        frame = np.zeros((480,640,3), np.uint8)
        frame[100:123, 300:325] = [51, 11, 10]
        with patch.dict(os.environ, TRACK1_RESCUE="0"):
            self.assertIsNone(exposure_mask(frame, "red"))
        with patch.dict(os.environ, TRACK1_RESCUE="1"):
            self.assertEqual(exposure_mask(frame, "red").sum(), 575)
            self.assertIsNone(exposure_mask(frame, "green"))
            self.assertIsNone(exposure_mask(np.zeros_like(frame), "red"))

    def test_budget_and_sort(self):
        q = np.zeros((2,6))
        r = Rescue(q)
        self.assertIsNone(r.recover_view(q, 80, "ready", 0, "test"))
        self.assertIsNone(r.recover_view(q, 500, "left_close", 0, "test"))
        a = r.recover_view(q, 500, "ready", 0, "test")
        b = r.recover_view(q, 450, "ready", 50, "test")
        self.assertTrue(np.all(a[:,0] == 0))
        self.assertLess(a[-1,1,0]*b[-1,1,0], 0)
