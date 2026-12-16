import unittest

import numpy as np

from track1.calibrate_arm import calibrate


class ArmCalibrationTest(unittest.TestCase):
    def setUp(self):
        self.zero = np.array([-3, 8, 1, -5, 10])
        self.sign = np.array([1, -1, -1, 1, -1])

        def pose(degrees, jaw):
            q = np.r_[np.deg2rad(degrees), jaw]
            native = np.r_[self.zero + self.sign * degrees, 5 + 85 * jaw]
            return {"console": native.tolist(), "model_rad": q.tolist()}

        self.data = {"fit": [pose(np.array([-21, -27, 13, 36, -8]), 0.),
                             pose(np.array([37, 49, -16, -24, 9]), 1.)],
                     "check": [pose(np.array([14, 12, -3, 0, 1]), .48)]}

    def test_recovers_endpoint_map(self):
        spec, errors = calibrate(self.data)
        np.testing.assert_allclose(spec["joint_sign"], self.sign)
        np.testing.assert_allclose(spec["joint_zero_deg"], self.zero)
        np.testing.assert_allclose(spec["gripper_percent"], [5, 90])
        self.assertLess(max(errors["check"]), 1e-12)

    def test_fails_bad_held_out_jaw(self):
        self.data["check"][0]["console"][5] += 10.
        with self.assertRaisesRegex(ValueError, "check gripper"):
            calibrate(self.data)

    def test_rejects_ambiguous_joint(self):
        for name in ("console", "model_rad"):
            self.data["fit"][1][name][3] = self.data["fit"][0][name][3]
        with self.assertRaisesRegex(ValueError, "wrist_flex: unable"):
            calibrate(self.data)
