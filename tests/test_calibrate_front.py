import copy
import unittest

import cv2
import numpy as np

from track1.calibrate_front import calibrate


class FrontCalibrationTest(unittest.TestCase):
    def setUp(self):
        # Synthetic fixed camera pointing down; neither the pose nor these
        # landmarks come from the course rig.
        k = np.array([[550., 0., 319.], [0., 564., 241.], [0., 0., 1.]])
        d = np.array([-.21, .09, .001, -.002, .01])
        rotation = cv2.Rodrigues(np.array([3.02, .1, -.15]))[0]
        t = -rotation @ np.array([.26, .16, .66])
        self.extrinsic = np.column_stack([rotation, t])
        points = np.array([
            [.15, -.02, 0], [.30, -.02, 0], [.30, .32, 0], [.15, .32, 0],
            [.20, .06, 0], [.27, .19, 0], [.23, .07, .04], [.31, .23, .02], [.17, .28, 0],
        ])
        uv = cv2.projectPoints(points, rotation, t, k, d)[0].reshape(-1, 2)
        rows = np.column_stack([points, uv]).tolist()
        self.data = {"image_size": [640, 480], "intrinsics": k.tolist(), "distortion": d.tolist(),
                     "fit": rows[:6], "check": rows[6:]}

    def test_recovers_camera_from_planar_marks_and_checks_above_surface(self):
        camera, errors = calibrate(self.data, .001)
        np.testing.assert_allclose(camera["world_to_camera"], self.extrinsic, atol=1e-6)
        self.assertLess(max(errors["check"]), .001)

    def test_bad_held_out_click_fails(self):
        self.data["check"][1][3] += 8
        with self.assertRaisesRegex(ValueError, "check row 2 error"):
            calibrate(self.data, 2.)

    def test_landmark_reused_across_splits_fails(self):
        self.data["check"][1] = copy.deepcopy(self.data["fit"][1])
        with self.assertRaisesRegex(ValueError, "only once"):
            calibrate(self.data, 2.)

    def test_wrist_mount_across_poses(self):
        k, d = np.array(self.data["intrinsics"]), np.array(self.data["distortion"])
        wrist_from_tip = np.eye(4)
        wrist_from_tip[:3, :3] = cv2.Rodrigues(np.array([.05, .08, -.03]))[0]
        wrist_from_tip[:3, 3] = [.04, -.03, .015]
        marks = np.array([[.2, .12, 0], [.26, .12, 0], [.26, .18, 0], [.2, .18, 0]])
        views = []
        for i in range(3):
            tip = np.eye(4)
            tip[:3, :3] = cv2.Rodrigues(np.array([3.06, .15 * i, -.01 * i]))[0]
            tip[:3, 3] = [.23 + .01 * i, .15, .29 + .015 * i]
            wrist_from_world = wrist_from_tip @ np.linalg.inv(tip)
            uv = cv2.projectPoints(marks, wrist_from_world[:3, :3], wrist_from_world[:3, 3],
                                   k, d)[0].reshape(-1, 2)
            views.append({"world_from_tip": tip.tolist(),
                          "points": np.column_stack([marks, uv]).tolist()})
        self.data.update(fit=views[:2], check=views[2:])
        camera, errors = calibrate(self.data, .001, "wrist")
        np.testing.assert_allclose(camera["wrist_from_tip"], wrist_from_tip[:3], atol=1e-6)
        self.assertLess(max(errors["check"]), .001)
        self.data["check"] = views[:1]
        with self.assertRaisesRegex(ValueError, "tip pose held out"):
            calibrate(self.data, .001, "wrist")


if __name__ == "__main__":
    unittest.main()
