"""Offline contract checks for Stack self-calibration. No device or simulator access."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from stack_v2_policy import DummyPolicy, DummyPolicyConfig
from track1.real_front import profile
from track1.stack_mount import nominal_wrist, stack_urdf
from track1.stack_recovery import RecoveryStack
from track1.stack_selfcal import SelfCalStack, View, box_points, bundle, fit_front
from track1.table_alignment import _project_lines
from worklog.robust.run import Encoders


def camera_json():
    return dict(profile("stack"), stack_mode="geometry", recorded_view="stack",
                offline_only=True, auto_table=True, rigid_tracking=True,
                cross_view=True, visual_feedback=True,
                wrist_K=[[514.68, 0, 320], [0, 514.68, 240], [0, 0, 1]],
                wrist_from_tip=nominal_wrist(stack_urdf()).tolist(),
                geometry_recovery=dict(active_view=True, grip_evidence=True, seat_confirmation=True),
                geometry_calibration=dict(front=True, multi_view=True, table_height=True))


def setup(cfg):
    adapter = DummyPolicy(DummyPolicyConfig())
    adapter.enable_normalized()
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)/"test.json"
        path.write_text(json.dumps(cfg))
        with patch.dict(os.environ, {"STACK_V2_CALIBRATION": str(path)}):
            adapter.set_normalized_scales(Encoders("stack").scales)
    return adapter.controller


def stripes(k, pose, missing=False):
    y, x = np.indices((480,640)) + .5
    image = np.full((480,640,3), 210, dtype=np.uint8)
    for i, (a,b,c) in enumerate(_project_lines(k, pose)):
        if i == 2 and missing:
            continue
        image[abs(a*x+b*y+c)<7.8] = 38
    return image


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.p = setup(camera_json())
        self.red = np.array([.229, .021])

    def test_opt_in_and_reset(self):
        cfg = camera_json()
        self.assertIs(type(self.p), SelfCalStack)
        self.p.base_z = -.004
        self.assertEqual(setup(cfg).base_z, 0.)
        cfg.pop("geometry_calibration")
        self.assertIs(type(setup(cfg)), SelfCalStack)
        cfg["geometry_calibration"] = {}
        self.assertIs(type(setup(cfg)), RecoveryStack)
        self.assertFalse(setup(cfg).auto_height)
        cfg["geometry_calibration"] = {"multi_view": 1}
        with self.assertRaises(ValueError):
            setup(cfg)
        del cfg["geometry_recovery"]
        with self.assertRaises(ValueError):
            setup(cfg)

    def test_single_height_owner(self):
        cfg = camera_json()
        self.assertFalse(self.p.auto_height)
        cfg["auto_base_height"] = True
        with self.assertRaisesRegex(ValueError, "either"):
            setup(cfg)
        cfg.pop("geometry_calibration")
        self.assertTrue(setup(cfg).auto_height)
        cfg.pop("auto_base_height")
        cfg["geometry_recovery"] = {}
        self.assertIs(type(setup(cfg)), RecoveryStack)
        cfg["geometry_calibration"] = {"multi_view": True}
        with self.assertRaisesRegex(ValueError, "active_view"):
            setup(cfg)

    def test_front_pose_and_scale(self):
        loc = self.p.locator
        k,t = loc.intrinsics.copy(),loc.world_to_camera.copy()
        check = np.array([[.16, -.05, .015],[.23, .03, .015],[.30, .07, .015]])
        for kind in ("rotation", "translation", "focal"):
            kk,tt = k.copy(), t.copy()
            if kind == "rotation":
                tt = Rotation.from_euler("xyz",[1.3,.8,-.7],degrees=True).as_matrix() @ t
            if kind == "translation":
                tt[:, 3] -= t[:, :3] @ [.007, -.009, .002]
            if kind == "focal":
                kk[:2,:2] *= 1.05
            updated, report = fit_front(loc, stripes(kk, tt))
            self.assertLess(report["p90_px"],1.0)
            np.testing.assert_allclose(updated._project(check,updated.intrinsics,updated.world_to_camera),
                                       loc._project(check,kk,tt),atol=.95)
            np.testing.assert_array_equal(loc.world_to_camera, t)
            np.testing.assert_array_equal(loc.intrinsics, k)

    def test_carry_retry_needs_new_evidence_and_bounded_total_slip(self):
        p = self.p
        p.phase = "carry"
        p.lift_offset = np.eye(4)
        prior = np.eye(4)
        with patch.object(RecoveryStack, "_held_evidence", return_value=None):
            self.assertIsNone(p._held_evidence(prior))
        for dx in (.003, .006):
            measured = np.eye(4)
            measured[0, 3] = dx
            with patch.object(RecoveryStack, "_held_evidence", side_effect=[None, measured]):
                self.assertIs(p._held_evidence(prior), measured if dx < .00475 else None)
        p.phase = "close"
        with patch.object(RecoveryStack, "_held_evidence", side_effect=[None]):
            self.assertIsNone(p._held_evidence(prior))

    def test_missing_stripe_and_blank_rejected(self):
        loc = self.p.locator
        for rgb in (stripes(loc.intrinsics,loc.world_to_camera,True),np.zeros((480,640,3),np.uint8)):
            with self.assertRaises(ValueError):
                fit_front(loc, rgb)

    def views(self, height=0., biases=None, camera=None, shift=None):
        # Exact silhouette edge samples generated from independent known poses.
        pickup, lift = self.p._plan_pickup(self.red)
        a, b = pickup[0].target[:5], lift[-1].target[:5]
        qs = [a,b,a+[0,0,0,-.13,-.22],a+[0,0,0,-.04,.27]]
        samples = []
        for q in qs:
            tip = self.p._tip_transform(q if biases is None else q+np.deg2rad(biases))
            tip[2,3] += height
            wrist = self.p.wrist_from_tip.copy()
            if camera is not None:
                wrist = Rotation.from_rotvec(np.deg2rad(camera)).as_matrix() @ wrist
            if shift is not None:
                wrist[:,3] += shift
            uv = self.p.locator._project(box_points(self.p, self.red, 0.),
                                         self.p.wrist_intrinsics, wrist @ np.linalg.inv(tip))
            hull = ConvexHull(uv)
            pts = []
            for (ia,ib),eq in zip(hull.simplices,hull.equations,strict=True):
                pts.extend(np.linspace(uv[ia],uv[ib],32)[1:-1]-.45*eq[:2])
            samples.append(View(q.copy(),np.asarray(pts)))
        return samples

    def test_no_unnecessary_update(self):
        views = self.views()
        self.assertIsNone(bundle(self.p, views, self.red, 0.))
        self.assertFalse(self.p._suspect(views[:2], self.red, 0.))
        self.assertFalse(self.p._suspect([None,views[1]],self.red,0.))

    def test_survey_trigger_requires_two_views(self):
        views = self.views()[:2]
        estimate = (np.array([.1, .1, 3.]), .25)

        def suspect(errors, estimates):
            with patch("track1.stack_selfcal.projected_error", side_effect=errors), \
                 patch("track1.stack_selfcal.measure", side_effect=estimates):
                return self.p._suspect(views, self.red, 0.)

        self.assertTrue(suspect([2.4, 3.6], [estimate, estimate]))
        small = (np.array([.6, .5, 1.6]), .4)
        self.assertTrue(suspect([5., 7.], [small, small]))
        self.assertFalse(suspect([5., 7.], [small, (small[0], 1.3)]))
        self.assertFalse(suspect([2.4, 3.6], [estimate, (np.array([.1, .1, 4.]), .3)]))
        self.assertFalse(suspect([.4, 10.], []))
        self.assertFalse(suspect([8., 9., 7.], [estimate, None]))
        self.assertTrue(suspect([8., 9., 2.], [estimate, None]))
        self.assertFalse(suspect([8., 9.], [None, None]))
        self.assertEqual(self.p.base_z, 0.)
        self.assertIsNone(self.p._bias)

    def test_height_sign_and_kinematics(self):
        for h in [-.005,.003]:
            readings = self.views(height=h)
            self.assertIsNone(bundle(self.p, readings[:2], self.red, 0.))
            result = bundle(self.p, readings, self.red, 0., multi=False)
            self.assertEqual(result["model"],"height")
            self.assertLess(abs(result["estimate"][5]-1000*h), .18)
        q = readings[0].joints
        before = self.p._tip_transform(q)[2,3]
        self.assertTrue(self.p._apply_fit(result, q))
        self.assertAlmostEqual(self.p._tip_transform(q)[2,3]-before,.003,delta=.0002)

    def test_moving_cube_rejects_update(self):
        readings = self.views(height=.004)
        readings[-1].edges += [22., -30.]
        self.assertIsNone(bundle(self.p, readings, self.red, 0.))

    def test_joint_offsets(self):
        offsets = [1.5,-.95,.42,.81,-1.]
        readings = self.views(biases=offsets)
        result = bundle(self.p, readings, self.red, 0.)
        self.assertEqual(result["model"], "joints")
        self.assertLess(result["heldout_px"],.8)
        self.assertTrue(self.p._apply_fit(result, readings[-1].joints))
        q = readings[1].joints
        ref = setup(camera_json())._tip_transform(q+np.deg2rad(offsets))
        self.assertLess(np.linalg.norm(self.p._tip_transform(q)[:3,3]-ref[:3,3]),.001)

    def test_camera_extrinsics(self):
        for args,model in [({"camera":[-1.8,.9,1.1]},"mount_angle"),
                           ({"shift":[.004,-.002,.001]},"mount_xyz")]:
            result = bundle(self.p, self.views(**args),self.red,0.)
            self.assertEqual(result["model"],model)
            self.assertLess(result["heldout_px"],.8)

    def test_no_scan_from_low_or_out_of_range_target(self):
        q = self.p._plan_pickup(self.red)[0][0].target[:5]
        self.assertEqual(self.p._probes(q+np.array([0.,0.,0.,0.,4.]),q),[])
        self.assertEqual(self.p._probes(q,q+1.),[])


if __name__ == "__main__":
    unittest.main()
