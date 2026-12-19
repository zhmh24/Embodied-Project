"""Camera fixtures are synthetic. No saved poses or device access."""
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from track1.arm_spec import COURSE_URDF
from track1.stack_station import JAW, SPANS, attach_station
from track1.stack_top import NOMINAL, TopSession, Pose, cube, hull
from track1.stack_top_check import check_csv, prepare

URDF = Path(os.environ.get("TRACK1_CORRECTED_URDF", COURSE_URDF))
CONSOLE = Path(os.environ.get("TRACK1_V2_CONSOLE", ""))
XY = [[164,-60], [164,60], [294,60], [294,-60], [204,-20], [254,20]]
KW = dict(empty=[21.4,21.6], loaded=[27.5,27.7], closing=21., opening=42., table_z_mm=-2.33,
          session="A", low_start=True)


def camera():
    return dict(station="241", front_K=NOMINAL.tolist(),
                wrist_K=[[515,0,320],[0,515,240],[0,0,1]])


def top():
    return dict(station="241",session="A",view="raw",state="checks_passed",
                error_mm={"x":1., "y":2.},region_mm=XY[:4],front_K=NOMINAL.tolist(),
                front_dist=None,front_from_base=[[0,1,0,0],[1,0,0,-.23],[0,0,-1,.42]])


class TestTop(unittest.TestCase):
    def test_six_captures_and_session(self):
        truth = Pose()
        truth.assign(np.array([228.,0.,420.,3.,-2.,4.]))
        with TemporaryDirectory() as d:
            base = Path(d)
            csv_path = base/"points.csv"
            with csv_path.open("w",newline="") as f:
                w = csv.writer(f)
                w.writerow("session station view kind file color x_mm y_mm".split())
                for i,(x,y) in enumerate(XY):
                    rgb = np.full((480,640,3),183,np.uint8)
                    px = truth.project(cube([x,y,i*7-18]))
                    cv2.fillConvexPoly(rgb,cv2.convexHull(px.round().astype("i")),(222,12,12))
                    name = f"{i}.png"
                    (base/name).write_bytes(cv2.imencode(".png",rgb[:,:,::-1])[1].tobytes())
                    w.writerow(["A","241","raw","fit" if i<4 else "check",name,"red",x,y])
            outcome = check_csv(csv_path,camera())
            self.assertEqual(outcome["state"],"checks_passed",outcome)
            t = np.array(outcome["front_from_base"])
            self.assertAlmostEqual((-t[:,:3].T @ t[:,3])[2],.420,delta=.005)
            survey = dict(station="241",jaw_key=JAW,session="A",independently_measured=True,
                          empty_pct=KW["empty"],carry_pct=KW["loaded"],close_target_pct=21.,
                          open_target_pct=42.,table_z_mm=-2.33)
            cfg = prepare(dict(camera(),domain="measured"),outcome,survey)
            self.assertEqual(cfg["stack_station"]["session"],"A")
            self.assertFalse(cfg["stack_station"]["low_start"])
            (base/"5.png").write_bytes((base/"0.png").read_bytes())
            self.assertEqual(check_csv(csv_path,camera())["state"],"duplicate_pixels")

    def test_bad_view_and_wrong_station(self):
        with self.assertRaises(ValueError):
            attach_station(camera(),dict(top(),session="B"),**KW)
        with self.assertRaises(ValueError):
            attach_station(camera(),dict(top(),station="233"),**KW)
        with self.assertRaises(ValueError):
            attach_station(dict(camera(),domain="offline"),top(),verified=True,**KW)
        session = TopSession(camera())
        session.reset("A")
        session.model = object()
        self.assertEqual(session.locate("B",None,on_table=True)["state"],"session_changed")
        self.assertIsNone(session.model)
        self.assertIsNone(hull(np.zeros((480,640,3),np.uint8)))
        self.assertIsNone(hull(None))


@unittest.skipUnless(URDF.is_file() and (CONSOLE/"scripts/joint_units.py").is_file(),
                     "Requires course SO101 assets and V2 scripts")
class TestStation(unittest.TestCase):
    def setUp(self):
        from track1.v2_offline import official
        official(CONSOLE)
        from policy_v2 import DummyPolicy, DummyPolicyConfig, scale_from_spans
        from track1.stack_mount import nominal_wrist
        self.env = patch.dict(os.environ,TRACK1_V2_OFFLINE="1")
        self.env.start()
        self.addCleanup(self.env.stop)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name)/"rig.json"
        self.cfg = attach_station(camera(),top(),**KW)
        self.cfg.update(urdf=str(URDF),tasks=["stack"],encoder_spans=dict(right=SPANS),
                        wrist_from_tip=nominal_wrist(URDF).tolist(),
                        arms=dict(right=dict(joint_sign=[1]*5,joint_zero_deg=[0]*5,
                                             gripper_percent=[20,80],gripper_rad=[0,1.5])))
        os.environ["TRACK1_V2_PROFILE"] = str(self.file)
        self.p = DummyPolicy(DummyPolicyConfig())
        self.scale = scale_from_spans(SPANS)
        self.p.enable_normalized()
        self.p.set_normalized_scales({"right_arm":self.scale})
        self.save()

    def save(self):
        self.file.write_text(json.dumps(self.cfg),encoding="utf8")

    def input(self):
        return dict(prompt="stack the red cube on the green cube",
                    state=dict(right_arm=np.array([0,-25,30,30,0,42.])/self.scale),images={})

    def test_uncalibrated_or_duplicate_check(self):
        self.cfg["stack_station"]["check_mm"] = [1.,3.01]
        self.save()
        with self.assertRaises(ValueError):
            self.p.configure("stack")
        self.cfg["stack_station"]["check_mm"] = [1.,1.]
        self.cfg["stack_field"]["jaw_key"][1] += 1
        self.save()
        with self.assertRaises(ValueError):
            self.p.configure("stack")

    @patch.dict(os.environ, TRACK1_TOP_ONLY="1", TRACK1_INTENT="1")
    def test_top_only_keeps_front_freshness_without_wrist(self):
        obs = self.input()
        rgb = np.zeros((480,640,3),np.uint8)
        rgb[:,320:] = 128
        obs["images"] = {"front": rgb}
        for i in range(5):
            rgb[0,0,0] = i
            self.p.get_action(obs)
        self.assertEqual(self.p.reason, "reacquire_targets")
        self.assertEqual(set(self.p.controller.frame_gate.age), {"front"})
        for _ in range(12):
            self.p.get_action(obs)
        self.assertEqual(self.p.reason, "invalid_or_frozen_view")
        self.assertFalse(self.p.finished)

    def test_frame_loss_recovers_without_tape_or_blind_grip(self):
        obs = self.input()
        native = obs["state"]["right_arm"]
        with patch("track1.stack_field.align_table",side_effect=AssertionError):
            np.testing.assert_allclose(self.p.get_action(obs),native,atol=1e-4)
            self.assertEqual(self.p.reason,"missing_front")
            blank = np.zeros((480,640,3),np.uint8)
            obs["images"] = dict(front=blank,wrist=blank)
            for _ in range(13):
                np.testing.assert_allclose(self.p.get_action(obs),native,atol=1e-4)
            self.assertFalse(self.p.finished)
            rgb = blank.copy()
            rgb[:,320:] = 128
            for i in range(4):
                rgb[0,0,0] = i
                obs["images"] = dict(front=rgb,wrist=rgb)
                self.p.get_action(obs)
            self.assertEqual(self.p.reason,"reacquire_targets")
            self.assertFalse(self.p.finished)
        c = self.p.controller
        c.samples.clear()
        c.reading = None
        for _ in range(6):
            q = np.r_[np.zeros(5),27.6]
            c.record_state(q,"close")
            c.record_width(q[5])
        self.assertTrue(c._width_stable(27.6,2.45))
        self.assertFalse(c._has_grip(q))
        self.assertTrue(c.inside([.210,.010]))
        self.assertFalse(c.inside([.322,.010]))

    def test_console_alignment_holds(self):
        from track1 import stack_record
        self.p.configure("stack")
        obs = self.input()
        monitor = SimpleNamespace(operation=dict(match_camera_views=True),current=None)
        with patch.object(stack_record,"ACTIVE",monitor):
            np.testing.assert_allclose(self.p.get_action(obs),obs["state"]["right_arm"],atol=1e-4)
            self.assertEqual(self.p.reason,"need_raw_camera_views")

    def test_frame_dropout_freezes_last_sent_command(self):
        self.p.configure("stack")
        p = self.p.backend
        p.plan = iter(())
        p.phase = "approach"
        p.command = np.r_[np.radians([4,-24,36,33,0]),27.5]
        previous = p._encode_command().copy()
        raw = self.input()["state"]["right_arm"]
        self.assertGreater(np.max(abs(previous-raw)),3.)
        np.testing.assert_array_equal(p._wait_camera(raw,"missing_wrist"), previous)
        np.testing.assert_array_equal(p._wait_camera(raw+1,"missing_wrist"), previous)
        self.assertFalse(p.finished)

    def test_rising_arc_and_interference(self):
        self.p.configure("stack")
        c = self.p.controller
        fold = c.fold
        q = np.r_[np.radians([4.31,-90.55,87.93,64.86,7.38]),23.5]
        tip = c._tip_transform(q[:5])[:3,3]
        self.assertFalse(fold.plan(q,[tip[:2],[.25,-.045]]))
        self.assertTrue(fold.plan(q,[[.245,.035],[.25,-.045]]),fold.minimum)
        self.assertTrue(np.all(np.diff(fold.path[:,2])<=0))
        self.assertTrue(np.all(fold.path[:,2]<=c.upper[2]))
        for _ in range(36):
            q = c.startup(q,None,self.p.backend.station_fk)
            if q is None:
                break
        self.assertTrue(c.start_checked)
        self.assertGreater(self.p.backend.station_fk.transform(fold.path[-1,:5])[2,3],.065)

    def test_tilted_plane_preserves_yaw_and_blocked_start(self):
        from track1.stack_startup import _DOWN, _RADII
        np.testing.assert_allclose(np.linalg.norm(_DOWN, axis=1), 1.)
        # For all yaws the furthest vertex cannot exceed the disk's support.
        for yaw in np.linspace(0, np.pi/2, 23):
            a = yaw + np.pi/4 + np.arange(4)*np.pi/2
            corners = .015*np.c_[np.sqrt(2)*np.cos(a), np.sqrt(2)*np.sin(a), -np.ones(4)]
            self.assertTrue(np.all((corners @ _DOWN.T).max(0) <= _RADII + 1e-12))
        self.p.configure("stack")
        c = self.p.controller
        q = np.r_[np.radians([.44, -92.66, 87.93, 66.27, 4.40]), 23.8]
        tip = c._tip_transform(q[:5])[:3,3]
        self.assertFalse(c.fold.plan(q, [tip[:2], [.25,-.045]]))
        self.assertTrue(c.fold.plan(q, [[.245,.067],[.179,.041]]), c.fold.minimum)
        self.assertGreaterEqual(c.fold.minimum[2], .008)

    def test_clear_view_needs_fresh_frames_and_confirmed_centers(self):
        self.p.configure("stack")
        c = self.p.controller
        q = np.r_[np.radians([0.,-92.8,79.,72.4,3.2]),24.]
        c.pickup_xy = None
        c.start_checked = True
        c.request_clear_view(q)
        self.assertTrue(c.start_checked)
        c.request_clear_view(q)
        self.assertTrue(c.reobserve_fold)
        self.assertFalse(c.start_checked)
        fk = self.p.backend.station_fk
        stationary = np.array([[.245,.035],[.25,-.045]])
        with patch.object(c, "start_centers", return_value=stationary) as fit:
            c.frame_gate.settled = 3
            c.frame_gate.age["front"] = 1
            np.testing.assert_array_equal(c.startup(q, None, fk), q)
            fit.assert_not_called()
            c.frame_gate.age["front"] = 0
            for _ in range(2):
                np.testing.assert_array_equal(c.startup(q, None, fk), q)
                self.assertIsNone(c.fold.start)
            target = c.startup(q, None, fk)
            self.assertEqual(c.reason, "unfold")
            self.assertLess(target[2], q[2])
            self.assertEqual(fit.call_count, 3)

    def test_clear_view_never_restarts_after_motion_or_with_missing_target(self):
        self.p.configure("stack")
        c = self.p.controller
        q = np.r_[np.radians([0.,-92.8,79.,72.4,3.2]),24.]
        c.pickup_xy = None
        c.phase = "close"
        for _ in range(3):
            c.request_clear_view(q)
        self.assertFalse(c.reobserve_fold)
        c.phase = "ready"
        c.request_clear_view(q)
        c.frame_gate.settled = 3
        with patch.object(c, "start_centers", return_value=None):
            np.testing.assert_array_equal(c.startup(q, None, self.p.backend.station_fk), q)
        self.assertEqual(c.reason, "need_visible_cubes")
        self.assertIsNone(c.fold.start)

    def test_rotated_center_fallback_must_be_inside_survey(self):
        self.p.configure("stack")
        c = self.p.controller
        frame = np.zeros((480,640,3),np.uint8)
        with patch.object(c.locator, "locate", return_value=None), patch.object(
                c.locator, "locate_oriented", side_effect=[[.210,0],[.340,0],[.21,0],None]):
            self.assertIsNone(c.start_centers(frame))
            self.assertIsNone(c.start_centers(frame))
