"""Integration checks using the extracted, unmodified TA V2 adapter and no hardware."""
import csv
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import numpy as np

from track1.arm_spec import COURSE_URDF, HOME, JOINT_NAMES
from track1.check_console import fixture, draw_front, observation
from track1.v2_offline import official, ENTRY, base_profile, reset_adapter, save
from track1 import stack_record as rec
import stack_lab
import v2_lab


CONSOLE = Path(os.getenv("TRACK1_V2_CONSOLE", v2_lab.CONSOLE))
URDF = Path(os.getenv("TRACK1_TEST_URDF", COURSE_URDF))


@unittest.skipUnless((CONSOLE/"scripts/joint_units.py").is_file() and URDF.is_file(),
                     "Requires extracted course V2 and URDF")
class V2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.console = official(CONSOLE)

    def setUp(self):
        context = TemporaryDirectory()
        self.addCleanup(context.cleanup)
        self.root = Path(context.name)
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)

    def inputs(self,task):
        source = fixture(URDF)
        cfg = base_profile(URDF,task,source)
        path = self.root/"offline.json"
        ctl = reset_adapter(self.console,task,cfg,path)
        img = draw_front(task,source["front"])
        obs = observation(task,img)
        for side,q in obs["state"].items():
            obs["state"][side] = (q/ctl.scales[side]).astype("float32")
        return ctl,obs

    def test_arm_order_loader_and_repeat(self):
        for task in ("lift","stack","sort"):
            c,obs = self.inputs(task)
            a = c.action(obs,len(obs["state"]))
            self.assertEqual(a.shape,(len(c.scales),6))
            self.assertTrue(np.isfinite(a).all())
            if task=="sort":
                np.testing.assert_allclose(a[0],obs["state"]["left_arm"],atol=1e-4)
            self.assertFalse(np.allclose(a[-1],obs["state"]["right_arm"]))
            c.policy.reset(task,normalized=True)
            if task!="lift":
                c.policy.set_normalized_scales(c.scales)
            np.testing.assert_array_equal(a,c.action(obs,len(obs["state"])))

    def test_invalid_calibration_mode_and_task(self):
        ctl,obs = self.inputs("lift")
        cfg = v2_lab.read(self.root/"offline.json")
        cfg.pop("encoder_spans")
        save(self.root/"offline.json",cfg)
        with self.assertRaisesRegex(ValueError,"encoder_spans"):
            ctl.policy.get_action(obs)
        ctl.policy.reset("lift",normalized=False)
        with self.assertRaisesRegex(RuntimeError,"Normalized"):
            ctl.policy.get_action(obs)
        ctl,obs = self.inputs("sort")
        ctl.policy.reset("sort",normalized=True)
        with self.assertRaises(ValueError):
            ctl.policy.set_normalized_scales({"right_arm":np.zeros(6)})
        ctl.policy.set_normalized_scales({k:v for k,v in reversed(list(ctl.scales.items()))})
        ctl.policy.get_action(obs)
        with self.assertRaises(ValueError):
            ctl.policy.get_action(observation("lift",obs["images"]["front"]))

    def test_reject_mismatch_and_invalid_frames(self):
        c,obs = self.inputs("stack")
        c.policy.set_normalized_scales({"right_arm":self.console.normalized_scale([2048]*5)})
        with self.assertRaisesRegex(ValueError,"differ"):
            c.policy.get_action(obs)
        c,obs = self.inputs("sort")
        obs["images"]["left_wrist"] = np.zeros((1,1,3),np.uint8)
        with self.assertRaises(ValueError):
            c.policy.get_action(obs)
        c,obs = self.inputs("lift")
        obs["state"]["right_arm"][0] = np.nan
        with self.assertRaises(ValueError):
            c.policy.get_action(obs)
        c,obs = self.inputs("lift")
        obs["images"]["front"].fill(0)
        with self.assertRaisesRegex(RuntimeError,"not localized"):
            c.policy.get_action(obs)

    def test_lift_speckles_and_ambiguous_object(self):
        c,obs = self.inputs("lift")
        image = obs["images"]["front"]
        original = image.copy()
        image[100:102,120:122] = [210,10,20]
        c.policy.get_action(obs)
        backend = c.policy.policy.backend
        np.testing.assert_allclose(backend.controller.pickup_xy, [.224,-.031],atol=.002)
        self.assertIsNone(backend._lift_center(np.maximum(original,np.roll(original,-160,axis=1))))

    def test_offline_profile_refused_for_live_event(self):
        c,obs = self.inputs("lift")
        handler = rec.Recorder(self.root,False,tasks=("lift",))
        handler.operation = dict(simulated=False)
        with patch.object(rec,"ACTIVE",handler), self.assertRaisesRegex(ValueError,"live operation"):
            c.policy.get_action(obs)

    def test_recorded_lift_start_window(self):
        """Console cameras advance during readiness, so any early frame may be first."""
        from itertools import islice
        import av
        import cv2
        from track1.calibrate_front import calibrate
        from track1.check_console import RECORDING_POINTS
        from track1.console_policy import DummyPolicy, DummyPolicyConfig
        from track1.v2_offline import sha
        path = CONSOLE/"data/eai/lift/videos/observation.images.front/chunk-000/file-000.mp4"
        if not path.exists():
            self.skipTest("Requires the TA Lift recording")
        points = v2_lab.read(RECORDING_POINTS)
        self.assertEqual(sha(path),points["front_video_sha256"])
        front,_ = calibrate(points,4.)
        k = np.array(front["intrinsics"])
        k[[0,1],[0,1]] *= .68
        front["rectified_intrinsics"] = k.tolist()
        profile = fixture(URDF)
        profile["front"] = front
        policy = DummyPolicy(DummyPolicyConfig(),profile=profile,urdf=URDF)
        policy._configure("lift")
        camera = policy.cameras["front"]
        centers = []
        with av.open(str(path)) as source:
            for frame in islice(source.decode(video=0),41):
                rgb = cv2.cvtColor(frame.to_ndarray(format="bgr24"),cv2.COLOR_BGR2RGB)
                center = policy._lift_center(camera.rectify(rgb))
                self.assertIsNotNone(center)
                centers.append(center)
        self.assertEqual(len(centers),41)
        self.assertLess(np.ptp(centers,axis=0).max(),.005)

    def test_fit_normalized_arm(self):
        from argparse import Namespace
        cal = self.root/"rig-right.json"
        save(cal,{k:dict(range_min=100,range_max=3100) for k in JOINT_NAMES})
        scale = self.console.normalized_scale([3000]*5)
        def pose(v,jaw):
            return dict(normalized=[v]*5+[10+80*jaw],
                        model_rad=[float(np.deg2rad(v*scale[0]))]*5+[jaw])
        samples = self.root/"poses.json"
        save(samples,dict(fit=[pose(-20,0),pose(20,1)],check=[pose(0,.5)]))
        out = self.root/"out.json"
        v2_lab.fit_arm(Namespace(console=CONSOLE,calibration=cal,samples=samples,out=out,side="right"))
        fitted = v2_lab.read(out)
        self.assertEqual(fitted["encoder_spans"],[3000]*5)
        np.testing.assert_allclose(fitted["arms"]["right"]["joint_zero_deg"],0,atol=.001)

    def test_preflight_and_joint_map(self):
        from policy_v2 import check_start
        from track1.kinematics import UrdfKinematics
        from track1.v2_offline import sha
        from track1.stack_v2 import ConsoleStack
        from joint_units import SINGLE_LIMITS_DEG
        from argparse import Namespace
        self.inputs("stack")
        camera = v2_lab.read(self.root/"offline.json")
        camera.pop("domain")
        save(self.root/"camera.json",camera)
        # Strictly in-memory/scratch measurements, never installed as a lab rig.
        for side in ("left","right"):
            save(self.root/f"{side}.json",{k:dict(range_min=0,range_max=4095) for k in JOINT_NAMES})
        m = camera["arms"]
        save(self.root/"map.json",dict(arms=m))
        save(self.root/"layout.json",fixture(URDF)["sort"])
        args = Namespace(camera=self.root/"camera.json",urdf=URDF,tasks=list(v2_lab.TASKS),
                         right_cal=self.root/"right.json",left_cal=self.root/"left.json",
                         right_map=self.root/"map.json",left_map=self.root/"map.json",
                         layout=self.root/"layout.json")
        profile = self.root/"check.json"
        save(profile,v2_lab.build_profile(args))
        with self.assertRaisesRegex(ValueError,"start height"):
            v2_lab.prepare(self.console,profile)
        for arm in m.values():
            arm["joint_zero_deg"] = [0,-60,60,40,0]
        save(self.root/"map.json",dict(arms=m))
        cfg = v2_lab.build_profile(args)
        save(profile,cfg)
        self.assertEqual(v2_lab.prepare(self.console,profile)["urdf_sha256"],sha(URDF))
        fk = UrdfKinematics(URDF)
        self.assertGreater(check_start(fk,HOME)[2],.03)
        s = ConsoleStack(URDF,cfg,self.console.normalized_scale([4095]*5),SINGLE_LIMITS_DEG)
        np.testing.assert_allclose(fk.transform(HOME[:5]),s._tip_transform(HOME[:5].astype(float)),atol=1e-6)

    def test_record_and_verify_mixed_sessions(self):
        with patch.object(rec,"write",side_effect=PermissionError("preview locked")):
            rec.panel(self.root,"preview","busy")
        handler = rec.Recorder(self.root,True,tasks=v2_lab.TASKS)
        def event(name,task,operation="run"):
            data=dict(event="operation_"+name,time=time.time(),task=task,operation=operation,simulated=True)
            handler.emit(logging.makeLogRecord(dict(msg=json.dumps(data))))
        with patch.object(rec,"ACTIVE",handler):
            try:
                event("started","lift","check")
                self.assertIsNone(handler.current)
                for task in v2_lab.TASKS:
                    event("started",task)
                    c,obs = self.inputs(task)
                    for _ in range(3):
                        c.policy.get_action(obs)
                    event("stopped",task)
            finally:
                handler.drain()
        stack_lab.verify(self.root)
        for ep in handler.episodes:
            self.assertEqual(ep.frames,3)
            with (ep.path/"states.csv").open() as f:
                self.assertEqual(len(next(csv.reader(f))),14 if ep.task=="sort" else 8)
        self.assertEqual(len(handler.episodes),3)
        stack_lab.label(ep.path.name,"pass","virtual",self.root)
        self.assertIsNone(v2_lab.report(self.root)["tasks"]["sort"]["reviewed_rate"])
