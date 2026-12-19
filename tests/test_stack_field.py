"""Deterministic, device-free Stack field calibration and input tests."""
from copy import deepcopy
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from track1.arm_spec import JOINT_NAMES, COURSE_URDF, HOME
from track1.kinematics import UrdfKinematics
from track1.stack_field import FieldLocator, FrontFrame, PhaseFrames, jaw_key, jaw_profile
from track1.field_setup import fit_offsets, check_points, keep, prepare_station, complete_map, forms, load
from track1.field_table import propose

URDF=Path(os.environ.get("TRACK1_TEST_URDF", COURSE_URDF))


class Frames(unittest.TestCase):
    def setUp(self):
        self.gate=PhaseFrames()
        self.rgb=np.zeros((64,64,3), 'uint8')
        self.rgb[16:48]=75

    def step(self, n, *, move=False, freeze=False, blank=False):
        rgb=self.rgb+n
        wrist=self.rgb if freeze else (np.zeros_like(rgb)+n if blank else rgb)
        self.gate.update(dict(front=rgb,wrist=wrist),HOME+(n*.02 if move else 0))
        return self.gate.gate("approach")

    def test_stationary(self):
        self.assertEqual([self.step(n) for n in range(3)],["wait","wait","ok"])
        self.assertEqual(self.step(3, move=True),"wait")
        self.assertEqual(self.gate.gate("ready"),"ok")

    def test_frozen_changing_black_and_motion(self):
        for opt in ("freeze","blank","move"):
            self.gate=PhaseFrames()
            self.assertEqual([self.step(n,**{opt:True}) for n in range(10)],["wait"]*9+["stop"])

    def test_asynchronous_updates(self):
        decisions=[]
        for n in range(7):
            self.gate.update(dict(front=self.rgb+n//3,wrist=self.rgb+n//2),HOME)
            decisions.append(self.gate.gate("descend"))
        self.assertEqual(decisions[:4],['wait','wait','wait','ok'])

    def test_green_requires_connected_evidence(self):
        image=np.full((72,72,3),205,'uint8').view(FrontFrame)
        image[32:49,32:49]=[80,82,67]
        self.assertIsNone(FieldLocator._colored_pixels(image,'green'))
        image[20:32,32:49]=[160,154,70]
        pixels=FieldLocator._colored_pixels(image,'green')
        self.assertLessEqual(pixels[:,1].max(),34.5)
        self.assertGreater(pixels[:,1].max(),31.5)
        self.assertIsNone(FieldLocator._colored_pixels(image,'red'))

    def test_jaw(self):
        self.assertEqual(jaw_key(dict(range_min=900,range_max=3500,homing_offset=-30)),[900,3500,-30])
        with self.assertRaises(ValueError):
            jaw_key(dict(range_min=900,range_max=899,homing_offset=25))
        self.assertEqual(jaw_profile([27,28],[39,40],32,54)['width'],39.5)
        for carry in ([39], [15,15], [39,np.nan], [35,40], [31,32]):
            with self.assertRaises(ValueError):
                jaw_profile([27,28],carry,32,54)

    def test_refuse_to_promote_or_overwrite(self):
        with self.assertRaises(ValueError):
            prepare_station(None,dict(offline_only=True),{}, {})
        with self.assertRaisesRegex(ValueError,"Wrong gripper"):
            prepare_station(None,{},dict(gripper=dict(range_min=30,range_max=2000,homing_offset=1)),
                            dict(jaw_key=[0,4095,0]))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'result.json'
            keep(p,dict(a=1))
            with self.assertRaises(FileExistsError):
                keep(p,dict(a=2))

    def test_independent_points(self):
        K=[[550.,0.,320.],[0.,550.,240.],[0.,0.,1.]]
        T=[[0,1,0,-.15],[1,0,0,-.23],[0,0,-1,.49]]
        camera=dict(front_K=K,front_dist=[0.]*5,front_from_base=T)
        xyz=np.array([[.15,.01,.03],[.30,.01,0],[.15,.20,0],[.30,.21,0]])
        uv=np.c_[xyz,np.ones(4)]@np.array(T).T@np.array(K).T
        labels=np.c_[xyz,uv[:,:2]/uv[:,2:]]
        self.assertLess(max(check_points(camera,labels)),1e-6)
        labels[0,3]+=8
        with self.assertRaises(ValueError):
            check_points(camera,labels)
        with self.assertRaises(ValueError):
            propose(np.zeros((480,640,3),'uint8'), camera)
        with self.assertRaises(ValueError):
            propose(np.zeros((480,640,3),'uint8'),camera,center_xy=(.242,.179))


@unittest.skipUnless(URDF.is_file(), "Need SO-101 model")
class Offsets(unittest.TestCase):
    def setUp(self):
        fk=UrdfKinematics(URDF)
        rng=np.random.default_rng(17)
        self.zero=np.array([2.,-3.,1.5,2.,-2.])
        signs=np.array([-1,1,1,-1,1])
        spans=np.array([2600,2300,2201,2401,4095])
        self.cal={k:dict(range_min=0,range_max=int(v)) for k,v in zip(JOINT_NAMES,spans)}
        rows=[]
        for _ in range(200):
            q=HOME[:5]+rng.uniform(-1,1,5)*[.45,.35,.38,.42,.8]
            native=signs*np.rad2deg(q)+self.zero
            ticks=np.rint(native*4095/360+spans/2)
            angles=np.deg2rad(((ticks-spans/2)*360/4095-self.zero)*signs)
            t=fk.transform(angles)
            if t[2,3]<.06:
                continue
            local=np.array([27.,13.,-26.])
            rows.append(dict(normalized5=(ticks*200/spans-100).tolist(),point_tip_mm=local.tolist(),
                             point_base_mm=(t[:3,:3]@local+1000*t[:3,3]).tolist()))
            if len(rows)==9:break
        self.data=dict(joint_sign=signs.tolist(),fit=rows[:6],check=rows[6:])

    def test_synthetic_zeros(self):
        answer=fit_offsets(URDF,self.cal,self.data)
        np.testing.assert_allclose(answer["joint_zero_deg"],self.zero,atol=1e-5)
        self.assertLess(max(answer["check_mm"]),.001)

    def test_holdout(self):
        bad=deepcopy(self.data)
        bad['check'][0]['point_base_mm'][2]+=8
        with self.assertRaisesRegex(ValueError,'Pose check failed'):
            fit_offsets(URDF,self.cal,bad)
        bad['check'][0]=bad['fit'][0]
        with self.assertRaisesRegex(ValueError,'different joint'):
            fit_offsets(URDF,self.cal,bad)

    def test_arm_export(self):
        offsets=fit_offsets(URDF,self.cal,self.data)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'right.json'
            keep(p,dict(self.cal,gripper=dict(range_min=1000,range_max=3200,homing_offset=45)))
            forms(p.parent/'blank',p)
            self.assertEqual(load(p.parent/'blank'/'survey.json')['jaw_key'],[1000,3200,45])
            with self.assertRaises(FileExistsError):
                forms(p.parent/'blank',p)
            jaw=dict(calibration_id="right",jaw_key=[1000,3200,45],
                     gripper_percent=[20.,80.],gripper_rad=[0.,1.],check_percent_rad=[50.,.5])
            data=complete_map(offsets,p,URDF,jaw)
            self.assertEqual(data["arms"]["right"]["gripper_rad"],[0.,1.])
            with self.assertRaises(ValueError):
                complete_map(offsets,p,URDF,dict(jaw,check_percent_rad=[39.,.5]))
            with self.assertRaises(ValueError):
                complete_map(offsets,p,URDF,dict(jaw,calibration_id="left"))

    def test_degenerate_poses(self):
        for row in self.data["fit"]+self.data["check"]:
            row["point_tip_mm"]=[0.,0.,0.]
        with self.assertRaises(ValueError):
            fit_offsets(URDF,self.cal,self.data)


@unittest.skipUnless(URDF.is_file() and (Path(os.environ.get("TRACK1_V2_CONSOLE",""))/
                     "scripts/joint_units.py").is_file(), "Requires V2 and the course model")
class FieldEntry(unittest.TestCase):
    def setUp(self):
        from track1.v2_offline import official, base_profile
        from track1.check_console import fixture
        official(Path(os.environ["TRACK1_V2_CONSOLE"]))
        from policy_v2 import scale_from_spans
        self.cfg=base_profile(URDF,"stack",fixture(URDF))
        self.cfg.update(domain="measured",auto_table=True,rigid_tracking=True,cross_view=True,
                        visual_feedback=True,stack_field=dict(color=True,fresh_frames=True,
                                                             jaw_key=[900,3300,-125]))
        self.scale={"right_arm":scale_from_spans(self.cfg["encoder_spans"]["right"])}

    def test_direct_measured_entry_rejected(self):
        from stack_v2_policy import DummyPolicy, DummyPolicyConfig
        p=DummyPolicy(DummyPolicyConfig())
        p.enable_normalized()
        with self.assertRaisesRegex(ValueError,"unified V2"):
            p.set_normalized_scales(self.scale,calibration=self.cfg,urdf=URDF)

    def test_unified_measured_geometry_works_without_survey(self):
        from policy_v2 import DummyPolicy, DummyPolicyConfig
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"test.json"
            keep(path,self.cfg)
            with patch.dict(os.environ,TRACK1_V2_PROFILE=str(path),TRACK1_V2_OFFLINE="0"):
                p=DummyPolicy(DummyPolicyConfig())
                p.enable_normalized()
                p.set_normalized_scales(self.scale)
                p.configure("stack")
                self.assertFalse(p.backend.controller.high_rescan)
                self.assertIsNotNone(p.fk)
                p.reset()
                self.cfg["stack_field"].update(high_rescan=True)
                path=Path(temp)/"high.json"
                keep(path,self.cfg)
                os.environ["TRACK1_V2_PROFILE"]=str(path)
                p.enable_normalized()
                p.set_normalized_scales(self.scale)
                with self.assertRaisesRegex(ValueError,"simulator evaluation"):
                    p.configure("stack")
