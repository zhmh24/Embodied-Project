"""No device access. Test the official V2 adapter and temporary synthetic profiles."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from types import SimpleNamespace
import json
import logging
import os
import unittest

import numpy as np

import v2_lab
from track1 import stack_record as rec
from track1.arm_spec import JOINT_NAMES, HOME
from track1.check_console import fixture, observation, draw_front
from track1.field_dataset import join_episode
from track1.kinematics import UrdfKinematics
from track1.v2_offline import official, reset_adapter, base_profile, save
from track1.v2_rig import inspect_mount, check_wrist_sources, swap_profile, wrist_errors

URDF = Path(os.getenv("TRACK1_CORRECTED_URDF","runs/ta-v2/so101.urdf"))
CONSOLE = Path(os.getenv("TRACK1_V2_CONSOLE",v2_lab.CONSOLE))


@unittest.skipUnless(URDF.is_file() and (CONSOLE/"scripts/joint_units.py").is_file(),"Need corrected URDF and V2")
class V2Tasks(unittest.TestCase):
    def setUp(self):
        self.console = official(CONSOLE)
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        self.source = fixture(URDF)
        self.cfg = base_profile(URDF,"swap",self.source)
        self.path = self.root/"rig.json"
        self.cfg["swap"] = dict(
            reset_deg_pct=list(self.console.TASKS["sort"].homes.values()),
            wrists={s:dict(wrist_K=self.cfg["front_K"]) for s in ("left","right")},
            origins_m=self.source["sort"]["origins_m"],heading_rad=[0,0],buffer_xy_m=[.22,.303],
            jaws={s:dict(close=15,width=30,band=[26,33],approach=45,release=47,park=53)
                  for s in ("left","right")})

    def test_mount_and_wrist_projection(self):
        self.assertTrue(inspect_mount(URDF)["corrected"])
        check_wrist_sources(self.cfg)
        c=reset_adapter(self.console,"swap",self.cfg,self.path)
        native=HOME*np.r_[np.full(5,180/np.pi),50]
        pose=UrdfKinematics(URDF).transform(HOME[:5],"camera_link")
        point=pose[:3,3]+.1*pose[:3,0]
        for side in ("left","right"):
            out=wrist_errors(self.cfg,side,[dict(normalized=native/c.scales[side+"_arm"],
                                                 base_m=point,pixel=[320,240])])
            self.assertLess(out["maximum_px"],.01)
        self.cfg["swap"]["wrists"]["left"]["wrist_from_tip"]=np.eye(4)[:3].tolist()
        with self.assertRaisesRegex(ValueError,"stale"):
            check_wrist_sources(self.cfg)

    def test_stack_modes_preserve_measured_joint_mapping(self):
        from joint_units import normalized_to_degrees
        zero = np.array([3., -2., 1., 2., -1.])
        sign = np.array([-1., 1., -1., 1., -1.])
        angles = np.array([8., 4., 6., -5., 10.])
        for mode in ("geometry", "feedback", "fusion"):
            with self.subTest(mode=mode):
                cfg = base_profile(URDF, "stack", self.source)
                cfg.update(stack_mode=mode, encoder_contact=mode != "feedback")
                cfg["arms"]["right"].update(joint_zero_deg=zero.tolist(), joint_sign=sign.tolist())
                p = reset_adapter(self.console, "stack", cfg, self.path).policy.policy
                p.configure("stack")
                self.assertEqual(p.backend.stack_mode, mode)
                p.backend.command = np.r_[np.deg2rad(angles), 35.]
                native = p.backend._encode_command()
                degrees = normalized_to_degrees(native, p.backend.scale)
                np.testing.assert_allclose(degrees, np.r_[angles * sign + zero, 35.], atol=1e-5)
                if mode != "feedback":
                    # The console rounds down to a whole encoder tick.
                    np.testing.assert_allclose(np.rad2deg(p.controller._sent_arm_rad),
                                               angles, atol=360/4095)
                p.reset()

    def test_stack_robust_routes_and_mount(self):
        from track1.stack_selfcal import SelfCalStack
        from track1.stack_recovery import RecoveryStack
        cfg = base_profile(URDF, "stack", self.source)
        cfg.pop("wrist_from_tip")
        cfg["arms"]["right"].update(joint_zero_deg=[0., 1., 0., 0., 0.],
                                    joint_sign=[1., 1., -1., 1., 1.])
        v2_lab.stack_settings(cfg, {}, True)
        for opts, expected in [({}, SelfCalStack), ({"auto_base_height": True}, RecoveryStack)]:
            p = reset_adapter(self.console, "stack", dict(cfg, **opts), self.path).policy.policy
            p.configure("stack")
            self.assertIs(type(p.controller), expected)
            self.assertEqual(p.controller.zero[1], 1.)
            self.assertEqual(p.controller.sign[2], -1.)
            self.assertEqual(p.controller.auto_height, bool(opts))
            self.assertEqual(p.calibration["wrist_source"], "urdf")
            np.testing.assert_allclose(p.controller.wrist_from_tip, inspect_mount(URDF)["wrist_from_tip"])
            p.reset()
        self.assertNotIn("wrist_from_tip", cfg)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            v2_lab.stack_settings(dict(cfg, placement_feedback=True), {}, True)
        with self.assertRaisesRegex(ValueError, "requires the stack"):
            v2_lab.stack_settings(dict(tasks=["lift"]), {}, True)

    def test_stack_robust_owns_registration(self):
        cfg = base_profile(URDF, "stack", self.source)
        v2_lab.stack_settings(cfg, {}, True)
        p = reset_adapter(self.console, "stack", cfg, self.path).policy.policy
        p.configure("stack")
        frame = np.full((480,640,3), 200, np.uint8)
        obs = dict(prompt="stack the red cube on the green cube", images=dict(front=frame, wrist=frame),
                   state=dict(right_arm=np.zeros(6)))
        with patch("track1.table_alignment.align_rig") as shared, patch.object(
                p.controller, "align_front", side_effect=ValueError("missing tape")) as native:
            with self.assertRaisesRegex(ValueError, "missing tape"):
                p.get_action(obs)
            self.assertEqual(rec.registration_status(p.table_fit), "rejected")
            with self.assertRaisesRegex(RuntimeError, "missing tape"):
                p.get_action(obs)
            shared.assert_not_called()
            native.assert_called_once()
            self.assertEqual(p.steps, 0)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            v2_lab.stack_settings(dict(tasks=["stack"],auto_table=False), {}, True)

    def test_stack_flags_and_exclusion(self):
        cfg=base_profile(URDF,"stack",self.source)
        cfg.pop("wrist_from_tip")
        cfg.update(visual_feedback=True,placement_feedback=True,outer_contours=True,async_feedback=True)
        p=reset_adapter(self.console,"stack",cfg,self.path).policy.policy
        p.configure("stack")
        self.assertTrue(p.controller.visual_feedback and p.controller.placement_feedback)
        self.assertIsNotNone(p.backend.worker)
        self.assertEqual(type(p.controller.locator).__name__,"ExteriorLocator")
        p.reset()
        cfg["cross_view"]=True
        with self.assertRaisesRegex(ValueError,"cross_view"):
            reset_adapter(self.console,"stack",cfg,self.path).policy.policy.configure("stack")

    def test_auto_table_all_backends(self):
        for task in ("lift","stack","sort","swap"):
            with self.subTest(task=task):
                cfg = self.cfg if task=="swap" else base_profile(URDF,task,self.source)
                cfg.update(auto_table=True,visual_feedback=True,placement_feedback=True)
                p = reset_adapter(self.console,task,cfg,self.path).policy.policy
                p.configure(task)
                original = np.array(cfg["front_from_base"])
                active = original.copy()
                active[:,3] += .003*active[:,0]
                with patch("track1.table_alignment.align_rig",return_value=(active,{"applied":True})) as fit:
                    p._align_once(None)
                    p._align_once(None)
                    fit.assert_called_once()
                np.testing.assert_allclose(p.calibration["front_from_base"],original)
                np.testing.assert_allclose(p.controller.locator.world_to_camera,active)
                if task=="stack":
                    self.assertEqual(p.backend.stack_mode,"feedback")
                    self.assertTrue(p.controller.placement_feedback)
                if task=="swap":
                    np.testing.assert_allclose(p.controller.ex,active)
                    for side, arm in p.controller.arms.items():
                        np.testing.assert_allclose(arm.model.locator.world_to_camera,active@p.controller.transforms[side])
                p.reset()
                self.assertIsNone(p.table_fit)

    def test_auto_table_failure_before_motion(self):
        self.cfg["auto_table"] = True
        c = reset_adapter(self.console,"swap",self.cfg,self.path)
        obs = observation("sort",np.full((480,640,3),200,np.uint8))
        obs["state"] = {s:np.array(q)/c.scales[s] for s,q in self.console.TASKS["sort"].homes.items()}
        with self.assertRaisesRegex(RuntimeError,"Insufficient tape"):
            c.action(obs,2)
        p = c.policy.policy
        self.assertEqual(p.steps,0)
        self.assertIsNone(p.backend.plan)
        with self.assertRaisesRegex(RuntimeError,"rejected"):
            p._align_once(None)

    def test_shifted_tape_and_invalid_flag(self):
        from track1.table_alignment import align_rig
        cfg = dict(front_K=[[330,0,320],[0,330,240],[0,0,1]],
                   front_from_base=[[0,1,0,-.18],[1,0,0,-.23],[0,0,-1,.33]])
        rgb = np.full((480,640,3),210,np.uint8)
        for row in (151,333):
            rgb[row-9:row+9] = 32
        for col in (232,406):
            rgb[:,col-9:col+9] = 32
        ex, fit = align_rig(cfg,rgb)
        self.assertFalse(fit["applied"])
        np.testing.assert_allclose(ex,cfg["front_from_base"])
        # A one-axis shift leaves the median tape error unchanged. The existing
        # guard rejects this ambiguous case instead of authorizing a correction.
        with self.assertRaisesRegex(ValueError,"Unconfirmed"):
            align_rig(cfg,np.roll(rgb,4,axis=1))
        _, fit = align_rig(cfg,np.roll(rgb,(-3,4),axis=(0,1)))
        self.assertTrue(fit["applied"])
        self.assertAlmostEqual(fit["max_mm"],5,delta=.4)
        self.cfg["auto_table"]="false"
        with self.assertRaisesRegex(ValueError,"boolean"):
            reset_adapter(self.console,"swap",self.cfg,self.path).policy.policy.configure("swap")

    def test_swap_isolation_and_fault(self):
        self.assertNotEqual(v2_lab.settings_path(SimpleNamespace(approved_swap=True)),v2_lab.CONFIG)
        c=reset_adapter(self.console,"swap",self.cfg,self.path)
        with patch.dict(os.environ,TRACK1_V2_SWAP="0"):
            with self.assertRaisesRegex(ValueError,"dedicated"):
                c.policy.policy.configure("swap")
        with self.assertRaises(ValueError):
            swap_profile(dict(self.cfg["swap"],domain="measured",fixture_only=True))
        obs=observation("sort",draw_front("sort",self.source["front"]))
        obs["state"]={s:np.zeros(6) for s in c.scales}
        with self.assertRaisesRegex(ValueError,"reset"):
            c.policy.get_action(obs)
        with self.assertRaisesRegex(RuntimeError,"Reset"):
            c.policy.get_action(obs)

    def test_swap_record_transport(self):
        cfg=self.cfg
        cfg["arms"]["left"]=dict(cfg["arms"]["left"],joint_sign=[-1,1,1,1,1],joint_zero_deg=[3,0,0,0,0])
        c=reset_adapter(self.console,"swap",cfg,self.path)
        obs=observation("sort",draw_front("sort",self.source["front"]))
        obs["state"]={s:np.array(q)/c.scales[s] for s,q in self.console.TASKS["sort"].homes.items()}
        handler=rec.Recorder(self.root,True,tasks=("swap",))
        def event(name,**data):
            handler.emit(logging.makeLogRecord(dict(msg=json.dumps(dict(event=name,time=1.,**data)))))
        with patch.object(rec,"ACTIVE",handler):
            try:
                event("operation_started",operation="run",task="sort",simulated=True,
                      joint_units="normalized",joint_order=JOINT_NAMES)
                event("camera_age",seconds=dict.fromkeys(rec.DUAL_VIEWS,.01))
                event("measured",joints={s:q.tolist() for s,q in obs["state"].items()})
                cmd=c.action(obs,2)
                self.assertEqual(cmd.shape,(2,6))
                self.assertGreater(cmd[0,0],obs["state"]["left_arm"][0])
                np.testing.assert_allclose(cmd[1],obs["state"]["right_arm"],atol=1e-4)
                event("policy_targets",arms={s:dict(raw=a.tolist(),limited=a.tolist())
                                            for s,a in zip(c.scales,cmd)})
                for s,a in zip(c.scales,cmd):
                    event("command_sent",arm=s,target=a.tolist())
                event("operation_finished")
            finally:
                handler.drain()
        ep=handler.episodes[0]
        self.assertEqual(ep.task,"swap")
        rows,meta=join_episode(ep.path)
        self.assertEqual(meta["console_task"],"sort")
        self.assertTrue(rows[0]["paired"])
        self.assertEqual(len(rows[0]["action"]),12)
        self.assertTrue((ep.path/"planner.json").is_file())
        rec.summary(self.root)
        self.assertTrue((self.root/"summary.csv").read_text().strip().endswith(",off"))

    def test_setup_swap_is_separate(self):
        save(self.root/"camera.json",dict(front_K=self.cfg["front_K"],front_from_base=self.cfg["front_from_base"]))
        save(self.root/"swap.json",dict(self.cfg["swap"],domain="measured"))
        args=SimpleNamespace(urdf=URDF,console=CONSOLE,camera=self.root/"camera.json",
                             swap_config=self.root/"swap.json",tasks=["swap"],approved_swap=True)
        for side in ("left","right"):
            path=self.root/(side+".json")
            save(path,{k:dict(range_min=0,range_max=4095) for k in JOINT_NAMES})
            setattr(args,side+"_cal",path)
            self.cfg["arms"][side]["joint_zero_deg"]=[0,-60,60,40,0]
            setattr(args,side+"_map",self.root/"map.json")
        save(self.root/"map.json",dict(arms=self.cfg["arms"]))
        with patch.object(v2_lab,"LAB",self.root/"lab"):
            args.auto_table=True
            v2_lab.setup(args)
            self.assertTrue(v2_lab.read(self.root/"lab/swap/rig.json")["auto_table"])
            self.assertTrue(v2_lab.settings_path(args).exists())
            self.assertFalse((v2_lab.LAB/"local.json").exists())
            args.tasks=["sort","swap"]
            with self.assertRaisesRegex(ValueError,"alone"):
                v2_lab.build_profile(args)
