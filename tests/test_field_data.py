"""Offline checks for the field workflow. No driver or devices required."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import shutil
import json
import time
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np

import field_data as field
from track1 import stack_record as rec
from track1.field_dataset import join_episode, load, PROMPTS


class FieldTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)/"session"
        self.root.mkdir()
        rec.save(self.root/"session.json",dict(schema=field.SCHEMA,station="fake",id="abc",
                 condition="mock",domain="camera_only"))

    def dual(self, video=False):
        ep = rec.Episode(self.root,1,video,"sort","simulation")
        policy = SimpleNamespace(controller=None,phase="test",finished=False,
                                 scale=np.ones(6),calibration={"domain":"offline"})
        def emit(event,**kwargs):
            ep.items.put(("event",dict(event=event,time=1,event_note="fixture",**kwargs)))
        emit("operation_started",task="sort",operation="run",joint_units="normalized",
             joint_order=rec.JOINT_NAMES,simulated=True)
        inputs=dict(prompt=PROMPTS["sort"],state={s:np.full(6,i,dtype=float) for i,s in enumerate(ep.sides)},
                    images={v:np.zeros((480,640,3),np.uint8) for v in ep.views})
        try:
            for i in range(2):
                emit("camera_age",seconds=dict.fromkeys(ep.views,.02))
                emit("measured",joints={s:a.tolist() for s,a in inputs["state"].items()})
                ep.capture(policy,inputs,np.full(12,5.),1.,2.)
                emit("policy_targets",arms={s:dict(raw=[5]*6,limited=[4]*6) for s in ep.sides})
                emit("camera_age",seconds=dict.fromkeys(ep.views,.04))
                emit("command_sent",arm="right_arm",target=[2]*6)
                if i:
                    emit("command_sent",arm="left_arm",target=[3]*6)
        finally:
            emit("operation_finished")
            ep.worker.join(timeout=8)
        self.assertIsNone(ep.error)
        return ep.path

    def test_partial_command_and_reversed_send_order(self):
        rows,summary=join_episode(self.dual(video=True))
        self.assertEqual((summary["paired"],summary["unsent"],summary["limited_steps"]),(1,1,2))
        self.assertIsNone(rows[0]["action"])
        self.assertEqual(rows[0]["sent_by_arm"],{"right_arm":[2]*6})
        self.assertEqual(rows[1]["state"],[0]*6+[1]*6)
        self.assertEqual(rows[1]["raw"],[5]*12)
        self.assertEqual(rows[1]["limited"],[4]*12)
        self.assertEqual(rows[1]["action"],[3]*6+[2]*6)
        self.assertEqual(rows[1]["camera_age_s"]["front"],.02)
        self.assertEqual(rows[1]["video_index"],1)

    def test_no_video_and_bad_counts(self):
        path=self.dual()
        rows,summary=join_episode(path)
        self.assertFalse(any(r["paired"] for r in rows))
        self.assertEqual(summary["sent_steps"],1)
        data=load(path/"result.json")
        data["sent_by_arm"]["left_arm"]=2
        rec.save(path/"result.json",data)
        with self.assertRaisesRegex(ValueError,"sent count"):
            join_episode(path)

    def test_inventory(self):
        log=self.root/"console.jsonl"
        header=json.dumps(dict(event="operation_started",operation="run",task="sort",time=1))
        log.write_text(header+"\n"+header.replace('"run"','"check"'))
        self.assertIn("Missing Run",field.run_inventory([log],[])[0])
        self.assertEqual(field.run_inventory([log],[self.dual()]),[])

    def test_catalog_split_across_sessions(self):
        data=self.pictures()
        out=self.root.parent/"result.csv"
        with self.assertRaisesRegex(ValueError,"pending"):
            field.catalog([self.root],out)
        rec.save(self.root/"labels.json",data)
        clone=self.root.parent/"copy"
        shutil.copytree(self.root,clone)
        with self.assertRaisesRegex(ValueError,"Duplicate session"):
            field.catalog([self.root,clone],out)
        rec.save(clone/"session.json",dict(load(clone/"session.json"),id="xyz"))
        data["session"]="xyz"
        next(iter(data["labels"].values()))["split"]="test"
        rec.save(clone/"labels.json",data)
        with self.assertRaisesRegex(ValueError,"multiple splits"):
            field.catalog([self.root,clone],out)
        self.assertFalse(out.exists())
        field.catalog([self.root],out)
        self.assertIn("camera_only",out.read_text(encoding="utf-8-sig"))

    def test_no_video_hardware_fixture_scored_separately(self):
        folder=self.dual()
        rec.save(self.root/"session.json",dict(load(self.root/"session.json"),domain="hardware"))
        for n in ["config","result"]:
            path=folder/(n+".json")
            rec.save(path,dict(load(path),domain="hardware"))
        rec.save(folder/"calibration.json",dict(domain="measured"))
        events=folder/"events.jsonl"
        lines=events.read_text().splitlines()
        lines[0]=json.dumps(dict(json.loads(lines[0]),simulated=False))
        events.write_text("\n".join(lines)+"\n")
        (self.root/"official").mkdir()
        (self.root/"official"/"run.jsonl").write_text(lines[0])
        item=field.review(self.root)[0]["items"][0]
        labels={item["id"]:dict(item["label"],group="trial",result="pass",split="test")}
        rec.save(self.root/"labels.json",dict(session="abc",labels=labels))
        m,_=field.review(self.root)
        self.assertTrue(m["review_complete"])
        self.assertEqual(m["hardware_rates"]["sort"]["passed"],1)
        self.assertFalse(m["items"][0]["candidate"])

    def test_skew_color_and_stale(self):
        img=np.array([[[0,1,2]]],np.uint8)
        ports={"front":"a","right_wrist":"b"}
        with patch.object(field.time,"monotonic",return_value=10.):
            frames={"a":(9.98,img),"b":(9.99,img)}
            images,ages=field.synced_images(frames,ports,20)
            self.assertEqual(ages,{"front":20,"right_wrist":10})
            self.assertEqual(images["front"][0,0].tolist(),[2,1,0])
        now=time.monotonic()
        for a in (now-.1,now-.4):
            with self.assertRaises(ValueError):
                field.synced_images({"a":(a,img),"b":(now,img)},ports,10,.02)

    def pictures(self,kind="flow",n=1):
        images={v:np.full((480,640,3),120,np.uint8) for v in field.VIEWS}
        rec.save(self.root/"cameras.json",dict(ports=dict(zip(images,"abc")),max_skew_ms=50))
        for _ in range(n):
            field.snapshot(self.root,kind,images,dict.fromkeys(images,5),"test","camera_only")
        m,_=field.review(self.root)
        labels={i["id"]:dict(i["label"],result="keep",group="A",split="dev") for i in m["items"]}
        return dict(session="abc",labels=labels)

    def test_labels_and_zip(self):
        data=self.pictures(n=2)
        download=self.root.parent/"download.json"
        rec.save(download,data)
        field.review(self.root,download)
        m,files=field.review(self.root)
        self.assertTrue(m["review_complete"])
        self.assertTrue(all(i["candidate"] for i in m["items"]))
        self.assertIsNone(m["hardware_rates"]["lift"]["reviewed_rate"])
        path=self.root.parent/"data.zip"
        field.pack(self.root,files,path)
        with self.assertRaises(ValueError):
            field.pack(self.root,files,path)
        with ZipFile(path,"a") as z:
            z.writestr("extra.txt","extra")
        with self.assertRaises(ValueError):
            field.audit(path)
        next(iter(data["labels"].values()))["split"]="test"
        rec.save(download,data)
        with self.assertRaisesRegex(ValueError,"multiple splits"):
            field.review(self.root,download)
        rec.save(download,dict(data,session="wrong"))
        with self.assertRaisesRegex(ValueError,"another session"):
            field.review(self.root,download)
        self.assertEqual(field.review(self.root)[0],m)

    def test_calibration_rectification(self):
        data=self.pictures("calibration")
        k=np.array([[540.,0,320],[0,540,240],[0,0,1]])
        d=np.array([-.1,.03,0,0,0])
        xy=np.array([[x,y] for x in (.1,.2,.3) for y in (-.1,.1)])
        pixels=cv2.projectPoints(np.c_[xy,np.zeros(6)],np.zeros(3),np.array([-.2,0,1.]),k,d)[0]
        next(iter(data["labels"].values())).update(split="calibration",
                   truth=json.dumps(np.c_[xy,pixels.reshape(-1,2)].tolist()))
        rec.save(self.root/"labels.json",data)
        intr=self.root/"intrinsics.json"
        rec.save(intr,dict(front_K=k.tolist(),wrist_K=k.tolist(),front_dist=d.tolist()))
        out=self.root/"measurements.json"
        field.measurements(self.root,intr,out)
        rows=np.array(load(out)["table_points"])
        np.testing.assert_allclose(rows[:,2:],(xy-[.2,0])*540+[320,240],atol=1e-6)
