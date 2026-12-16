"""Replay front RGB and encoder starts from all three tasks through the V2 adapter.

Only the approach can be checked without making up the next observation.
No files in the console or dataset are modified. No robot connection is made.
"""
import argparse
from collections import Counter
import contextlib
import csv
import io
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pyarrow.parquet as pq

from track1.arm_spec import COURSE_URDF, JOINT_NAMES
from track1.real_front import identify, profile
from track1.stack_mount import nominal_wrist, stack_urdf


ROOT = Path(__file__).resolve().parents[2]
PROMPTS = {"lift": "lift the cube", "stack": "stack the red cube on the green cube",
           "sort": "sort the cubes by color"}


def encoders(task, data):
    sides = ("left", "right") if task == "sort" else ("right",)
    keys = [((side+"_") if task == "sort" else "")+joint+".pos" for side in sides for joint in JOINT_NAMES]
    assert json.loads((data/"meta/info.json").read_text())["features"]["observation.state"]["names"] == keys
    table = pq.read_table(data/"data", columns=["episode_index", "frame_index", "observation.state"])
    q = np.asarray(table["observation.state"].to_pylist())
    folder = COURSE_URDF.parents[2] / "calibration/robot_joints"
    scales = {}
    for index, side in enumerate(sides):
        name = f"eai-robot-bi-follower_{side}" if task == "sort" else "eai-robot-right-follower-arm"
        path = folder/(name+".json")
        config = json.loads(path.read_text())
        span = np.array([config[k]["range_max"]-config[k]["range_min"] for k in JOINT_NAMES])
        block = q[:, 6*index:6*(index+1)]
        positions = (block + [100, 100, 100, 100, 100, 0])
        ticks = positions*span/[200, 200, 200, 200, 200, 100]
        assert np.max(abs(ticks-np.rint(ticks))) < .001, (task, side, "unexpected calibration range")
        scales[side+"_arm"] = np.r_[span[:5]*360/4095/200, 1.]
        if task == "lift":
            os.environ["LIFT_V2_FOLLOWER"] = str(path)
    print(task, len(q), "frames consistent with reference spans")
    starts = table.filter(table["frame_index"].combine_chunks().to_numpy() == 0).to_pylist()
    assert len(starts) == (50 if task == "lift" else 100)
    return scales, {r["episode_index"]: np.array(r["observation.state"], np.float32) for r in starts}


def evaluate(args):
    from policy_adapter import PolicyFileAdapter
    os.environ["STACK_V2_URDF"] = os.environ["TRACK1_V2_URDF"] = str(stack_urdf())
    for task, prompt in PROMPTS.items():
        adapter = PolicyFileAdapter(ROOT/("stack_v2_policy.py" if task == "stack" else "lift_sort_v2_policy.py"))
        scales, starts = encoders(task, args.data/task)
        counts = Counter()
        assert sorted(starts) == list(range(len(starts)))
        for i, q in sorted(starts.items()):
            with Image.open(args.frames/task/f"{i:03d}.png") as frame:
                rgb = np.asarray(frame)
            view, phase, note = "", "", ""
            try:
                view = identify(rgb, task)
                cfg = dict(profile(view), recorded_view=view, offline_only=True)
                if getattr(args, "robust", False):
                    cfg.update(auto_table=True, visual_feedback=True)
                if task == "stack":
                    # Neither wrist geometry nor wrist pixels are consulted
                    # before the first approach. Always flag this file offline.
                    cfg.update(wrist_K=[[515, 0, 320],[0, 515, 240],[0, 0, 1]],
                               wrist_from_tip=nominal_wrist(stack_urdf()).tolist(),
                               cross_view=True, rigid_tracking=True)
                path = args.output / (view+"-offline.json")
                if not path.exists():
                    path.write_text(json.dumps(cfg))
                os.environ[task.upper()+"_V2_CALIBRATION"] = str(path)
                adapter.reset(task, normalized=True)
                if task != "lift":
                    adapter.set_normalized_scales(scales)
                joints = {"right_arm": q[-6:]}
                if task == "sort":
                    joints["left_arm"] = q[:6]
                obs = dict(images=dict(front=rgb, wrist=np.zeros_like(rgb)), state=joints, task=dict(prompt=prompt))
                with contextlib.redirect_stdout(io.StringIO()):
                    target = adapter.get_action(obs, strict=True)
                assert target.shape == q.shape and np.isfinite(target).all()
                assert abs(target).max() <= 100 and np.all(target[5::6] >= 0)
                phase = adapter.policy.phase
                assert phase in ("approach", "right_approach"), phase
            except (RuntimeError, ValueError) as exc:
                note = str(exc)
                print(task, i, note)
            counts[bool(phase)] += 1
            yield dict(task=task, episode=i, view=view, first_phase=phase, failure=note)
        print(task, "approach", counts[True], "of", len(starts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("console", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", type=Path, default=ROOT/"runs/front-real")
    parser.add_argument("--robust", action="store_true", help="Check tape and visual feedback flags")
    ns = parser.parse_args()
    sys.path.insert(0, str(ns.console.resolve() / "scripts"))
    ns.output.mkdir(parents=True, exist_ok=False)
    rows = list(evaluate(ns))
    with (ns.output/"starts.csv").open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
