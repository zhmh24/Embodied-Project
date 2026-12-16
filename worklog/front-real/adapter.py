"""Generate one action per recorded reset. No hardware, wrist control or playback."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
from collections import Counter
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from console_simulation import SIMULATED_SPANS
from policy_adapter import PolicyFileAdapter
from track1.arm_spec import JOINT_NAMES
from track1.real_front import profile, identify

root = Path("runs/front-real")
scales = {k:np.r_[np.array(v)*360/4095/200,1.] for k,v in SIMULATED_SPANS.items()}
follower = root/"offline-follower.json"
follower.write_text(json.dumps({k:dict(range_min=0,range_max=n)
                                for k,n in zip(JOINT_NAMES,SIMULATED_SPANS["right_arm"])}))
os.environ["LIFT_V2_FOLLOWER"] = str(follower)
for task,prompt in [("lift","lift the cube"),("sort","sort the cubes by color"),
                    ("stack","stack the red cube on the green cube")]:
    policy = PolicyFileAdapter(Path("stack_v2_policy.py" if task=="stack" else "lift_sort_v2_policy.py").resolve())
    table = pq.read_table(Path(sys.argv[1])/task/"data",columns=["episode_index","frame_index","observation.state"])
    starts = {row["episode_index"]:np.asarray(row["observation.state"]) for row in
              table.filter(table["frame_index"].combine_chunks().to_numpy()==0).to_pylist()}
    counts = Counter()
    for idx,state in sorted(starts.items()):
        rgb = np.array(Image.open(root/task/f"{idx:03d}.png"))
        try:
            key = identify(rgb,task)
            cfg = dict(profile(key),recorded_view=key)
            if task=="stack":
                # Placeholder unused until after the first approach. Never deploy.
                cfg["wrist_K"] = [[515,0,320],[0,515,240],[0,0,1]]
            cam = root/"offline-only.json"
            cam.write_text(json.dumps(cfg))
            os.environ[task.upper()+"_V2_CALIBRATION"] = str(cam)
            policy.reset(task,normalized=True)
            if task!="lift":
                policy.set_normalized_scales(scales)
            joints = {"right_arm":state[-6:]}
            if task=="sort":
                joints["left_arm"] = state[:6]
            obs = dict(images=dict(front=rgb,wrist=np.zeros_like(rgb)),state=joints,task=dict(prompt=prompt))
            with contextlib.redirect_stdout(io.StringIO()):
                target = policy.get_action(obs,strict=True)
            assert target.shape==state.shape and np.isfinite(target).all() and abs(target).max()<=100
            counts["approach"]+=1
        except (RuntimeError,ValueError) as exc:
            counts[str(exc)]+=1
            print(task,idx,exc,flush=True)
    print(task,counts,flush=True)
