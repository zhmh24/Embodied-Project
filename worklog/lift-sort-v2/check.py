"""Offline V2 adapter test. Synthetic observations and joint feedback only."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from policy_adapter import PolicyFileAdapter
from joint_units import degrees_to_normalized
from track1.arm_spec import JOINT_NAMES

root = Path(__file__).resolve().parents[2]
spans = {"left_arm":[2559,2369,2214,2273,4095], "right_arm":[2558,2318,2227,2380,4095]}
scales = {s:np.r_[np.array(v)*360/4095/200, 1.] for s,v in spans.items()}
home = {"left_arm":[-4.34,-93.55,91.68,70.69,-2.18,14.37],
        "right_arm":[8.83,-87.42,89.96,70.31,3.60,22.48]}


def test(folder, task, empty=False, stuck=False, visual=False):
    dual = task == "sort"
    sides = list(home) if dual else ["right_arm"]
    cam = folder/"cam.json"
    k = [[600,0,320],[0,600,240],[0,0,1]]
    t = [[1,0,0,-.23],[0,-1,0,.179 if dual else 0],[0,0,-1,.5]]
    cam.write_text(json.dumps(dict(front_K=k, front_from_base=t, visual_feedback=visual)))
    os.environ[task.upper()+"_V2_CALIBRATION"] = str(cam)
    policy = PolicyFileAdapter(root/"lift_sort_v2_policy.py")
    policy.reset(task, normalized=True)
    if dual:
        policy.set_normalized_scales(scales)
    p = policy.policy
    rgb = np.zeros((480,640,3),dtype=np.uint8)
    loc = p.arms["right"].locator
    for x,y,c in ([(.23,.14,0),(.23,.218,1)] if dual else [(.23,0.,0)]):
        a,b,u,v = np.rint(loc._projected_bounds(loc.corners+[x,y,0])).astype(int)
        rgb[b:v,a:u,c] = 220
    start = home if dual else {"right_arm":[8.16,-89.46,88.48,71.62,7.98,22.41]}
    state = {s:degrees_to_normalized(start[s],scales[s]) for s in sides}
    obs = dict(images={"front":rgb},state=state, task=dict(prompt="sort the cubes by color" if dual else "lift the cube"))
    phases = []
    prev = np.concatenate(list(state.values()))
    for step in range(1350):
        target = policy.get_action(obs,strict=True)
        assert target.shape == prev.shape and np.max(abs(target)) <= 100
        for s,row,old in zip(sides,target.reshape(-1,6),prev.reshape(-1,6)):
            assert np.max(abs(row[:5]-old[:5])*scales[s][:5]) < 2.88
            assert abs(row[5]-old[5]) <= 1.501
            q = row.copy()
            if p.phase.startswith(s.split("_")[0]) and not empty:
                width = 28 if s=="left_arm" else 31
                if p.phase.endswith(("close","lift","carry","lower")):
                    q[5] = max(width,q[5])
                if p.phase.endswith("release"):
                    # Delay the feedback by the equivalent of two 1.5% ticks.
                    q[5] = width if stuck else max(width, q[5]-3.)
            state[s] = q
        if not phases or phases[-1]!=p.phase:
            phases.append(p.phase)
        prev = target
        if p.done:
            print(task,step,phases)
            assert phases[-1] == ("left_park" if dual else "right_lift")
            if dual and visual:
                for side in ("left", "right"):
                    assert phases.index(side+"_clear")+1 == phases.index(side+"_retreat")
            return
    raise AssertionError("Timeout")


with TemporaryDirectory() as d:
    folder = Path(d)
    follower = folder/"cal.json"
    follower.write_text(json.dumps({j:dict(range_min=0,range_max=n) for j,n in zip(JOINT_NAMES,spans["right_arm"])}))
    os.environ["LIFT_V2_FOLLOWER"] = str(follower)
    for task in ("lift","sort"):
        test(folder,task)
        test(folder, task, visual=True)
        try:
            test(folder,task,empty=True)
        except RuntimeError as e:
            assert "grasp" in str(e) or "after close" in str(e)
        else:
            raise AssertionError("Missed empty grasp")
    try:
        test(folder,"sort",stuck=True,visual=True)
    except RuntimeError as e:
        assert "release" in str(e)
    else:
        raise AssertionError("Missed stuck release")
