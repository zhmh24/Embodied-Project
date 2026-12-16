"""Exercise the actual course V2 adapter without opening a device."""
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("console", type=Path)
parser.add_argument("data", type=Path)
args = parser.parse_args()
sys.path.insert(0, str(args.console.resolve())+"/robot_console/scripts")
from policy_adapter import PolicyFileAdapter
from joint_units import degrees_to_normalized, normalized_to_degrees
from track1.stack_demos import episodes, stages
from track1.stack_v2_profile import fit

root = Path(__file__).resolve().parents[2]
profile = json.loads((root/"track1/stack_v2_profile.json").read_text())
assert fit(args.data) == profile
scale = np.r_[np.array([2558, 2318, 2227, 2380, 4095]) * (360/4095/200), 1.]
adapter = PolicyFileAdapter(root/"stack_v2_policy.py")
# Synthetic overhead view, intentionally NOT a physical camera calibration.
k = [[570.,0,320],[0,570.,240],[0,0,1]]
fixture = dict(front_K=k, wrist_K=k, offline_only=True,
               front_from_base=[[1,0,0,-.22],[0,-1,0,0],[0,0,-1,.46]])
folder = root/"runs"/"v2-tests"
folder.mkdir(exist_ok=True, parents=True)
path = folder/"synthetic-only.json"
path.write_text(json.dumps(fixture))
os.environ["STACK_V2_CALIBRATION"] = str(path)


def reset():
    adapter.reset("stack", normalized=True)
    adapter.set_normalized_scales({"right_arm": scale})
    return adapter.policy


def rejected(call):
    try:
        call()
    except (RuntimeError, ValueError):
        return
    raise AssertionError("Expected rejection")


def obs(q, front):
    return dict(task=dict(prompt="stack the red cube on the green cube"),
                state=dict(right_arm=q), images=dict(front=front, wrist=np.zeros_like(front)))


blank = np.zeros((480,640,3),np.uint8)
start = degrees_to_normalized(np.array([3.14,-93.87,92.35,71.37,3.92,22.72]), scale)
adapter.reset("stack", normalized=False)
rejected(lambda: adapter.get_action(obs(start, blank)))
adapter.reset("stack", normalized=True)
rejected(lambda: adapter.get_action(obs(start, blank)))
rejected(lambda: adapter.set_normalized_scales({"right_arm": np.zeros(6)}))
p = reset()
rejected(lambda: adapter.get_action(obs(start, blank)))
p = reset()
rejected(lambda: adapter.get_action(obs(start*np.nan, blank)))
assert "sapien" not in sys.modules
print("Passed official file loading, mode, scale, missing RGB target and NaN checks")

n = ticks = paired = 0
counts = np.zeros((2,4), dtype=int)
for i, _, q, a in episodes(args.data):
    native = q.astype(np.float32)
    back = degrees_to_normalized(normalized_to_degrees(native, scale), scale)
    err = abs(back[:, :5]-native[:, :5]) * scale[:5] * 4095/360
    ticks = max(ticks, float(err.max()))
    assert np.array_equal(back[:,5], native[:,5])
    n += len(q)
    if i % 5 != 4:
        continue
    r = stages(q,a)
    if not r:
        continue
    paired += 1
    c,u = r["close"],r["release"]
    p.controller.held_ticks = 0
    for t, state in enumerate(q):
        p.controller.record_width(state[5])
        held = p.controller._has_grip(state)
        raw = profile["band"][0] <= state[5] <= profile["band"][1]
        if c+6 <= t < u-6:
            counts[0, 0 if raw else 1] += 1
            counts[1, 0 if held else 1] += 1
        if t < c-12 or t > u+12:
            counts[0, 2 if raw else 3] += 1
            counts[1, 2 if held else 3] += 1
print("frames / worst round-trip ticks / replay episodes / TP FN FP TN", n, ticks, paired, counts)
assert counts[1,1] == 0 and counts[1,2] < counts[0,2]
assert n == 24883 and ticks < 1.01 and paired == 19

from scipy.spatial import ConvexHull
rows, cols = np.mgrid[:480,:640]


def scene(controller, red, green):
    image = blank.copy()
    loc = controller.locator
    for channel, xy in enumerate((red, green)):
        uv = loc._project(loc.corners + [*xy,0], loc.intrinsics, loc.world_to_camera)
        mask = np.ones((480,640),bool)
        for a,b,c in ConvexHull(uv).equations:
            mask &= (cols+.5)*a+(rows+.5)*b+c <= 0
        image[mask,channel] = 220
    return image


def run(red, green, grasp=True, supported=True):
    p = reset()
    image = scene(p.controller, red, green)
    q = start.copy()
    phases = []
    support = None
    previous = start
    for t in range(700):
        target = adapter.get_action(obs(q, image))
        assert target.shape == (6,) and np.isfinite(target).all()
        assert max(abs(target[:5])) <= 100 and 0 <= target[5] <= 100
        assert max(abs(np.deg2rad((target[:5]-previous[:5])*scale[:5]))) <= .05001
        assert abs(target[5]-previous[5]) <= 1.501
        previous = target
        if p.finished:
            assert (p.hold is None) == (p.phase == "retreat")
            np.testing.assert_array_equal(target, adapter.get_action(obs(q, image)))
            break
        if not phases or phases[-1] != p.phase:
            phases.append(p.phase)
        q = target.copy()
        if grasp and p.phase in ("close","lift","carry","align_above","seat","settle"):
            q[5] = profile["width"]
        # Keep the synthetic support surface stationary after the first seat tick.
        if supported and (p.phase == "seat" or (p.phase == "settle" and supported != "transient")):
            if support is None:
                support = q[:5].copy()
            q[:5] = support
    assert p.finished
    print(red, green, t, phases)
    return phases


for xy in [[.20,-.04],[.23,-.04],[.18,-.04]]:
    assert run(xy, [.24,.05])[-1] == "retreat"
assert run([.20,-.04],[.24,.05],False)[-1] == "close"
assert run([.20,-.04],[.24,.05],supported=False)[-1] == "seat"

# The optional tracker must never silently consume an assumed wrist mount.
# These are synthetic intrinsics and a synthetic transform, for tests only.
path.write_text(json.dumps(dict(fixture, rigid_tracking=True)))
rejected(reset)
path.write_text(json.dumps(dict(fixture, rigid_tracking="false")))
rejected(reset)
path.write_text(json.dumps(dict(fixture, rigid_tracking=True, cross_view=True,
                                wrist_from_tip=np.eye(3, 4).tolist())))
tracked = reset()
assert tracked.controller.rigid_tracking and not tracked.controller.rescan_home
# A transient that disappears during settle must not authorize release.
assert "release" not in run([.20,-.04],[.24,.05],supported="transient")
assert run([.20,-.04],[.24,.05])[-1] == "retreat"
assert run([.20,-.04],[.24,.05],False)[-1] == "close"
assert run([.20,-.04],[.24,.05],supported=False)[-1] == "seat"
path.write_text(json.dumps(fixture))
assert not reset().controller.rigid_tracking

from fit_camera import estimate
from track1.stack_v2 import Rectifier
from scipy.spatial.transform import Rotation
for tilt in [0, 20, 45]:
    rotation = Rotation.from_euler("x", 180-tilt, degrees=True).as_matrix()
    ex = np.column_stack([rotation, [0,0,.46]-rotation @ [.22,0,0]])
    xyz = np.array([[x,y,0.] for x in [.15,.22,.31] for y in [-.08,0,.08]])
    uv = p.controller.locator._project(xyz,np.asarray(k),ex)
    measured = np.c_[xyz[:,:2],uv]
    fitted, residual = estimate(k, measured)
    np.testing.assert_allclose(fitted, ex, atol=1e-6)
    measured[0,2] += 15
    rejected(lambda: estimate(k, measured))
image = scene(p.controller,[.2,-.04],[.24,.05])
np.testing.assert_array_equal(Rectifier(np.array(k), np.zeros(5))(image), image)
image[0,0,0] = 255
assert p.controller.locator._bounds(image,"red")[0] > 100
print("Passed tilted-camera recovery, outlier rejection, identity remap and red speckle checks")
