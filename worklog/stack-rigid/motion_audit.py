"""Check camera mounting against pre-grasp motion in recorded Stack demonstrations.

The comparison uses video observations and joint states only. It does not
fit or export robot calibration or infer the robot's task success.
"""
import argparse
import json
from pathlib import Path
import sys

import av
import numpy as np
from scipy import ndimage

from track1.arm_spec import COURSE_URDF, JOINT_NAMES
from track1.stack_demos import episodes, stages
from track1.stack_mount import nominal_wrist, PREPARED
from track1.stack_v2 import ConsoleStack
from track1.real_front import profile
from geometry_audit import _transforms


def components(frame):
    # Use a single bright connected component per color, discarding isolated
    # color speckles without filling or interpreting the printed letter.
    r, g, b = frame.transpose(2, 0, 1).astype(np.int16)
    masks = ((r > 65) & (5*r > 9*g) & (5*r > 9*b),
             (g > 65) & (g >= np.maximum(r, b)+18) & (100*g > 112*np.maximum(r, b)))
    result = []
    for mask in masks:
        labels, total = ndimage.label(mask, np.ones((3, 3)))
        if total == 0:
            result.append(None)
            continue
        sizes = np.bincount(labels.ravel())[1:]
        i = int(sizes.argmax())
        count = int(sizes[i])
        if count < 150:
            result.append(None)
            continue
        rows, cols = ndimage.find_objects(labels)[i]
        result.append([cols.start, rows.start, cols.stop, rows.stop, count])
    return result


def extract(root):
    info = json.loads((root/"meta/info.json").read_text())
    assert info["fps"] == 30
    view = "observation.images.wrist"
    index = "videos/" + view + "/"
    requests, table = {}, {}
    for i, row, states, actions in episodes(root):
        event = stages(states, actions)
        if not event:
            continue
        path = root / info["video_path"].format(video_key=view, chunk_index=row[index+"chunk_index"],
                                               file_index=row[index+"file_index"])
        start = round(30*row[index+"from_timestamp"])
        table[i] = {}
        # Sample the approach up to 0.2 s before detected closure.
        for tick in range(0, event["close"]-5, 3):
            requests.setdefault(path, {})[start+tick] = (i, tick)
    for path, wanted in requests.items():
        with av.open(str(path)) as container:
            for frame in container.decode(video=0):
                when = round(frame.time*30)
                if when in wanted:
                    i, tick = wanted.pop(when)
                    table[i][tick] = components(frame.to_ndarray(format="rgb24"))
        assert not wanted, path
    return table


def make_controller():
    from joint_units import SINGLE_LIMITS_DEG
    file = COURSE_URDF.parents[2]/"calibration/robot_joints/eai-robot-right-follower-arm.json"
    cal = json.loads(file.read_text())
    span = np.array([cal[k]["range_max"]-cal[k]["range_min"] for k in JOINT_NAMES[:5]])
    scale = np.r_[span*360/4095/200, 1.]
    cfg = dict(profile("stack"), wrist_K=[[515, 0, 320],[0, 515, 240],[0, 0, 1]],
               recorded_view="stack", rigid_tracking=True, cross_view=True,
               wrist_from_tip=nominal_wrist(PREPARED), offline_only=True)
    return ConsoleStack(PREPARED, cfg, scale, SINGLE_LIMITS_DEG), scale


def midpoint(box):
    return .5*(np.array(box[:2])+box[2:4])


def visible(box):
    return box is not None and box[4] >= 800


def interior(box):
    return visible(box) and box[0] >= 5 and box[1] >= 5 and box[2] <= 635 and box[3] <= 475


def directions(series, tip, front_xy, cameras, focal):
    times = [t for t, pair in series.items() if all(map(visible, pair))
             and np.linalg.norm(midpoint(pair[0])-midpoint(pair[1])) >= 50]
    if not times or front_xy is None:
        return None
    delta = front_xy[1] - front_xy[0]
    uv = np.array([[midpoint(b) for b in series[t]] for t in times])
    lines = np.concatenate([(uv-[320,240])/focal, np.ones((len(times), 2, 1))], axis=2)
    degrees = []
    keep = np.ones(len(times), bool)
    for cam in cameras:
        # Equal-height intersections share the camera center and height.
        # Both cancel in the direction vector. This cannot measure a baseline.
        rays = lines @ cam[:, :3] @ tip[times, :3, :3].transpose(0, 2, 1)
        keep &= (rays[:, :, 2] < -.1).all(1)
        hits = rays[:, :, :2] / -rays[:, :, 2:]
        direction = hits[:, 1] - hits[:, 0]
        cos = (direction @ delta) / np.linalg.norm(delta) / np.linalg.norm(direction, axis=-1)
        degrees.append(np.degrees(np.arccos(np.clip(cos, -1., 1.))))
    if keep.any():
        return np.r_[keep.sum(), np.median(np.stack(degrees)[:, keep], axis=1)]


def drift(series, tip, cameras, focal, width=.03):
    # Rough scale from apparent box size. This is a consistency proxy, not
    # measured depth. Include a second width to check scale sensitivity.
    times = [t for t, pair in series.items() if interior(pair[0])]
    if len(times) < 3:
        return None
    transforms = tip[times]
    if np.max(np.linalg.norm(transforms[:, :3, 3]-transforms[0, :3, 3], axis=1)) < .015:
        return None
    roi = np.array([series[t][0] for t in times])
    uv = .5*(roi[:, :2]+roi[:, 2:4])
    pixels = (roi[:, 2:4]-roi[:, :2]).mean(1)
    points = np.column_stack([uv-[320.,240.], np.full(len(times), focal)])*(width/pixels)[:, None]
    errors = []
    for cam in cameras:
        in_tool = (points-cam[:, 3]) @ cam[:, :3]
        world = np.einsum("ijk,ik->ij", transforms[:, :3, :3], in_tool)+transforms[:, :3, 3]
        distance = np.linalg.norm(world[:, None, :]-world[None, :, :], axis=2)
        errors.append(np.median(distance[np.triu_indices(len(times), k=1)])*1000)
    return np.r_[len(times), errors]


def summarize(rows):
    grouped = np.stack([r for r in rows if r is not None])
    values = grouped[:, 1:]
    return dict(episodes=len(values), samples=int(grouped[:, 0].sum()),
                median=np.median(values, axis=0).round(3).tolist(),
                corrected_better_than_original=int(np.sum(values[:, 3] < values[:, 0])))


def main(args):
    sys.path.insert(0, str(args.console.resolve()/"scripts"))
    from joint_units import normalized_to_degrees
    from recorded import images
    from hashlib import sha256
    from track1.stack_mount import CORRECTED_SHA, ORIGINAL_SHA
    for path, digest in ((COURSE_URDF, ORIGINAL_SHA), (PREPARED, CORRECTED_SHA)):
        assert sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == digest
    if args.cache and args.cache.exists():
        features = json.loads(args.cache.read_text())
        features = {int(i): {int(t): v for t, v in times.items()} for i, times in features.items()}
    else:
        features = extract(args.data)
        if args.cache:
            with args.cache.open("x") as stream:
                json.dump(features, stream, separators=(",", ":"))
    controller, scale = make_controller()
    rows = {i: (row, q, stages(q, a)) for i, row, q, a in episodes(args.data)}
    assert set(features) == {i for i, (_, _, event) in rows.items() if event}
    poses, centers = {}, {}
    for i, _, frame in images(args.data, rows, "front"):
        if i not in features:
            continue
        _, q, event = rows[i]
        assert sorted(features[i]) == list(range(0, event["close"]-5, 3))
        angles = normalized_to_degrees(q, scale)[:, :5].astype(float)
        poses[i] = _transforms(controller.frames, controller.tip_frame, np.deg2rad(angles))
        rgb = controller.rectify["front"](frame)
        xy = [controller.locator.locate(rgb, color, max_residual_px=10) for color in ("red", "green")]
        centers[i] = None if any(x is None for x in xy) else np.array(xy)
    old, fixed = nominal_wrist(COURSE_URDF), nominal_wrist(PREPARED)
    cameras = [old, np.diag([-1,1,1]) @ old, np.diag([-1,-1,1]) @ old, fixed]
    report = dict(episodes=len(rows), event_windows=len(features), frames=sum(map(len, features.values())),
                  variants=["original", "horizontal_flip", "image_turn", "corrected"], tests={})
    for focal in (430, 515, 612):
        values = [directions(v, poses[i], centers[i], cameras, focal) for i, v in features.items()]
        stats = summarize(values)
        subset = np.stack([r for r in values if r is not None])
        stats["within_90_deg"] = (subset[:, 1:] < 90).sum(axis=0).tolist()
        stats["at_least_3_frames"] = summarize(r for r in subset if r[0] >= 3)
        report["tests"][focal] = dict(direction_deg=stats)
        for mm in (30, 38):
            report["tests"][focal][f"drift_mm_assuming_{mm}"] = summarize(
                drift(v, poses[i], cameras, focal, mm/1000) for i, v in features.items())
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("console", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--cache", type=Path, help="Local per-frame bounding box cache for this dataset")
    main(parser.parse_args())
