"""Audit recorded Stack images and the V2 first action. Never connects to a robot."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import sys

import av
import numpy as np
from scipy import ndimage

from track1.arm_spec import COURSE_URDF, CUBE_HALF, JOINT_NAMES
from track1.real_front import profile
from track1.stack_demos import episodes, stages
from geometry_audit import cross_validate, final_red_estimator, stationary_center


def images(root, recordings, view, *, compare_events=False):
    """Decode shards once, matching frame timestamps from LeRobot metadata."""
    info = json.loads((root / "meta/info.json").read_text())
    key = "observation.images." + view
    prefix = "videos/" + key + "/"
    files = {}
    for i, (row, _, events) in recordings.items():
        if view == "front":
            indices = {"start": 0}
            if compare_events and events and row["length"] - events["release"] >= 7:
                indices.update({f"last_{j}": row["length"]-j for j in (1, 4, 7)})
        elif events:
            c, u = events["close"], events["release"]
            indices = {"close": c+6, "carry": (c+u)//2, "seat": u-6}
            if compare_events and c >= 4 and u+4 < row["length"]:
                indices.update(before=c-4, after=u+4)
        else:
            continue
        shard = root / info["video_path"].format(video_key=key, chunk_index=row[prefix+"chunk_index"],
                                                 file_index=row[prefix+"file_index"])
        origin = round(row[prefix+"from_timestamp"] * info["fps"])
        for name, t in indices.items():
            assert 0 <= t < row["length"]
            files.setdefault(shard, {}).setdefault(origin+t, []).append((i, name))
    for shard, requested in files.items():
        with av.open(str(shard)) as reader:
            for frame in reader.decode(video=0):
                tick = round(frame.time * info["fps"])
                if tick in requested:
                    rgb = frame.to_ndarray(format="rgb24")
                    for i, name in requested.pop(tick):
                        yield i, name, rgb
        assert not requested, (shard, len(requested))


def wrist_outline(rgb):
    """Report horizontal midpoint, top and width in pixels, without using a camera model."""
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    other = np.maximum(green, blue)
    mask = (red > 55) & (red > 1.45*other) & (red-other > 38)
    labels, count = ndimage.label(mask, np.ones((3, 3)))
    if not count:
        return None
    largest = 1 + np.argmax(np.bincount(labels.ravel())[1:])
    y, x = np.where(ndimage.binary_fill_holes(labels == largest))
    if len(x) < 120:
        return None
    top = np.percentile(y, 1)
    band = x[(y >= top+15) & (y < top+25)]
    if len(band) < 40:
        return None
    left, right = np.percentile(band, [1, 99])
    return np.array([(left+right)/2, top, right-left])


def audit(args):
    sys.path.insert(0, str(args.console.resolve() / "scripts"))
    from joint_units import normalized_to_degrees
    from policy_adapter import PolicyFileAdapter

    root = Path(__file__).resolve().parents[2]
    recordings = {i: (row, q, stages(q, a)) for i, row, q, a in episodes(args.data)}
    file = COURSE_URDF.parents[2] / "calibration/robot_joints/eai-robot-right-follower-arm.json"
    cal = json.loads(file.read_text())
    spans = np.array([cal[k]["range_max"]-cal[k]["range_min"] for k in JOINT_NAMES])
    scale = np.r_[spans[:5] * 360/4095/200, 1.]
    states = np.vstack([q for _, q, _ in recordings.values()])
    ticks = (states + np.array([100]*5+[0])) * spans / np.array([200]*5+[100])
    worst = float(np.max(abs(ticks - np.rint(ticks))))
    assert worst < .001, "Recording encoding differs from the reference follower"

    # Never load this fixture for movement. We only request the very first
    # action, before the controller has consumed any wrist observation.
    folder = root / "runs/stack-rigid/offline"
    folder.mkdir(parents=True, exist_ok=True)
    config = dict(profile("stack"), recorded_view="stack", offline_only=True,
                  wrist_from_tip=np.eye(3,4).tolist(),
                  wrist_K=[[515,0,320],[0,515,240],[0,0,1]])
    configs = []
    for enabled in (False, True):
        dst = folder / ("tracked-test-only.json" if enabled else "original-test-only.json")
        dst.write_text(json.dumps(dict(config, rigid_tracking=enabled, cross_view=True)))
        configs.append(dst)
    adapter = PolicyFileAdapter(root / "stack_v2_policy.py")
    rejected = [[], []]
    errors = []
    anchors = {}
    outside = {}
    last = {}
    estimate_final = final_red_estimator() if args.compare_events else None
    for i, name, rgb in images(args.data, recordings, "front", compare_events=args.compare_events):
        if name != "start":
            estimate = estimate_final(rgb)
            if estimate is not None:
                last.setdefault(i, []).append(estimate)
            continue
        _, q, events = recordings[i]
        for k, camera in enumerate(configs):
            os.environ["STACK_V2_CALIBRATION"] = str(camera)
            adapter.reset("stack", normalized=True)
            adapter.set_normalized_scales({"right_arm": scale})
            obs = dict(images=dict(front=rgb, wrist=np.zeros_like(rgb)), state=dict(right_arm=q[0]),
                       task=dict(prompt="stack the red cube on the green cube"))
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    target = adapter.get_action(obs, strict=True)
            except RuntimeError as exc:
                if "No Stack pickup plan" not in str(exc):
                    raise
                rejected[k].append(i)
                continue
            assert adapter.policy.phase == "approach"
            assert target.shape == (6,) and np.isfinite(target).all() and abs(target).max() <= 100
            if k == 1 and events:
                # Model consistency diagnostic only. Human grasps can differ
                # from the policy and a recorded 2D fit is not ground truth.
                p = adapter.policy.controller
                joints = normalized_to_degrees(q[events["close"] + 3], scale)
                tip = p._tip_transform(np.deg2rad(joints[:5].astype(float)))
                nominal = tip @ [-p.pickup_offset_m, 0, p.pickup_height_m - CUBE_HALF, 1]
                delta = nominal[:3] - np.r_[p.pickup_xy, CUBE_HALF]
                errors.append(delta * 1000)
                # Use temporally matched frames six ticks inside the two events.
                pair = q[[events["close"]+6, events["release"]-6]]
                measured = normalized_to_degrees(pair, scale)[:, :5].astype(float)
                centers = [[*p.pickup_xy, CUBE_HALF], [*p.goal_xy, 3*CUBE_HALF]]
                anchors[i] = (measured, centers)
                if args.compare_events and events["close"] >= 4 and events["release"]+4 < len(q):
                    pair = q[[events["close"]-4, events["release"]+4]]
                    outside[i] = (normalized_to_degrees(pair, scale)[:, :5].astype(float), centers)
    wrist = {}
    for i, label, image in images(args.data, recordings, "wrist", compare_events=args.compare_events):
        wrist.setdefault(i, {})[label] = wrist_outline(image)
    good = np.array([[obs[name] for name in ("close", "carry", "seat")]
                     for obs in wrist.values()
                     if all(obs.get(name) is not None for name in ("close", "carry", "seat"))])
    report = dict(episodes=len(recordings), frames=len(states),
                  max_fractional_tick=worst, first_action_rejected=rejected,
                  wrist_event_windows=len(wrist), valid_wrist_triplets=len(good),
                  wrist_carry_median_midpoint_top_width_px=np.median(good[:,1], 0).tolist(),
                  wrist_median_midpoint_top_width_range_px=np.median(np.ptp(good,axis=1),0).tolist(),
                  nominal_grasp_comparisons=len(errors),
                  nominal_grasp_median_delta_mm=np.median(errors, 0).round(3).tolist(),
                  nominal_grasp_median_distance_mm=round(float(np.median(np.linalg.norm(errors, axis=1))),3))
    report["geometry_proxy"] = cross_validate(adapter.policy.controller, anchors, wrist)
    if args.compare_events:
        visible = {i: dict(close=obs.get("before"), seat=obs.get("after"))
                   for i, obs in wrist.items()}
        controller = adapter.policy.controller
        report["open_jaw_proxy"] = cross_validate(controller, outside, visible)
        original, updated = {}, {}
        for i, (measured, centers) in outside.items():
            center = stationary_center(last.get(i, []))
            if center is None:
                continue
            original[i] = (measured, centers)
            updated[i] = (measured, [centers[0], [*center, 3*CUBE_HALF]])
        report["stable_subset_original_goal"] = cross_validate(controller, original, visible)
        report["stable_subset_final_red"] = cross_validate(controller, updated, visible)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("console", type=Path, help="Path to the V2 robot_console directory")
    parser.add_argument("data", type=Path, help="Path to the LeRobot eai/stack directory")
    parser.add_argument("--compare-events", action="store_true",
                        help="Compare free and held frames and a final-image anchor (diagnostics only)")
    audit(parser.parse_args())
