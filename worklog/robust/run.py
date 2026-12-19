"""Run the official normalized V2 adapter against a simulation-only scene worker."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image

from joint_units import degrees_to_normalized
from policy_adapter import PolicyFileAdapter
from track1.arm_spec import COURSE_URDF, JOINT_NAMES, TARGET_DELTA_LIMIT
from track1.real_front import profile
from track1.stack_mount import stack_urdf, nominal_wrist

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = dict(lift="lift the cube", stack="stack the red cube on the green cube",
               sort="sort the cubes by color")


class Worker:
    def __init__(self, task, script):
        cmd = (["sh", str(script), task] if script else
               [sys.executable, "-u", str(Path(__file__).with_name("scene.py")), task, str(stack_urdf())])
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def call(self, op, **request):
        self.proc.stdin.write((json.dumps(dict(op=op, **request), allow_nan=False)+"\n").encode())
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise ConnectionError("Simulator closed before replying")
        return json.loads(line)

    def images(self, names):
        lengths = self.call("images", names=names)["lengths"]
        return {name: np.asarray(Image.open(io.BytesIO(self.proc.stdout.read(n))))
                for name, n in zip(names, lengths, strict=True)}

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait(timeout=30):
            raise RuntimeError("Simulator exited with an error")


class Encoders:
    """Reference *ranges*. Jaw angle vs percent is only a synthetic approximation."""
    def __init__(self, task):
        self.sides = ("left", "right") if task == "sort" else ("right",)
        spans, jaws, angles = [], [], []
        for side in self.sides:
            name = f"eai-robot-bi-follower_{side}" if task == "sort" else "eai-robot-right-follower-arm"
            path = COURSE_URDF.parents[2]/"calibration/robot_joints"/(name+".json")
            data = json.loads(path.read_text())
            spans.append([data[j]["range_max"]-data[j]["range_min"] for j in JOINT_NAMES])
            if task == "lift":
                os.environ["LIFT_V2_FOLLOWER"] = str(path)
            close, width, opened = (2., 28., 40.) if side == "left" else (20.5, 31., 46.)
            if task == "stack":
                p = json.loads((ROOT/"track1/stack_v2_profile.json").read_text())
                close, width, opened = p["close"], p["width"], p["approach"]
            # Separate torque settings yield different compressed jaw angles.
            # Frozen on a disjoint nominal calibration set, never on test seeds.
            angle = {"lift": .32, "stack": .22, "sort": .30 if side == "left" else .28}[task]
            angles.append([0., angle, .6, 1.])
            if task != "stack":
                close = 14.3 if side == "left" else 21.6
            jaws.append([close, width, opened, opened + .4*(opened-width)/(.6-angle)])
        self.spans = np.asarray(spans, dtype=float)
        self.percent = jaws
        self.angle = angles
        self.scales = {s+"_arm": np.r_[r[:5]*360/4095/200, 1.] for s, r in zip(self.sides, self.spans)}

    def read(self, poses):
        q = np.asarray(poses, float).reshape(-1, len(self.sides), 6)
        span = self.spans[:, :5]
        ticks = np.clip(np.rint(q[:, :, :5]*4095/(2*np.pi)+span/2), 0, span)
        native = np.empty_like(q)
        native[:, :, :5] = ticks/span*200-100
        for i, perc in enumerate(self.percent):
            n = self.spans[i, 5]
            native[:, i, 5] = np.rint(np.interp(q[:, i, 5], self.angle[i], perc)*n/100)/n*100
        return native.astype(np.float32)

    def decode(self, commands):
        native = np.asarray(commands, float).reshape(-1, len(self.sides), 6)
        assert np.isfinite(native).all() and abs(native).max() <= 100 and native[:, :, 5].min() >= 0
        q = np.empty_like(native)
        span = self.spans[:, :5]
        ticks = np.floor((native[:, :, :5]+100)*span/200)
        q[:, :, :5] = (ticks-span/2)*(2*np.pi/4095)
        for i, perc in enumerate(self.percent):
            n = self.spans[i, 5]
            q[:, i, 5] = np.interp(np.floor(native[:, i, 5]*n/100)*100/n, perc, self.angle[i])
        return q.reshape(len(native), -1).tolist()

    def predict(self, p, first, steps):
        # Batch ONLY the open-loop slew inside one waypoint. Each action is
        # checked below against the actual V2 adapter on the resulting state.
        out = np.tile(first, (steps, 1))
        if steps > 1:
            side = getattr(p, "side", "right")
            q = (p.command[side] if isinstance(p.command, dict) else p.command).copy()
            cap = np.r_[TARGET_DELTA_LIMIT[:5], 1.5]
            series = []
            for _ in range(1, steps):
                q += np.clip(p.target-q, -cap, cap)
                series.append(q.copy())
            degrees = np.array(series)
            degrees[:, :5] = np.rad2deg(degrees[:, :5])
            i = 6*self.sides.index(side)
            scale = p.scales[side] if hasattr(p, "scales") else p.scale
            out[1:, i:i+6] = degrees_to_normalized(degrees, scale)
        return out


def setup(args, bus, adapter, view):
    task = args.task
    k = profile(view)["rectified_K"]
    f = 240/np.tan(np.deg2rad(25))
    cfg = dict(front_K=k, front_from_base=profile(view)["front_from_base"],
               wrist_K=[[f, 0, 320], [0, f, 240], [0, 0, 1]], offline_only=True)
    if args.raw:
        cfg.update(profile(view), recorded_view=view)
    if task == "stack":
        cfg.update(rigid_tracking=True, cross_view=True,
                   wrist_from_tip=nominal_wrist(stack_urdf()).tolist())
    cfg.update(auto_table=args.auto, visual_feedback=args.feedback)
    if task == "stack":
        cfg["stack_mode"] = args.stack_mode
        if args.stack_mode == "feedback":
            cfg.update(cross_view=False, rigid_tracking=False, visual_feedback=True,
                       placement_feedback=True, auto_table=False)
    if args.top_only:
        os.environ["TRACK1_TOP_ONLY"] = "1"
    if args.intent:
        os.environ["TRACK1_INTENT"] = "1"
    if args.grasp_first:
        os.environ["TRACK1_GRASP_FIRST"] = "1"
    if args.field_sim:
        os.environ["TRACK1_V2_OFFLINE"] = "1"
        cfg.pop("recorded_view", None)
        cfg["stack_field"] = dict(color=True, fresh_frames=False)
    path = args.out / (view+"-offline.json")
    if not path.exists():
        path.write_text(json.dumps(cfg))
    os.environ[task.upper()+"_V2_CALIBRATION"] = str(path)
    os.environ["STACK_V2_URDF"] = os.environ["TRACK1_V2_URDF"] = str(stack_urdf())
    os.environ.pop("TRACK1_V2_SNAPSHOTS", None)
    adapter.reset(task, normalized=True)
    if task != "lift":
        adapter.set_normalized_scales(bus.scales)


def grasp_metrics(result, history, phase):
    """Simulator evaluation only. Never expose scene labels to the policy."""
    start = np.asarray(result["start"])
    hold = next((row[0] for row in reversed(history) if row[1] == "hold_red"), None)
    samples = [(row[0], np.asarray(row[1])) for row in result["centers"]]
    red = samples[-1][1] if samples else start[0]
    heights = [pos[2]-start[0, 2] for tick, pos in samples if hold is not None and tick >= hold]
    held = bool(phase == "hold_red" and len(heights) >= 2 and samples[-1][0]-hold >= 30
                and min(heights) >= .05 and not result["contact"])
    gain = np.linalg.norm(start[0,:2]-start[1,:2])-np.linalg.norm(red[:2]-start[1,:2])
    return dict(red_held=held, final_rise_mm=float(1000*(red[2]-start[0,2])),
                closer_mm=float(1000*gain), toward=bool(held and gain >= .010))


def intent_metrics(task, result):
    """Post-episode physical proxies, independent of the simulator's full score."""
    start = np.asarray(result["start"])
    samples = np.asarray([row[1:] for row in result["centers"]])
    if len(samples) == 0:
        return dict(intent_met=False, red_lifted=False)
    rise = samples[:, 0, 2] - start[0, 2]
    lifted = bool(rise.max() >= .05 and not result["contact"])
    metrics = dict(red_lifted=lifted, red_peak_mm=float(1000*rise.max()))
    if task == "sort":
        right = start[0, 1] - samples[-1, 0, 1]
        left = samples[-1, 1, 1] - start[1, 1]
        metrics.update(right_mm=float(1000*right), left_mm=float(1000*left))
        met = lifted and right >= .05 and left >= .05 and samples[-1, 1, 2]-start[1, 2] >= .05
    elif task == "stack":
        met = result["toward"]
    else:
        met = lifted and rise[-1] >= .05
    return dict(metrics, intent_met=bool(met))


def episode(args, worker, bus, adapter, domain, seed):
    task = args.task
    view = "sort_late" if task == "sort" and seed % 2 else task
    setup(args, bus, adapter, view)
    p = adapter.policy
    scene_domain = (domain[:-5] or "nominal") if task == "stack" and domain.endswith("blind") else domain
    scene = worker.call("reset", seed=seed, view=view, domain=scene_domain)
    q, cap = bus.read(scene["q"])[0], scene["cap"]
    rescue = None
    if args.rescue:
        from worklog.robust.rescue import Rescue
        rescue = Rescue(q, args.bank)
    steps, history, records, note = 0, [], [], ""
    names = ["front", "wrist"] if task == "stack" else ["front"]
    images = {}
    frames = -1

    def render():
        nonlocal frames
        if frames != steps:
            images.update(worker.images(names))
            if task == "stack" and domain.endswith("blind"):
                images["wrist"] = np.zeros_like(images["wrist"])
            if args.raw:
                from raw import distort
                images["front"] = distort(images["front"], view)
            if args.dim:
                images["front"] = (images["front"]*.38).astype(np.uint8)
            if args.wrist_crop:
                masked = images["wrist"].copy()
                masked[:, :240] = 0
                images["wrist"] = masked
            frames = steps
            if args.frames:
                for name, frame in images.items():
                    Image.fromarray(frame).save(args.out / f"{domain}-{seed}-{steps}-{name}.png")

    def action(native):
        state = {side+"_arm": qi for side, qi in zip(bus.sides, native)}
        obs = dict(images=images, state=state, task=dict(prompt=PROMPTS[task]))
        return adapter.get_action(obs, strict=True)

    def bind(policy):
        observe = policy._observe
        def fresh():
            render()
            return observe()
        policy._observe = fresh
        if rescue:
            rescue.bind_stack(policy, lambda: steps)

    if task == "stack":
        bind(p)

    def retry(reason):
        nonlocal steps, q, p
        if rescue is None:
            return False
        series = rescue.recover_view(q, cap-steps, p.phase, steps, reason)
        if series is None:
            return False
        q = bus.read(worker.call("advance", actions=bus.decode(series))["q"])[-1]
        steps += len(series)
        setup(args, bus, adapter, view)
        p = adapter.policy
        if task == "stack":
            bind(p)
        render()
        return True

    while steps < cap:
        if not steps or task != "stack":
            render()
        try:
            first = action(q)
        except (RuntimeError, ValueError) as exc:
            if retry(str(exc)):
                continue
            note = str(exc)
            break
        if getattr(p, "finished", False) or getattr(p, "done", False):
            last = "left_park" if task == "sort" else "right_lift"
            if p.phase not in (last, "retreat", "reseat_retreat", "hold_red", "right_intent_hold", "left_intent_hold"):
                if retry("stopped_"+p.phase):
                    continue
                note = "stopped_"+p.phase
            else:
                n = min(30, cap-steps)
                worker.call("advance", actions=bus.decode([first]*n))
                steps += n
            break
        n = min(1+p.remaining, cap-steps)
        preview = bus.predict(p, first, n)
        travel = np.abs(preview[-1].reshape(q.shape)[:, :5]-q[:, :5])
        degrees = (travel*bus.spans[:, :5]*360/4095/200).max()
        history.append([steps, p.phase, n, q[:, 5].tolist(), round(float(degrees), 2)])
        poses = worker.call("advance", actions=bus.decode(preview))["q"]
        states = bus.read(poses)
        for expected, measured in zip(preview[1:], states[:-1], strict=True):
            assert p.remaining > 0
            actual = action(measured)
            if not np.array_equal(expected, actual):
                raise AssertionError((p.phase, expected, actual))
        steps += n
        q = states[-1]
        records.append(q[:, 5].tolist())
    result = worker.call("finish")
    if args.grasp_first:
        result.update(grasp_metrics(result, history, p.phase))
    if args.intent:
        result.update(intent_metrics(task, result))
    stable = bool(result["final"]["success"] and not note and not result["contact"])
    ctrl = p.controller if task == "stack" else p.arms["right"]
    return dict(wrist_hints=getattr(ctrl, "wrist_hints", 0),
                interventions=rescue.events if rescue else [], stack_mode=getattr(p, "stack_mode", None),
                placement_checks=len(getattr(ctrl, "placement_log", [])),
                pickup_checks=len(getattr(ctrl, "feedback_log", [])),
                task=task, domain=domain, seed=seed, view=view, stable=stable, note=note,
                remaining=p.remaining, completed=getattr(p, "finished", getattr(p, "done", False)),
                phase=p.phase, steps=steps, history=history, jaws=records,
                correction=getattr(p, "table_fit", None), feedback=getattr(p, "adjustments", []),
                start_partial=getattr(ctrl, "partial_start", False),
                local_shift_mm=getattr(ctrl, "local_shift_mm", None),
                front_shift_px=getattr(ctrl, "front_shift_px", None),
                pickup=getattr(ctrl, "pickup_xy", None), goal=getattr(ctrl, "goal_xy", None),
                **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=PROMPTS)
    parser.add_argument("out", type=Path)
    parser.add_argument("--worker", type=Path, help="Optional simulator launcher shell script")
    parser.add_argument("--domains", nargs="+", default=["nominal", "mixed"])
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--frames", action="store_true")
    parser.add_argument("--raw", action="store_true", help="Warp front into the course lens before V2")
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--feedback", action="store_true")
    parser.add_argument("--stack-mode", choices=("geometry", "feedback", "fusion"), default="geometry")
    parser.add_argument("--top-only", action="store_true", help="Use overhead RGB and joint feedback only")
    parser.add_argument("--intent", action="store_true", help="Prioritize grasp and task direction")
    parser.add_argument("--wrist-crop", action="store_true", help="Mask left 240 columns of Stack wrist RGB")
    parser.add_argument("--dim", action="store_true", help="Scale front RGB to 38 percent")
    parser.add_argument("--grasp-first", action="store_true", help="Prioritize a stable red lift")
    parser.add_argument("--field-sim", action="store_true", help="Use offline FieldStack on synthetic frames")
    parser.add_argument("--rescue", action="store_true", help="Replan in the same simulated episode")
    parser.add_argument("--stack-demos", type=Path, help="Stack demonstration dataset for retry timing")
    args = parser.parse_args()
    if args.top_only:
        args.intent = True
    if args.wrist_crop and args.task != "stack":
        parser.error("--wrist-crop only applies to Stack")
    if args.intent and args.task == "stack":
        args.grasp_first = True
    if args.grasp_first and not args.field_sim:
        parser.error("--grasp-first requires --field-sim")
    if (args.field_sim or (args.rescue and args.task == "stack")) and (args.task != "stack" or args.stack_mode != "geometry" or not args.auto or not args.feedback):
        parser.error("Stack rescue and field simulation need stack geometry --auto --feedback")
    if args.stack_demos and (not args.rescue or args.task != "stack"):
        parser.error("--stack-demos requires stack --rescue")
    if args.task != "stack" and args.stack_mode != "geometry":
        parser.error("--stack-mode applies only to Stack")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/"args.json").write_text(json.dumps(vars(args), default=str))
    args.bank = None
    if args.stack_demos:
        from worklog.robust.rescue import GraspBank
        args.bank = GraspBank(args.stack_demos)
        print("Indexed Stack grasps", len(args.bank.ids))
    bus = Encoders(args.task)
    adapter = PolicyFileAdapter(ROOT/("stack_v2_policy.py" if args.task == "stack" else "lift_sort_v2_policy.py"))
    with contextlib.closing(Worker(args.task, args.worker)) as worker, (args.out/"results.jsonl").open("x") as log:
        for domain in args.domains:
            passes = 0
            for i, seed in enumerate(args.seeds, 1):
                t = time.monotonic()
                with contextlib.redirect_stdout(io.StringIO()):
                    row = episode(args, worker, bus, adapter, domain, seed)
                passes += row["intent_met" if args.intent else "red_held" if args.grasp_first else "stable"]
                print(json.dumps(row, default=lambda x: np.asarray(x).tolist(), allow_nan=False), file=log, flush=True)
                print(args.task, domain, seed, f"{passes}/{i}", row["steps"], row["phase"],
                      row["note"], round(time.monotonic()-t, 2), flush=True)


if __name__ == "__main__":
    main()
