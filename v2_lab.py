"""SO-101 Console V2. Only 'start' opens the hardware application."""
import argparse
from collections import Counter
import importlib.util
import json
import logging
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory

import numpy as np

from track1 import stack_record as rec
from track1.v2_rig import check_wrist_sources, inspect_mount, swap_profile
from track1.arm_spec import COURSE_URDF, JOINT_NAMES
from track1.kinematics import UrdfKinematics
from track1.console_policy import ArmMap
from track1.v2_offline import ROOT, ENTRY, official, evaluate, replay, sha

LAB = ROOT/"runs/v2-lab"
CONFIG = LAB/"local.json"
TASKS = ("lift","stack","sort")
ALL_TASKS = (*TASKS,"swap")
FEEDBACK = ("visual_feedback","placement_feedback","async_feedback","outer_contours")
CONSOLE = ROOT/"runs/course-v2/robot_console"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def follower(path):
    """Read the named follower's existing LeRobot calibration without opening its port."""
    data = read(path)
    spans = []
    for name in JOINT_NAMES[:5]:
        low, high = (data[name][key] for key in ("range_min","range_max"))
        if type(low) is not int or type(high) is not int or not 0 <= low < high <= 4095:
            raise ValueError(f"{name}: invalid saved range")
        spans.append(high-low)
    return spans


def fit_arm(args):
    """Fit a URDF map from independently measured poses in V2 native units."""
    from track1.calibrate_arm import calibrate
    console = official(args.console)
    spans = follower(args.calibration)
    scale = console.normalized_scale(spans)
    samples = read(args.samples)
    for group in ("fit","check"):
        for pose in samples[group]:
            values = np.asarray(pose["normalized"],dtype=float)
            if (values.shape != (6,) or not np.isfinite(values).all()
                    or np.any(abs(values[:5])>100) or not 0<=values[5]<=100):
                raise ValueError("Expected five normalized joints and one jaw percentage")
            pose["console"] = console.normalized_to_degrees(values,scale).tolist()
    spec, errors = calibrate(samples)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf8") as f:
        json.dump(dict(arms={args.side:spec},calibration_id=args.calibration.stem,
                       encoder_spans=spans,max_errors_deg_percent=errors),f,indent=2)
    print(args.side,"max residuals (degrees, jaw percent)",errors)


def settings_path(args):
    return LAB/"swap"/"local.json" if getattr(args,"approved_swap",False) else CONFIG


def stack_settings(cfg, camera, robust):
    """Copy Stack-only settings without changing the other tasks' camera models."""
    if "stack" not in cfg["tasks"]:
        if robust:
            raise ValueError("--stack-robust requires the stack task")
        return
    for key in ("stack_mode", "stack_field", "stack_station", "rigid_tracking", "encoder_contact", "auto_table",
                "auto_base_height", "geometry_recovery", "geometry_calibration",
                "correction_mm", "recorded_view", "rectified_K"):
        if key in camera:
            cfg[key] = camera[key]
    if robust:
        if (cfg.get("stack_mode", "geometry") != "geometry"
                or any(cfg.get(k) for k in ("placement_feedback", "async_feedback", "outer_contours"))
                or any(cfg.get(k) is False for k in ("cross_view", "visual_feedback",
                                                       "rigid_tracking", "auto_table", "encoder_contact"))):
            raise ValueError("Conflicting settings for --stack-robust")
        cfg.update(stack_mode="geometry", rigid_tracking=True, cross_view=True,
                   auto_table=True, visual_feedback=True)
    if cfg.get("rigid_tracking") and cfg.get("recorded_view") not in (None, "stack"):
        raise ValueError("Stack geometry requires a Stack front camera")


def build_profile(args):
    camera = read(args.camera)
    if (camera.get("domain","measured") != "measured" or camera.get("offline_only")
            or args.camera.name=="synthetic-only.json"):
        raise ValueError("Use camera measurements from this rig")
    urdf = args.urdf.resolve(strict=True)
    cfg = dict(domain="measured", tasks=args.tasks, urdf=str(urdf), urdf_sha256=sha(urdf),
               arms={}, encoder_spans={}, calibration_ids={})
    for key in ("front_K","front_from_base","front_dist","wrist_K","wrist_dist",
                "wrist_from_tip","wrist_source","jaw_profile","cross_view",*FEEDBACK):
        if key in camera:
            cfg[key] = camera[key]
    cfg.update(getattr(args,"feedback",{}))
    if getattr(args,"cross_view",None) is not None:
        cfg["cross_view"] = args.cross_view
    stack_settings(cfg, camera, getattr(args, "stack_robust", False))
    for flag in ("cross_view",*FEEDBACK):
        if flag in cfg and type(cfg[flag]) is not bool:
            raise ValueError(f"{flag} must be a JSON boolean")
    geometry = cfg.get("stack_mode", "geometry") == "geometry" and cfg.get("rigid_tracking")
    if cfg.get("visual_feedback") and cfg.get("cross_view") and not geometry:
        raise ValueError("Disable cross_view before using visual_feedback")
    if cfg.get("async_feedback") and not cfg.get("visual_feedback"):
        raise ValueError("async_feedback requires visual_feedback")
    if "swap" in args.tasks:
        if args.tasks != ["swap"] or not getattr(args,"swap_config",None):
            raise ValueError("Use --tasks swap alone with --swap-config")
        cfg["swap"] = swap_profile(read(args.swap_config))
    if "sort" in args.tasks:
        if not args.layout:
            raise ValueError("Sort needs --layout with measured parallel bases and target centers")
        layout = read(args.layout)
        cfg["sort"] = layout.get("sort",layout)
    for side in (("right","left") if {"sort","swap"}.intersection(args.tasks) else ("right",)):
        cal, mapping = getattr(args,side+"_cal"),getattr(args,side+"_map")
        if not cal or not mapping:
            raise ValueError(f"Need --{side}-cal and --{side}-map")
        fitted = read(mapping)
        if "stack_station" in cfg:
            # Consume field_setup zeros --jaw-map directly. Its audit covers
            # independently measured points and the raw file digests.
            audit = fitted.get("audit", {})
            errors = np.asarray(audit.get("check_mm", []), dtype=float)
            if (fitted.get("domain") == "offline" or fitted.get("offline_only")
                    or fitted.get("valid_for_hardware") is False
                    or fitted.get("calibration_sha256") != sha(cal)
                    or fitted.get("urdf_sha256") != cfg["urdf_sha256"]
                    or errors.ndim != 1 or len(errors) < 3
                    or not np.all((errors >= 0) & (errors <= 3)) or np.median(errors) > 2
                    or any(audit.get(k) != fitted["arms"][side][k]
                           for k in ("joint_zero_deg", "joint_sign"))):
                raise ValueError("Stack station needs a checked field_setup map for this arm and URDF")
        cfg["arms"][side] = fitted["arms"][side]
        ArmMap(cfg["arms"][side])
        cfg["encoder_spans"][side] = follower(cal)
        field = cfg.get("stack_field", {})
        if side == "right" and "jaw_key" in field:
            from track1.stack_field import jaw_key
            if jaw_key(read(cal).get("gripper")) != field["jaw_key"]:
                raise ValueError("Right gripper calibration differs from the Stack field profile")
            if (("calibration_sha256" in fitted and fitted["calibration_sha256"] != sha(cal))
                    or ("urdf_sha256" in fitted and fitted["urdf_sha256"] != cfg["urdf_sha256"])):
                raise ValueError("The measured offsets belong to another URDF or calibration")
        if (fitted.get("calibration_id",cal.stem)!=cal.stem
                or fitted.get("encoder_spans",cfg["encoder_spans"][side])!=cfg["encoder_spans"][side]):
            raise ValueError("Arm mapping was fitted on a different follower calibration")
        cfg["calibration_ids"][side+"_arm"] = cal.stem
    if len(set(cfg["calibration_ids"].values())) != len(cfg["calibration_ids"]):
        raise ValueError("Use distinct follower calibration IDs")
    return cfg


def prepare(console, profile_path):
    """Load all requested tasks using the official adapter. Never open any devices."""
    from policy_v2 import check_start
    cfg = read(profile_path)
    if cfg.get("domain") != "measured" or not cfg.get("tasks"):
        raise ValueError("Only measured profiles are accepted by the lab launcher")
    if sha(Path(cfg["urdf"])) != cfg["urdf_sha256"]:
        raise ValueError("URDF changed, recheck rig calibration")
    os.environ.pop("TRACK1_V2_OFFLINE",None)
    os.environ["TRACK1_V2_PROFILE"] = str(profile_path.resolve())
    fk = UrdfKinematics(cfg["urdf"])
    os.environ["TRACK1_V2_SWAP"] = "1" if cfg["tasks"]==["swap"] else "0"
    for task in cfg["tasks"]:
        route = "sort" if task=="swap" else task
        expected_sides = ("left_arm","right_arm") if route=="sort" else ("right_arm",)
        if tuple(console.TASKS[route].homes)!=expected_sides:
            raise ValueError("Unexpected console arm order")
        adapter = console.PolicyFileAdapter(ENTRY)
        adapter.reset(route,normalized=True)
        scales = {}
        for key,home in console.TASKS[route].homes.items():
            side = key.removesuffix("_arm")
            scale = console.normalized_scale(cfg["encoder_spans"][side])
            scales[key] = scale
            q = ArmMap(cfg["arms"][side]).to_model(np.asarray(home))
            tip = fk.transform(q[:5])[:3, 3]
            if (task == "stack" and cfg.get("stack_station", {}).get("low_start") is True
                    and tip[2] <= .03 and np.all(q[:5] >= fk.limits[:5, 0])
                    and np.all(q[:5] <= fk.limits[:5, 1])):
                print("Low home. Runtime requires visible cubes and a checked start arc.")
            else:
                tip = check_start(fk,q)
            print(task,side,"predicted home tip (mm)",(1000*tip).round(2))
            if np.any(abs(home[:5]/scale[:5])>100):
                raise ValueError(f"{task} {side}: verify encoder spans, joint directions, zeros and home height")
        if task != "lift":
            adapter.set_normalized_scales(scales)
        if task=="swap":
            homes = np.array([console.TASKS[route].homes[s+"_arm"] for s in ("left","right")])
            expected = np.asarray(cfg["swap"]["reset_deg_pct"],dtype=float)
            if expected.shape!=(2,6) or np.any(abs(homes-expected)>5):
                raise ValueError("Swap reset must match this console's dual-arm home")
        adapter.policy.configure(task)
        if task == "stack":
            backend = adapter.policy.backend
            print("Stack", backend.stack_mode, type(backend.controller).__name__,
                  "geometry_calibration", backend.calibration.get("geometry_calibration"),
                  "auto_base_height", getattr(backend.controller, "auto_height", False))
        adapter.policy.reset()
    print("Loaded",cfg["tasks"],"without hardware. Independently check camera alignment, clearances and jaw readings.")
    return cfg


def setup(args):
    console = official(args.console)
    cfg = build_profile(args)
    check_wrist_sources(cfg)
    folder = LAB/"swap" if cfg["tasks"]==["swap"] else LAB
    folder.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp)/"rig.json"
        rec.save(path,cfg)
        prepare(console,path)
    rec.save(folder/"rig.json",cfg)
    extra = {}
    if "jaw_key" in cfg.get("stack_field",{}):
        extra = dict(right_cal_path=str(args.right_cal.resolve()),right_cal_sha256=sha(args.right_cal))
    rec.save(folder/"local.json",dict(console=str(args.console.resolve()),rig_sha256=sha(folder/"rig.json"),
                         runner_sha256=sha(args.console/"scripts/robot_console.py"),**extra))
    print("Local profile",folder/"rig.json")


def lab(args, *, recording_root=LAB):
    config = settings_path(args)
    rig = config.parent/"rig.json"
    if not config.exists():
        raise SystemExit("Run setup with measured calibration first. See v2_lab.py setup -h")
    settings = read(config)
    root = Path(settings["console"])
    runner = root/"scripts/robot_console.py"
    if sha(runner)!=settings["runner_sha256"] or sha(rig)!=settings["rig_sha256"]:
        raise SystemExit("Runner or rig changed. Repeat setup.")
    console = official(root)
    cfg = read(rig)
    if "jaw_key" in cfg.get("stack_field",{}):
        cal_path = Path(settings.get("right_cal_path",""))
        if not cal_path.is_file() or sha(cal_path)!=settings.get("right_cal_sha256"):
            raise SystemExit("Right follower calibration changed. Repeat field setup.")
    if ("swap" in cfg["tasks"]) != bool(getattr(args,"approved_swap",False)):
        raise ValueError("Swap requires a separate approved session")
    check_wrist_sources(cfg)
    if "swap" in cfg["tasks"]:
        print("SWAP ONLY | approved Sort transport | separate scoring | seconds",console.TASK_RUN_SECONDS,flush=True)
    cfg = prepare(console,rig)
    if "stack" in cfg["tasks"]:
        print("Stack feedback", {k:cfg.get(k,False) for k in ("cross_view",*FEEDBACK)})
    if args.video:
        import av
        av.codec.Codec("libx264","w")
    missing = [name for name in ("lerobot","serial") if importlib.util.find_spec(name) is None]
    if "lerobot" not in missing:
        try:
            from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
            from lerobot.robots import make_robot_from_config
        except ImportError as exc:
            missing.append(str(exc))
    if console.GUI_IMPORT_ERROR:
        missing.append(console.GUI_IMPORT_ERROR)
    if missing:
        raise SystemExit("Lab driver or GUI dependencies missing: "+", ".join(missing))
    if args.cmd=="ready":
        return
    run_console(runner, recording_root, cfg["tasks"], args.video)


def run_console(runner, root, tasks, video, *, practice=False):
    """Capture the official event stream for either the desktop or virtual Lift."""
    handler = rec.Recorder(root,video,tasks=tuple(tasks))
    logger = logging.getLogger("robot_console.run")
    logger.addHandler(handler)
    rec.ACTIVE = handler
    print("Local diagnostics", (root/"live.html").resolve().as_uri(),flush=True)
    saved_args = sys.argv
    try:
        sys.argv = [str(runner),str(ENTRY),"--normalized","--log-dir",str(root/"official")]
        if practice:
            sys.argv.extend(["--headless","--simulate","--task","lift","--operation","run"])
        try:
            runpy.run_path(str(runner),run_name="__main__")
        except SystemExit as exc:
            if exc.code not in (None, 0):
                raise
    finally:
        sys.argv = saved_args
        rec.ACTIVE = None
        logger.removeHandler(handler)
        handler.drain()


def practice(args):
    """Run a complete 45 s virtual session with the supplied recording."""
    from stack_lab import verify
    root = args.out
    args.out = root/"recording"
    replay(args)
    run_console(args.console/"scripts/robot_console.py", root, ["lift"], args.video, practice=True)
    verify(root)
    rows = [read(p) for p in root.glob("episode_*/result.json")]
    if (len(rows)!=1 or rows[0]["domain"]!="simulation"
            or rows[0]["operation"]!="operation_finished" or not rows[0]["sent_by_arm"]["right_arm"]):
        raise RuntimeError("Expected a completed virtual Lift with recorded commands")
    report(root)


def report(root):
    root.mkdir(parents=True,exist_ok=True)
    rec.summary(root)
    rows = [read(p) for p in sorted(root.glob("episode_*/result.json"))]
    print((root/"summary.csv").read_text(encoding="utf8"))
    totals = {}
    for task in (*TASKS, *(["swap"] if any(r.get("task")=="swap" for r in rows) else [])):
        c = Counter(r["result"] for r in rows if r.get("domain")=="hardware" and r.get("task")==task)
        n = c["pass"]+c["fail"]
        totals[task] = dict(passed=c["pass"],failed=c["fail"],unreviewed=c["unreviewed"],skipped=c["skip"],
                            reviewed=n,reviewed_rate=c["pass"]/n if n else None)
    pending = [p.name for p in root.glob("episode_*") if not (p/"result.json").exists()]
    data = dict(domain="hardware", tasks=totals, unfinished=pending,
                complete=not pending and all(t["reviewed"] and not t["unreviewed"] for t in totals.values()))
    rec.save(root/"rates.json",data)
    print(json.dumps(data,indent=2))
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="cmd",required=True)
    commands.add_parser("mount").add_argument("--urdf",type=Path,required=True)
    sub = commands.add_parser("wrist-check")
    sub.add_argument("--side", choices=("left","right"), required=True)
    sub.add_argument("--samples",type=Path,required=True)
    sub.add_argument("--swap-profile",dest="approved_swap",action="store_true")
    sub.add_argument("--out",type=Path,required=True)
    fit = commands.add_parser("fit-arm")
    fit.add_argument("--console",type=Path,default=CONSOLE)
    fit.add_argument("--side",choices=("left","right"),required=True)
    for name in ("calibration","samples","out"):
        fit.add_argument("--"+name,type=Path,required=True)
    for name in ("demo","evaluate","replay","practice","setup"):
        sub = commands.add_parser(name)
        sub.add_argument("--console",type=Path,default=CONSOLE)
        sub.add_argument("--urdf",type=Path,default=COURSE_URDF)
        if name!="setup":
            sub.add_argument("--out",type=Path,required=True)
            sub.add_argument("--video",action=argparse.BooleanOptionalAction,default=True)
        if name not in ("replay","practice"):
            sub.add_argument("--tasks",choices=ALL_TASKS,nargs="+",default=list(TASKS))
            for key in FEEDBACK:
                sub.add_argument("--"+key.replace("_","-"), action=argparse.BooleanOptionalAction,default=None)
        if name in ("demo","evaluate"):
            sub.add_argument("--seeds",type=int,nargs="+",default=[150])
            sub.add_argument("--offset-mm",type=float,default=0.,help="Error in assumed front-camera pose along table x")
            sub.add_argument("--cross-view",action="store_true",help="Enable the team's wrist-based Stack correction")
        if name=="setup":
            sub.add_argument("--swap-config",type=Path)
            sub.add_argument("--stack-robust", action="store_true",
                             help="Enable Stack rigid tracking, cross-view recovery and table alignment")
            sub.add_argument("--cross-view", action=argparse.BooleanOptionalAction,default=None)
            for flag in ("camera","right-cal","right-map","left-cal","left-map","layout"):
                sub.add_argument("--"+flag,type=Path,required=flag in ("camera","right-cal","right-map"))
    for name in ("ready","start"):
        sub = commands.add_parser(name)
        sub.add_argument("--video",action="store_true")
        sub.add_argument("--approved-swap",action="store_true",help="Dedicated Swap via Sort slot with TA permission")
    for name in ("verify","list","report"):
        commands.add_parser(name)
    mark = commands.add_parser("mark")
    mark.add_argument("episode")
    mark.add_argument("result",choices=("pass","fail","skip"))
    mark.add_argument("reason",nargs="?",default="")
    args = p.parse_args()
    if hasattr(args,"tasks"):
        args.feedback={k:getattr(args,k) for k in FEEDBACK if getattr(args,k) is not None}
        if args.cmd!="setup" and (args.feedback.get("visual_feedback") and args.cross_view
                                  or args.feedback.get("async_feedback")):
            p.error("Select one wrist mode. Async is for the real-time console only.")
    if hasattr(args,"seeds") and (min(args.seeds)<0 or len(set(args.seeds))!=len(args.seeds)
                                  or not np.isfinite(args.offset_mm)):
        p.error("Use distinct nonnegative seeds and a finite camera offset")
    if hasattr(args,"tasks") and len(args.tasks)!=len(set(args.tasks)):
        p.error("Do not repeat tasks")
    if hasattr(args,"out") and args.out.exists():
        p.error("Choose a new --out path")
    if args.cmd=="mount":
        print(json.dumps(inspect_mount(args.urdf),indent=2))
    elif args.cmd=="wrist-check":
        from track1.v2_rig import wrist_errors
        path = settings_path(args)
        settings = read(path)
        rig = path.parent/"rig.json"
        if sha(rig)!=settings["rig_sha256"]:
            p.error("Rig changed. Repeat setup.")
        cfg = prepare(official(Path(settings["console"])),rig)
        check_wrist_sources(cfg)
        result = wrist_errors(cfg,args.side,read(args.samples))
        args.out.parent.mkdir(parents=True,exist_ok=True)
        rec.save(args.out,result)
        print(result)
    elif args.cmd=="fit-arm":
        fit_arm(args)
    elif args.cmd=="setup":
        setup(args)
    elif args.cmd in ("start","ready"):
        lab(args)
    elif args.cmd=="verify":
        from stack_lab import verify
        verify(LAB)
    elif args.cmd=="mark":
        from stack_lab import label
        if args.result!="pass" and not args.reason.strip():
            p.error("Record a reason for failures and exclusions")
        if args.result=="pass":
            if Path(args.episode).name!=args.episode or not args.episode.startswith("episode_"):
                p.error("Use the exact episode directory name")
            row = read(LAB/args.episode/"result.json")
            if not row.get("sent_by_arm") or not all(row["sent_by_arm"].values()):
                p.error("No command was logged for one or more arms. Inspect the original log.")
        label(args.episode,args.result,args.reason,LAB)
        report(LAB)
    elif args.cmd in ("list","report"):
        report(LAB)
    elif args.cmd=="replay":
        replay(args)
    elif args.cmd=="practice":
        practice(args)
    elif args.cmd=="evaluate":
        evaluate(args)
    else:
        out = args.out
        args.out = out/"simulation"
        evaluate(args)
        args.out = out/"recording"
        replay(args)
        from track1.v2_gallery import gallery
        gallery(out)


if __name__=="__main__":
    main()
