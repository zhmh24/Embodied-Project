"""Prepare and launch the V2 desktop console without issuing any robot commands."""
import argparse
import csv
import json
import importlib.util
import logging
import os
from pathlib import Path
import runpy
import shutil
import sys

from track1 import stack_record as rec
from track1.stack_mount import report as report_mount, stack_urdf
from track1.real_front import offline_camera

ROOT = Path(__file__).resolve().parent
LAB = ROOT/"runs"/"stack-lab"
SETTINGS = LAB/"local.json"


def tracking_copy(source, output, *, robust=False):
    """Opt in without replacing a measured front camera with a recording prior."""
    from track1.stack_v2 import intrinsics, extrinsics
    cfg = json.loads(source.read_text())
    if offline_camera(source, cfg):
        raise SystemExit("Offline test fixture. Supply measured camera calibration.")
    if cfg.get("recorded_view") not in (None, "stack"):
        raise SystemExit("Expected a right-arm Stack calibration")
    for key, validate in (("front_K", intrinsics), ("front_from_base", extrinsics),
                          ("wrist_K", intrinsics), ("wrist_from_tip", extrinsics)):
        if key not in cfg:
            raise SystemExit(f"Missing measured {key}")
        try:
            validate(cfg[key])
        except (TypeError, ValueError) as exc:
            raise SystemExit(f"Invalid {key}. {exc}") from exc
    if cfg.get("stack_mode") == "feedback" or any(cfg.get(k) for k in ("async_feedback", "outer_contours")):
        raise SystemExit("Use a measured geometry calibration for tracking, not feedback settings")
    cfg.setdefault("stack_mode", "fusion" if cfg.get("placement_feedback") else "geometry")
    cfg.update(rigid_tracking=True, cross_view=True)
    if robust:
        cfg.update(auto_table=True, visual_feedback=True)
    payload = json.dumps(cfg, indent=2, allow_nan=False)
    try:
        with output.open("x") as stream:
            stream.write(payload + "\n")
    except FileExistsError:
        raise SystemExit(f"Choose a new file. {output} already exists.") from None
    print("Wrote", output, "with measured camera parameters unchanged. Verify geometry before use.")


def preflight(cfg, video):
    scripts = Path(cfg["console"])/"scripts"
    for name in ("robot_console.py", "policy_adapter.py", "joint_units.py"):
        if not (scripts/name).is_file():
            raise SystemExit(f"Missing {scripts/name}. Specify the extracted robot_console directory.")
    if "set_normalized_scales" not in (scripts/"policy_adapter.py").read_text():
        raise SystemExit("Need Console V2")
    camera_path = Path(cfg["camera"])
    camera = json.loads(camera_path.read_text())
    if offline_camera(camera_path, camera):
        raise SystemExit("Offline test fixture. Supply measured camera calibration.")
    sys.path.insert(0, str(scripts))
    os.environ.update(STACK_V2_CALIBRATION=cfg["camera"], STACK_V2_URDF=cfg["urdf"])
    from policy_adapter import PolicyFileAdapter
    import numpy as np
    adapter = PolicyFileAdapter(ROOT/"stack_v2_policy.py")
    adapter.reset("stack", normalized=True)
    # Only validate loading here. Live scales come from the official console.
    adapter.set_normalized_scales({"right_arm":np.r_[np.full(5,2200*360/4095/200), 1.]})
    active = adapter.policy.controller
    report_mount(cfg["urdf"], camera)
    print("Stack settings", dict(mode=adapter.policy.stack_mode, cross_view=active.cross_view_calibration,
                                 controller=type(active).__name__,
                                 geometry_calibration=adapter.policy.calibration.get("geometry_calibration"),
                                 rigid_tracking=getattr(active, "rigid_tracking", False),
                                 encoder_contact=getattr(active, "encoder_contact", False),
                                 geometry_recovery=adapter.policy.calibration.get("geometry_recovery"),
                                 auto_base_height=getattr(active, "auto_height", False),
                                 placement_feedback=active.placement_feedback,
                                 auto_table=camera.get("auto_table", False), visual_feedback=active.visual_feedback))
    if video:
        import av
        av.codec.Codec("libx264","w")
    missing = [m for m in ("cv2", "tkinter", "PIL.ImageTk", "lerobot", "serial")
               if importlib.util.find_spec(m) is None]
    if missing:
        print("Check lab environment. Missing:", ", ".join(missing))
    print("Stack V2 loaded. No device accessed. Free GiB:", round(shutil.disk_usage(LAB).free/2**30,1))
    return scripts/"robot_console.py"


def verify(root=None):
    root = LAB if root is None else root
    reports = sorted(root.glob("episode_*/result.json"))
    if not reports:
        raise SystemExit("No completed recordings")
    for report in reports:
        row = json.loads(report.read_text())
        folder = report.parent
        with (folder/"perception.csv").open() as f:
            stamps = [int(r["video_ms"]) for r in csv.DictReader(f) if r["video_ms"]]
        if row["status"] != "saved":
            raise SystemExit(f"Inspect {report}: {row['status']}")
        with (folder/"states.csv").open() as f:
            if sum(1 for _ in csv.DictReader(f)) != row["samples"]:
                raise SystemExit(f"Missing states in {folder}")
        cfg = json.loads((folder/"config.json").read_text())
        if cfg["video"]:
            import av
            for view in cfg.get("views", rec.VIEWS):
                with av.open(str(folder/(view+".mp4"))) as source:
                    pts = [round(f.time*1000) for f in source.decode(video=0)]
                if not pts or pts != stamps or len(pts) != row["frames"]:
                    raise SystemExit(f"Check {view} timing in {folder}")
        print(folder.name, "OK", row["samples"], "samples", len(stamps), "frames", row["dropped"], "dropped")
    pending = [p.name for p in root.glob("episode_*") if not (p/"result.json").exists()]
    if pending:
        raise SystemExit(f"Unfinished episodes: {pending}")


def label(folder, result, reason, root=None):
    root = LAB if root is None else root
    if not folder.startswith("episode_") or Path(folder).name != folder:
        raise SystemExit("Use the exact episode directory name")
    path = root/folder/"result.json"
    report = json.loads(path.read_text())
    report.update(result=result, reason=reason)
    rec.save(path, report)
    rec.summary(root)
    print(folder, result, reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    tracking = commands.add_parser("tracking", help="Create an opt-in copy of measured Stack calibration")
    tracking.add_argument("source", type=Path)
    tracking.add_argument("output", type=Path)
    tracking.add_argument("--robust", action="store_true", help="Enable tape alignment and visual feedback")
    setup = commands.add_parser("setup")
    setup.add_argument("console", type=Path)
    setup.add_argument("camera", type=Path)
    setup.add_argument("--urdf", type=Path, help="Override the prepared Stack model")
    for name in ("ready","start"):
        commands.add_parser(name).add_argument("--video", action="store_true")
    commands.add_parser("list")
    commands.add_parser("verify")
    mark = commands.add_parser("mark")
    mark.add_argument("episode")
    mark.add_argument("result", choices=["pass","fail","skip"])
    mark.add_argument("reason", nargs="?", default="")
    args = parser.parse_args()
    if args.cmd == "tracking":
        return tracking_copy(args.source, args.output, robust=args.robust)
    LAB.mkdir(parents=True,exist_ok=True)
    if args.cmd == "mark":
        return label(args.episode,args.result,args.reason)
    if args.cmd == "verify":
        return verify()
    if args.cmd == "list":
        rec.summary(LAB)
        print((LAB/"summary.csv").read_text())
        return
    if args.cmd == "setup":
        args.urdf = args.urdf or stack_urdf()
        cfg = {name:str(getattr(args,name).expanduser().resolve()) for name in ("console","camera","urdf")}
        preflight(cfg,False)
        rec.save(SETTINGS,cfg)
        return
    if not SETTINGS.exists():
        parser.error("Run setup first. See python stack_lab.py setup -h")
    console = preflight(json.loads(SETTINGS.read_text()),args.video)
    if args.cmd == "ready":
        return
    handler = rec.Recorder(LAB,args.video)
    print("Live:", (LAB/"live.html").as_uri(), flush=True)
    logger = logging.getLogger("robot_console.run")
    logger.addHandler(handler)
    rec.ACTIVE = handler
    sys.argv = [str(console),str(ROOT/"stack_v2_policy.py"),"--normalized","--log-dir",str(LAB/"official")]
    try:
        runpy.run_path(str(console),run_name="__main__")
    finally:
        rec.ACTIVE = None
        logger.removeHandler(handler)
        handler.drain()


if __name__ == "__main__":
    main()
