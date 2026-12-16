"""Validate the local transfer kit without opening any cameras, serial ports or GUI."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--lab",action="store_true",help="Also require Linux and live driver imports")
    cli.add_argument("--console",type=Path,default=ROOT/"runs/course-v2/robot_console")
    cli.add_argument("--urdf",type=Path,default=ROOT/"runs/ta-v2/so101.urdf")
    args=cli.parse_args()
    print("Python",platform.python_version(),platform.system())
    checks=ROOT/"kit-sha256.json"
    if checks.exists():
        hashes=json.loads(checks.read_text(encoding="utf8"))
        for name,digest in hashes.items():
            with (ROOT/name).open("rb") as source:
                if hashlib.file_digest(source,"sha256").hexdigest()!=digest:
                    raise SystemExit("Kit file changed: "+name)
        print("Verified",len(hashes),"kit files")
    issues=[]
    for name in ["numpy","cv2","av","PIL","scipy","tkinter","lerobot","serial"]:
        try:
            importlib.import_module(name)
        except (ImportError,OSError) as exc:
            print(name,"unavailable",exc)
            if args.lab or name not in ("lerobot","serial","tkinter"):
                issues.append(name)
    if issues:
        raise SystemExit("Missing dependencies: "+", ".join(issues))
    import av
    from track1.v2_offline import official, ENTRY
    from track1.v2_rig import inspect_mount
    console=official(args.console)
    av.codec.Codec("libx264","w")
    info=inspect_mount(args.urdf)
    print("TA wrist",info["xyz_mm"],"corrected",info["corrected"])
    if not info["corrected"]:
        raise SystemExit("Expected TA corrected URDF")
    for task in ("lift","stack","sort"):
        policy=console.PolicyFileAdapter(ENTRY)
        policy.reset(task,normalized=True)
        print(task,policy.mode,"Normalized",policy.policy.normalized)
    print("Swap uses the Sort transport only in a separately approved run.")
    print("Console time budget",console.TASK_RUN_SECONDS,"seconds")
    if args.lab:
        if platform.system()!="Linux" or sys.version_info[:2]!=(3,12) or console.GUI_IMPORT_ERROR:
            raise SystemExit(console.GUI_IMPORT_ERROR or "Check the course Linux Python 3.12 environment")
        from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
        from lerobot.robots import make_robot_from_config
    print("Software check passed. No devices tested. Run setup and ready with this station's measurements.")


if __name__=="__main__":
    main()
