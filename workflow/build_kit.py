"""Build a private, allowlisted local kit for the course station. No logs or real calibration."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT=Path(__file__).resolve().parents[1]
FILES=["runs/ta-four-100/overview.mp4","v2_lab.py","policy_v2.py","stack_v2_policy.py","swap_v2_policy.py",
       "stack_lab.py","field_data.py","requirements-v2-demo.txt",
       "worklog/stack-v2/fit_camera.py","worklog/sim2real/lift-recording-points.json",
       "workflow/camera-check.html","workflow/camera-geometry.html","workflow/camera-results.csv","worklog/2026-12-17-camera.md",
       "worklog/stack-v2/recheck_camera.py","worklog/stack-v2/recheck_sim.py","worklog/stack-v2/summarize_recheck.py",
       "worklog/stack-v2/recheck_record.py",
       "worklog/stack-v2/compare_table.py","worklog/stack-v2/table_results.py",
       "workflow/auto-table.png","workflow/auto-table.csv","worklog/2026-12-17-auto-table.md",
       "track1/front_profiles.json","track1/stack_v2_profile.json",
       "lift_sort_v2_policy.py","track1/symmetry/index.html","track1/field_review.html",
       "workflow/index.html","workflow/walkthrough.html","workflow/check.py","workflow/build_kit.py","workflow/results.csv"]
PATTERNS=["track1/**/*.py","workflow/templates/*.json","tests/test_v2_tasks.py","tests/test_front_checks.py",
          "runs/course-v2/robot_console/scripts/*.py","runs/course-v2/robot_console/README.md",
          "runs/course-v2/robot_console/requirements.txt","runs/course-v2/robot_console/data/eai/lift/**/*.mp4",
          "track1_details/track1_reference_scripts/assets/SO101/**/*","runs/ta-v2/**/*"]


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    paths={ROOT/name for name in FILES}
    for pattern in PATTERNS:
        found=[p for p in ROOT.glob(pattern) if p.is_file() and "__pycache__" not in p.parts]
        if not found:
            raise SystemExit("Missing "+pattern)
        paths.update(found)
    hashes={}
    args.out.parent.mkdir(exist_ok=True,parents=True)
    with ZipFile(args.out,"x",compression=ZIP_DEFLATED) as z:
        for p in sorted(paths):
            if not p.resolve().is_relative_to(ROOT) or p.is_symlink():
                raise ValueError(p)
            name=p.relative_to(ROOT).as_posix()
            data=p.read_bytes()
            hashes[name]=hashlib.sha256(data).hexdigest()
            z.writestr(name,data)
        z.writestr("kit-sha256.json",json.dumps(hashes,indent=2))
    with ZipFile(args.out) as z:
        if z.testzip() is not None:
            raise ValueError("Archive integrity check failed")
    print("Private course kit",args.out,len(hashes),"files")


if __name__=="__main__":
    main()
