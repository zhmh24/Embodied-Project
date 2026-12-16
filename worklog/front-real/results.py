"""Pair initial poses before reporting simulated task successes."""
import csv
import json
from pathlib import Path
import numpy as np

root = Path("runs/front-real/runs")
profiles = json.loads(Path("track1/front_profiles.json").read_text())
poses = {}
rows = []
for path in sorted(root.glob("*/metrics.json")):
    report = json.loads(path.read_text())
    if "7650" in path.parent.name:
        continue
    task = report["task"].lower()
    key = "sort_late" if "sort_late" in path.parent.name else task
    if path.parent.name.startswith("view"):
        assert np.allclose(report["front_calibration"]["world_to_camera"],profiles[key]["front_from_base"],atol=1e-6)
    failures = []
    for a in report["attempts"]:
        pose = ([a["cubes"][c]["initial_position_m"] for c in ("red","green")] if task=="sort" else
                [v for k,v in a.items() if k.startswith("initial_") and k.endswith("position_m")])
        assert len(pose) and np.allclose(poses.setdefault((task,a["seed"]),pose),pose,atol=1e-6)
        if not a["success"]:
            failures.append(str(a["seed"]))
    rows.append([path.parent.name,report["success_count"],len(report["attempts"])," ".join(failures)])
with Path("worklog/front-real/results.csv").open("w") as f:
    writer = csv.writer(f,lineterminator="\n")
    writer.writerow(["batch","completed","total","failed_seeds"])
    writer.writerows(rows)
