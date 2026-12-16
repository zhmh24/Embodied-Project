"""Offline Sort sensitivity evaluation using saved front frames."""
from pathlib import Path
import json
import numpy as np
from track1.xy_calibration import fit, errors

d = Path("runs/lift-sort-1215/runs")
report = json.loads((d/"checksort/metrics.json").read_text())
cal = report["front_calibration"]
t = np.array(cal["world_to_camera"])
t[:,3] -= .005*t[:,0]
cfg = dict(front_K=cal["intrinsics"],front_from_base=t.tolist())
rows = [[str(r["seed"])+".png", color, *list(np.array(c["initial_position_m"][:2])*1000)]
        for r in report["attempts"][:12] for color,c in r["cubes"].items()]
folder = d/"sortframes"
fixed = fit(cfg,rows[:4],folder)
for camera in (cfg,fixed):
    e = np.linalg.norm(errors(camera,rows[4:],folder),axis=1)
    print("test mean/max mm",e.mean(),e.max())
