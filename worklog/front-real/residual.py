"""Estimate a tabletop shift from four independent simulated reference setups."""
import json
from pathlib import Path
import numpy as np
from track1.xy_calibration import fit

d = Path("runs/front-real/runs")
report = json.loads((d/"viewstack7600/metrics.json").read_text())
cal = report["front_calibration"]
t = np.array(cal["world_to_camera"])
t[:,3] -= t[:,:2] @ [.002,-.002]
cfg = dict(front_K=cal["intrinsics"],front_from_base=t.tolist())
rows = [[str(r["seed"])+".png","red", *list(np.array(r["initial_red_position_m"][:2])*1000)]
        for r in report["attempts"][:4]]
fixed = fit(cfg,rows,d/"refstack")
print("remaining mm", np.array([2.,-2.])+fixed["correction_mm"])
