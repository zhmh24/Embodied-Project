"""Compare matched 28 and 29 mm Stack attempts. Run from repository root."""
import csv
import json
from pathlib import Path
from statistics import median

root = Path("runs/front-real/runs")
def read(height, start):
    path = root/f"evalz{height}{start}"/"metrics.json"
    run = json.loads(path.read_text())
    assert run["cross_view"] and len(run["attempts"]) == 24
    assert run.get("pickup_height_m",height/1000) == height/1000
    return run["attempts"]

rows = []
for start, dx in ((8000,0),(8100,2),(8200,-2)):
    for i,(a,b) in enumerate(zip(read(28,start),read(29,start),strict=True)):
        assert a["seed"]==b["seed"]==start+i
        for color in ("red","green"):
            key = f"initial_{color}_position_m"
            assert a[key]==b[key]
        rows.append([start+i,dx,-dx,a["outcome"],b["outcome"],
                     round(a["center_error_m"]*1000,3),round(b["center_error_m"]*1000,3)])
    print(start,[sum(r[j]=="success" for r in rows[-24:]) for j in (3,4)])
for j in (3,4):
    print(j,sum(r[j]=="success" for r in rows),median(r[j+2] for r in rows),
          [r[0] for r in rows if r[j]=="success" and r[7-j]!="success"])
with Path("worklog/front-real/height-pairs.csv").open("w") as f:
    writer = csv.writer(f,lineterminator="\n")
    writer.writerow(["seed","bias_x_mm","bias_y_mm","z28","z29","z28_error_mm","z29_error_mm"])
    writer.writerows(rows)
