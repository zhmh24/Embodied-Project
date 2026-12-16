"""Verify scene matching and compare simulated release schedules."""
from pathlib import Path
import csv
import json
from statistics import median

def read(method, start):
    path = Path("runs/front-real/runs")/f"{method}{start}"/"metrics.json"
    run = json.loads(path.read_text())
    assert run["cross_view"] and len(run["attempts"]) == 16
    return run["attempts"]

def compare(old,new,first,filename):
    rows = []
    for start,dx in ((first,0),(first+100,2),(first+200,-2)):
        for i,(a,b) in enumerate(zip(read(old,start),read(new,start),strict=True)):
            assert a["seed"]==b["seed"]==start+i
            for color in ("red","green"):
                key = f"initial_{color}_position_m"
                assert a[key]==b[key]
            rows.append([start+i,dx,-dx,a["outcome"],b["outcome"],
                         round(a["center_error_m"]*1000,3),round(b["center_error_m"]*1000,3),
                         a["steps"],b["steps"]])
    for j in (3,4):
        print(j,sum(r[j]=="success" for r in rows),median(r[j+2] for r in rows),
              [r[0] for r in rows if r[j]=="success" and r[7-j]!="success"])
    with (Path("worklog/front-real")/filename).open("w") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["seed","bias_x_mm","bias_y_mm",old,new,"regular_error_mm",
                         "gradual_error_mm","regular_steps","gradual_steps"])
        writer.writerows(rows)

if __name__ == "__main__":
    compare("regular","gradual",8300,"release-pairs.csv")
