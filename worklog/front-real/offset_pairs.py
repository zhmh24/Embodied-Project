"""Audit same-scene Stack trials for a horizontal tip offset change."""
import csv
import json
from pathlib import Path
from statistics import median

root = Path("runs/front-real/runs")


def read(name):
    report = json.loads((root/name/"metrics.json").read_text())
    assert report["cross_view"]
    return report["attempts"]


if __name__=="__main__":
    rows = []
    for first, bias in [(9000,0),(9100,2),(9200,-2)]:
        a,b = [read(f"{tag}{first}") for tag in ("standard","candidate")]
        assert len(a)==len(b)==24
        for i,(x,y) in enumerate(zip(a,b)):
            assert x["seed"]==y["seed"]==first+i
            for color in ("red","green"):
                key = f"initial_{color}_position_m"
                assert x[key]==y[key]
            rows.append([first+i,bias,-bias,x["outcome"],y["outcome"],
                         round(x["center_error_m"]*1000,3),round(y["center_error_m"]*1000,3)])
        print(first,[sum(t["success"] for t in trials) for trials in (a,b)])
    for j in (3,4):
        print(sum(r[j]=="success" for r in rows),median(r[j+2] for r in rows),
              [r[0] for r in rows if r[j]=="success" and r[7-j]!="success"])
    with Path("worklog/front-real/offset-pairs.csv").open("w") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["seed","dx_mm","dy_mm","standard","candidate","standard_mm","candidate_mm"])
        w.writerows(rows)
