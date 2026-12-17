"""Validate complete matched trios and draw their success counts as a PNG table."""
import argparse
import csv
import json
from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont

TASKS = dict(lift="Lift", stack="Stack", sort="Sort", swap="Swap")
MODES = dict(old="No Recalibration", refit="Recalibration", auto="Recalibration + auto_table")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def positions(row):
    d = row["initial"]
    if "cubes" in d:
        return np.array([d["cubes"][s]["position_m"] for s in ("red","green")])
    if "cube_position_m" in d:
        return np.array([d["cube_position_m"]])
    return np.array([d[s+"_position_m"] for s in ("red","green")])


def collect(roots):
    rows, seen, contract = [], set(), None
    for root in roots:
        meta = read(root/"protocol.json")
        current = {k:meta[k] for k in ("tasks","modes","urdf","adapter","steps","full_rgb")}
        if current["tasks"]!=list(TASKS) or current["modes"]!=list(MODES) or (contract and contract!=current):
            raise ValueError("Different protocols or incomplete task set")
        contract = current
        for seed in range(meta["start"],meta["start"]+meta["n"]):
            if seed in seen:
                raise ValueError("Duplicate seed")
            seen.add(seed)
            for task in TASKS:
                folder = root/task/str(seed)
                scene = read(folder/"camera.json")
                start = None
                for mode in MODES:
                    dest = folder/mode
                    row = read(dest/"result.json")
                    if (row["task"],row["seed"],row["mode"]) != (task,seed,mode):
                        raise ValueError(dest)
                    if "initial" in row:
                        if start is None:
                            start = positions(row)
                        np.testing.assert_allclose(start,positions(row),atol=1e-6,rtol=0)
                        cfg = read(dest/"offline-only.json")
                        if cfg["auto_table"]!=(mode=="auto"):
                            raise ValueError("Incorrect table flag")
                        np.testing.assert_allclose(cfg["front_from_base"],scene["old" if mode=="old" else "fit"])
                    elif "fit_error" not in scene or mode=="old":
                        raise ValueError("Missing episode")
                    report = row.get("table_fit") or {}
                    if mode=="auto" and not report and "fit_error" not in scene:
                        raise ValueError("Missing table check")
                    passed = row["success"] and not row.get("arm_contact_sampled",False)
                    if passed!=row["passed"] or (passed and row["steps"]!=meta["steps"]):
                        raise ValueError("Inconsistent or incomplete score")
                    state = ("fit_rejected" if "initial" not in row else "off" if not report else
                             "rejected" if "rejected" in report else "applied" if report["applied"] else "unchanged")
                    rows.append(dict(task=task,seed=seed,mode=mode,passed=int(passed),steps=row["steps"],
                                     registration=state,max_mm=report.get("max_mm",""),
                                     contact=int(row.get("arm_contact_sampled",False)),
                                     reason=row["reason"]))
    return rows


def draw(rows, out, regular, bold):
    image = Image.new("RGB", (1800, 660), "white")
    g = ImageDraw.Draw(image)
    ink, muted = "#152f47", "#495e73"
    def text(x, y, label, size, color, strong=True, anchor="lm"):
        font = ImageFont.truetype(str(bold if strong else regular), size)
        g.text((x, y), label, font=font, fill=color, anchor=anchor)

    n = len({r["seed"] for r in rows})
    counts = Counter((r["task"], r["mode"]) for r in rows if int(r["passed"]))
    xs = (500, 980, 1500)
    g.rectangle((0, 0, 1799, 109), fill="#132e47")
    text(58, 54, "Task", 36, "white")
    for x, title in zip(xs, MODES.values()):
        text(x, 54, title, 35, "white", anchor="mm")
    for i, (task, name) in enumerate([*TASKS.items(), ("all", "Overall")]):
        y = 165 + 110*i
        total = n * (len(TASKS) if task == "all" else 1)
        if task == "all":
            g.rectangle((0, y-55, 1799, y+54), fill="#e6eff6")
        if i:
            g.line((0, y-55, 1799, y-55), fill="#ccd9e4", width=2)
        text(58, y, name, 38, ink)
        for x, mode, color in zip(xs, MODES, (ink, "#195794", "#006b5c")):
            v = counts[task,mode] if task != "all" else sum(counts[t,mode] for t in TASKS)
            pct = f"{100*v/total:.2f}".rstrip("0").rstrip(".")+"%"
            text(x+6, y, pct, 42, color, anchor="rm")
            text(x+26, y, f"({v}/{total})", 32, muted, False)
    image.save(out)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("roots",nargs="+",type=Path)
    cli.add_argument("--out",type=Path,required=True,help="New file stem")
    cli.add_argument("--regular",default="C:/Windows/Fonts/msyh.ttc")
    cli.add_argument("--bold",default="C:/Windows/Fonts/msyhbd.ttc")
    args = cli.parse_args()
    rows = collect(args.roots)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    png = args.out.with_suffix(".png")
    if png.exists():
        cli.error("Choose a new output stem")
    with args.out.with_suffix(".csv").open("x",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    draw(rows,png,args.regular,args.bold)
    for task in TASKS:
        print(task,[sum(r["passed"] for r in rows if r["task"]==task and r["mode"]==m) for m in MODES])
