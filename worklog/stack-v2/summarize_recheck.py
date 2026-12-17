"""Export compact counts, including every refusal. Use a fresh destination."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("camera", type=Path, help="Directory containing trials.csv")
    cli.add_argument("simulation", type=Path, help="Directory containing metrics.json")
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    groups = {}
    with (args.camera/"trials.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            groups.setdefault((row["case"], row["mode"]), []).append(row)
    seeds = sorted(int(r["seed"]) for r in groups["fixed","old"])
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Missing or repeated seeds")
    with args.out.open("x",newline="",encoding="utf8") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["case","method","first_seed","last_seed","attempts","passed","fit_rejected",
                    "tape_rejected","localization_failed","p95_max_probe_mm_scored","task_failed"])
        for (case, mode), rows in groups.items():
            if sorted(int(r["seed"]) for r in rows)!=seeds:
                raise ValueError("Unpaired trials")
            n = Counter(r["status"] for r in rows)
            errors = [float(r["max_probe_mm"]) for r in rows if r["max_probe_mm"]]
            w.writerow([case,mode,min(seeds),max(seeds),len(rows),n["ok"],n["fit_rejected"],
                        n["tape_rejected"],n["localization_failed"],
                        round(float(np.percentile(errors,95)),3) if errors else "", ""])
        attempts = json.loads((args.simulation/"metrics.json").read_text())["attempts"]
        for task in ("lift","stack","sort"):
            paired = None
            for mode in ("old","refit"):
                batch = [a for a in attempts if a["task"]==task and a["mode"]==mode]
                ids = sorted(a["seed"] for a in batch)
                if not ids or len(set(ids))!=len(ids) or paired is not None and paired!=ids:
                    raise ValueError("Missing or unpaired simulation trials")
                paired = ids
                passed = sum(a["success"] and not a.get("arm_contact_sampled",False) for a in batch)
                w.writerow([task,mode,min(ids),max(ids),len(ids),passed,"","","","",len(ids)-passed])


if __name__ == "__main__":
    main()
