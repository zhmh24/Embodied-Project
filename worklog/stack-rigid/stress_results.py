"""Check the rotated-view and compressed-RGB suites and emit small summaries."""
import argparse
import csv
from pathlib import Path

import numpy as np

from paired import check_positions, check_run, verify_wrist


ROOT = Path(__file__).resolve().parent
# Components are expressed in mm. A positive shift means (+x, -y).
GROUPS = {
    "ablation": (("rotated", "wristview", "degraded", "core"), (26000, 27000), (2, -2), 100),
    "stress": (("extra",), (28000, 29000, 30000), (0, 2, -2), 300),
}


def collect(folder, suite):
    names, starts, biases, count = GROUPS[suite]
    reference = None
    for start, bias in zip(starts, biases, strict=True):
        tables = {}
        for name in names:
            path = folder / f"{name}{start}" / "metrics.json"
            report = check_run(path, start, count, bias, True)
            shared = [report[k] for k in ("config", "urdf_sha256", "versions", "joint_order")]
            if reference is None:
                reference = shared
            assert reference == shared
            mount = 0 if name in {"rotated", "wristview"} else bias / 2
            verify_wrist(report["front_calibration"], name != "rotated", mount)
            tables[name] = report["attempts"]
        for index in range(count):
            row = dict(seed=start + index, front_dx_mm=bias)
            if len(names) == 1:
                row["wrist_dx_mm"] = int(bias / 2)
            for name in names:
                attempt = tables[name][index]
                check_positions(attempt)
                for color in ("red", "green"):
                    key = f"initial_{color}_position_m"
                    assert attempt[key] == tables[names[0]][index][key]
                row[name] = attempt["outcome"]
                row[name + "_mm"] = round(attempt["center_error_m"] * 1000, 4)
                if len(names) == 1:
                    row.update(steps=attempt["steps"], phase=attempt["last_phase"])
            yield row


def summarize(rows, suite):
    names, starts, biases, count = GROUPS[suite]
    expected = [(s+i, b) for s, b in zip(starts, biases, strict=True) for i in range(count)]
    assert [(int(r["seed"]), int(r["front_dx_mm"])) for r in rows] == expected
    if len(names) == 1:
        assert all(int(r["wrist_dx_mm"]) * 2 == int(r["front_dx_mm"]) for r in rows)
    for name in names:
        for bias in (*biases, None):
            part = [r for r in rows if bias is None or int(r["front_dx_mm"]) == bias]
            failed = [r["seed"] for r in part if r[name] != "success"]
            errors = np.array([float(r[name + "_mm"]) for r in part])
            print(name, bias, f"{len(part) - len(failed)}/{len(part)}",
                  "p50/p95/max mm", np.round(np.percentile(errors, [50, 95, 100]), 3))
            if bias is None and len(names) == 1:
                print("failed seeds", failed, "steps median/max",
                      np.percentile([int(r["steps"]) for r in part], [50, 100]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=GROUPS)
    parser.add_argument("--runs", type=Path, help="Verify raw reports and save a new CSV")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    table = args.output or ROOT / (args.suite + ".csv")
    if args.runs:
        results = list(collect(args.runs, args.suite))
        with table.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(results)
    with table.open(newline="") as stream:
        summarize(list(csv.DictReader(stream)), args.suite)
