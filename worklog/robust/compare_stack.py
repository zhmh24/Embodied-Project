"""Verify all three Stack variants saw the same trials before computing rates."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np


MODES = ("geometry", "feedback", "fusion")


def read(root):
    rows = {}
    expected = set()
    for path in sorted(root.glob("*/results.jsonl")):
        args = json.loads(path.with_name("args.json").read_text())
        mode = args["stack_mode"]
        if mode not in MODES or args["task"] != "stack" or not all(
                args[k] for k in ("raw", "auto", "feedback")):
            raise ValueError(f"Unexpected run configuration in {path}")
        for domain in args["domains"]:
            for seed in args["seeds"]:
                expected.add((domain, seed))
        for line in path.read_text().splitlines():
            row = json.loads(line)
            key = row["domain"], row["seed"], mode
            if key in rows or row["stack_mode"] != mode or row["view"] != "stack":
                raise ValueError(f"Duplicate or wrong variant {key}")
            success = bool(row["final"]["success"] and not row["note"] and not row["contact"])
            if row["stable"] != success:
                raise ValueError(f"Score mismatch {key}")
            rows[key] = row
    if not expected or set(rows) != {(d, s, m) for d, s in expected for m in MODES}:
        raise ValueError("Incomplete paired run")
    return rows, sorted(expected)


def compare(root, output):
    data, cases = read(root)
    records = []
    for domain, seed in cases:
        baseline = data[domain, seed, "geometry"]
        record = dict(domain=domain, seed=seed)
        for mode in MODES:
            row = data[domain, seed, mode]
            if row["params"] != baseline["params"] or not np.allclose(
                    row["start"], baseline["start"], rtol=0, atol=1e-5):
                raise ValueError(f"Mismatched placement or disturbance {domain} {seed}")
            for key in ("stable", "phase", "steps", "pickup_checks", "placement_checks"):
                record[f"{mode}_{key}"] = row[key]
        records.append(record)
    with output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    for domain in sorted({d for d, _ in cases}):
        for mode in MODES:
            rows = [r for r in records if r["domain"] == domain]
            failures = Counter(r[f"{mode}_phase"] for r in rows if not r[f"{mode}_stable"])
            pairs = Counter((r["geometry_stable"], r[f"{mode}_stable"]) for r in rows)
            print(domain, mode, len(rows)-sum(failures.values()), "/", len(rows),
                  "gained", pairs[False, True], "lost", pairs[True, False], dict(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compare(args.root, args.output)
