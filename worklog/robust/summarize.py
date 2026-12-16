"""Check matched initial states and export reproducible, small benchmark summaries."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read(folder):
    cfg = json.loads((folder/"args.json").read_text())
    assert cfg["raw"]
    rows = [json.loads(line) for line in (folder/"results.jsonl").read_text().splitlines()]
    assert len(cfg["domains"]) == 1 and cfg["seeds"] == [r["seed"] for r in rows]
    assert len(set(cfg["seeds"])) == len(rows)
    for r in rows:
        assert r["domain"] == cfg["domains"][0] and r["task"] == cfg["task"]
        assert r["stable"] == bool(r["final"]["success"] and not r["note"] and not r["contact"])
        if r["stable"] and r["task"] != "lift":
            assert r["completed"] and r["steps"]-r["history"][-1][0]-r["history"][-1][2] == 30
    return rows


def summarize(old, new):
    a, b = read(old), read(new)
    for x, y in zip(a, b, strict=True):
        for field in ("task", "view", "domain", "seed", "params"):
            assert x[field] == y[field], (x["seed"], field)
        np.testing.assert_allclose(x["start"], y["start"], atol=1e-6, rtol=0.)
    pairs = list(zip(a, b))
    for label, rows in [(old.name, a), (new.name, b)]:
        count = lambda key: sum(bool(r[key]) for r in rows)
        yield dict(run=label, task=rows[0]["task"], domain=rows[0]["domain"],
                   start=rows[0]["seed"], n=len(rows), passed=count("stable"),
                   refused=sum(not r["steps"] for r in rows), interrupted=count("lost"),
                   uninterrupted=sum(r["stable"] and not r["lost"] for r in rows),
                   calibrated=sum(bool((r["correction"] or {}).get("applied")) for r in rows),
                   arm_contact=count("contact"), max_steps=max(r["steps"] for r in rows),
                   gains="" if rows is a else sum(y["stable"] and not x["stable"] for x, y in pairs),
                   regressions="" if rows is a else sum(x["stable"] and not y["stable"] for x, y in pairs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("summary", type=Path)
    args = p.parse_args()
    rows = []
    for first, second in (("blindold", "blindnew"), ("cleanold", "cleannew"), ("validateold", "validate")):
        for task in (("sort",) if first == "validateold" else ("lift", "stack", "sort")):
            candidate = second
            if task == "sort":
                candidate = {"blindnew": "final", "cleannew": "finalnom"}.get(second, second)
            rows.extend(summarize(args.root/(first+"-"+task), args.root/(candidate+"-"+task)))
    with args.summary.open("x", newline="") as out:
        writer = csv.DictWriter(out, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
