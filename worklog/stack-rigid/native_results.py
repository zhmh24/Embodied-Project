"""Check normalized Stack simulation runs. The result tables include rejected plans."""
import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np

from paired import RESULT, check_run, verify_wrist
from stability import verify_attempt


# Prefixes are always relative to the specified folder, even for new runs.
# The two pilot contact variants share the same starts.
SUITES = {
    "pilot": ((91000, 92000, 93000), 50, (
        ("free", "plain", "free", False),
        ("tracked", "plain", "tracking", False),
        ("exposed", "plain", "exposed", False),
        ("encoded", "encoded", "tracking", True),
        ("both", "encoded", "exposed", True),
        ("refined", "refined", "tracking", True),
    )),
    "fresh": ((101000, 102000, 103000), 100, (
        ("free", "plain", "free", False),
        ("tracked", "refined", "tracking", True),
        ("exposed", "encoded", "exposed", True),
    )),
}


def collect(args):
    starts, count, variants = SUITES[args.suite]
    shared = None
    for start in starts:
        previous = None
        for label, source, mode, encoded in variants:
            path = getattr(args, source) / f"{mode}{start}/metrics.json"
            run = check_run(path, start, count, 0, mode != "free", rescan=False)
            if "occlusion_tracking" in run:
                assert run["occlusion_tracking"] is (mode == "exposed")
            verify_wrist(run["front_calibration"], True, 0.)
            settings = [run[k] for k in ("front_calibration", "joint_order", "versions", "config", "urdf_sha256")]
            if shared is None:
                shared = settings
            assert settings == shared
            for i, trial in enumerate(run["attempts"]):
                verify_attempt(trial, True)
                assert trial["mode"] == mode and trial["jaw_model"] == .22 and not trial["survey"]
                if "encoder_contact" in trial:
                    assert trial["encoder_contact"] is encoded
                if "refined_tracking" in trial:
                    assert trial["refined_tracking"] is (source == "refined" or mode == "exposed")
                if previous is not None:
                    for key in ("seed", "initial_red_position_m", "initial_green_position_m", "jitter"):
                        assert trial[key] == previous[i][key]
                changes = trial["changes"]
                assert all(0 <= t < trial["steps"] and phase != "survey" for t, phase, _ in changes)
                assert (trial["last_phase"] == "plan") == (not changes)
                assert trial["reads"] > 0
                if trial["success"]:
                    assert trial["last_phase"] in ("retreat", "reseat_retreat")
                gap = trial["gap_mm"]
                yield dict(seed=trial["seed"], policy=label, outcome=trial["outcome"],
                           final_mm=round(trial["center_error_m"]*1000, 4), steps=trial["steps"],
                           first=trial["first"] or 0, lost=int(trial["lost"]), hold=trial["extra"],
                           gap_mm="" if gap is None else round(gap, 4),
                           reseat=int(trial["reseat"]), stop_jaw_pct=round(trial["jaw_at_stop"], 4))
            previous = run["attempts"]


def summarize(rows, suite):
    starts, count, variants = SUITES[suite]
    expected = [start+i for start in starts for i in range(count)]
    assert len(rows) == len(variants)*len(expected)
    ok = {}
    for label, *_ in variants:
        part = [r for r in rows if r["policy"] == label]
        assert [int(r["seed"]) for r in part] == expected
        passed = np.array([r["outcome"] == "success" for r in part])
        errors = np.array([float(r["final_mm"]) for r in part])
        steps = np.array([int(r["steps"]) for r in part])
        assert np.all(errors[passed] <= 4.) and np.all((0 <= steps) & (steps <= 700))
        holds = np.array([int(r["hold"]) == 30 for r in part])
        loss = sum(int(r["lost"]) for r in part)
        early = sum(r["gap_mm"] != "" and float(r["gap_mm"]) > .4 for r in part)
        reasons = Counter(r["outcome"] for r in part if r["outcome"] != "success")
        print(label, f"{passed.sum()}/{len(part)}", passed.reshape(3, -1).sum(1).tolist(), dict(reasons))
        print("all p50/p95 mm", np.percentile(errors, [50, 95]).round(3),
              "median steps", np.median(steps), "release gap >0.4 mm", early,
              "lost", loss, "held 1s and passed", (holds & passed).sum())
        ok[label] = passed
    pairs = (("free", "tracked"), ("tracked", "encoded"), ("encoded", "refined"),
             ("exposed", "both")) if suite == "pilot" else (("free", "tracked"), ("tracked", "exposed"))
    for left, right in pairs:
        print(left, "->", right, "gains", sum(~ok[left] & ok[right]),
              "losses", sum(ok[left] & ~ok[right]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=SUITES)
    for name in ("plain", "encoded", "refined", "output"):
        parser.add_argument("--"+name, type=Path)
    args = parser.parse_args()
    paths = (args.plain, args.encoded, args.refined)
    if any(paths) and not all(paths):
        parser.error("Supply --plain, --encoded and --refined together")
    output = args.output or RESULT / f"native-{args.suite}.csv"
    if all(paths):
        rows = list(collect(args))
        with output.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    with output.open(newline="") as stream:
        summarize(list(csv.DictReader(stream)), args.suite)
