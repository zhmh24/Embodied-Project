"""Validate post-retreat Stack trials and compare the same starts to the first success."""
import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np

from paired import RESULT, check_positions, check_run, verify_wrist


SUITES = {
    "retreat": (("long",), [51000, 52000, 53000], 200),
    "jitter": (("single", "clear"), [61000, 62000, 63000], 100),
    "occluded": (("prior", "improved"), [71000, 72000, 73000], 200),
    "recovered": (("recovered",), [61000, 62000, 63000], 100),
    "retry": (("tuned",), [61000, 62000, 63000], 100),
    "retest": (("tuned",), [71000, 72000, 73000], 200),
    "passive": (("untreated", "settled"), [81000, 82000, 83000], 200),
}


def verify_attempt(row, jitter):
    """Validate the original scoring conditions again at the end of the hold."""
    check_positions(row)
    assert 0 <= row["extra"] <= 30
    if row["last_phase"] in ("retreat", "reseat_retreat"):
        assert row["extra"] == 30 or row["steps"] == 700
    else:
        assert row["extra"] == 0
    if row["success"]:
        assert row["green_on_table"] and not row["jaws_touch"]
        assert row["max_linear_speed_m_s"] <= .015 and row["max_angular_speed_rad_s"] <= .2
        assert row["first"] is not None
    if row["first"] is not None:
        assert 15 <= row["first"] <= row["steps"]
        assert row["first_mm"] <= 4 and row["peak_mm"] >= row["first_mm"]
        if not row["lost"]:
            assert row["success"] and row["peak_mm"] <= 4
    else:
        assert row["first_mm"] is None and row["peak_mm"] is None and not row["lost"]
    if jitter:
        g = np.random.default_rng([9461, row["seed"]])
        vector = np.r_[g.uniform(-2., 2., 2), g.uniform(-1., 1., 2), g.uniform(-.3, .3, 3)]
        np.testing.assert_allclose(row["jitter"], vector, atol=1e-12, rtol=0)
    else:
        assert row["jitter"] is None


def collect(d, suite):
    names, starts, count = SUITES[suite]
    jitter = suite != "retreat"
    ref = None
    for start, displacement in zip(starts, [0, 2, -2], strict=True):
        bias = 0 if jitter else displacement
        previous = None
        for name in names:
            rescan = name in ("long", "clear")
            run = check_run(d / f"{name}{start}/metrics.json", start, count, bias, True, rescan=rescan)
            if "occlusion_tracking" in run:
                assert run["occlusion_tracking"] is (name in ("improved", "recovered", "tuned", "settled"))
            verify_wrist(run["front_calibration"], True, bias/2)
            shared = [run[k] for k in ("config", "urdf_sha256", "versions", "joint_order")]
            if ref is None:
                ref = shared
            assert shared == ref
            for i, row in enumerate(run["attempts"]):
                verify_attempt(row, jitter)
                if previous is not None:
                    for key in ("seed", "initial_red_position_m", "initial_green_position_m", "jitter"):
                        assert row[key] == previous[i][key], (row["seed"], key)
                assert rescan or not row["survey"]
                yield dict(seed=row["seed"], mode=name, survey=int(row["survey"]),
                           reseat=int(row["reseat"]), first=row["first"] or 0,
                           first_mm="" if row["first"] is None else round(row["first_mm"], 4),
                           peak_mm="" if row["first"] is None else round(row["peak_mm"], 4),
                           lost=int(row["lost"]), steps=row["steps"], hold=row["extra"],
                           phase=row["last_phase"], outcome=row["outcome"],
                           final_mm=round(row["center_error_m"]*1000, 4))
            previous = run["attempts"]


def summarize(rows, suite):
    names, starts, count = SUITES[suite]
    assert len(rows) == len(names)*len(starts)*count
    successes = {}
    for mode in names:
        part = [r for r in rows if r["mode"] == mode]
        assert [int(r["seed"]) for r in part] == [s+i for s in starts for i in range(count)]
        ok = np.array([r["outcome"] == "success" for r in part])
        successes[mode] = ok
        done = np.array([int(r["hold"]) == 30 for r in part])
        loss = np.array([bool(int(r["lost"])) for r in part])
        first = np.array([int(r["first"]) != 0 for r in part])
        assert np.all(first[ok])
        errors = np.array([float(r["final_mm"]) for r in part])
        assert np.all(errors[ok] <= 4.)
        steps = np.array([int(r["steps"]) for r in part])
        assert np.all((0 <= steps) & (steps <= 700))
        print(mode, "passed during plan", first.sum(), "at end", f"{ok.sum()}/{len(part)}",
              "lost temporarily or permanently", loss.sum(), "full extra second and success", (done & ok).sum())
        print("survey", sum(int(r["survey"]) for r in part), "reseat", sum(int(r["reseat"]) for r in part),
              "failure types", dict(Counter(r["outcome"] for r in part if r["outcome"] != "success")))
        print("final p50/p95/max mm", np.round(np.percentile(errors, [50, 95, 100]), 3),
              "steps median/max", np.percentile(steps, [50, 100]))
        if mode == "long":
            with (RESULT / "final.csv").open(newline="") as stream:
                same_seed = list(csv.DictReader(stream))
            assert [r["seed"] for r in same_seed] == [r["seed"] for r in part]
            old = np.array([r["after"] == "success" for r in same_seed])
            different = sum(a["after_mm"] != b["first_mm"] for a, b in zip(same_seed, part, strict=True))
            print("changes vs early-stop runs", sum(old != ok), "different first errors at 0.0001 mm", different)
    references = {"recovered": ("jitter", "single"), "retry": ("recovered", "recovered"),
                  "retest": ("occluded", "improved")}
    if suite in references:
        filename, mode = references[suite]
        with (RESULT / (filename + ".csv")).open(newline="") as stream:
            earlier = [r for r in csv.DictReader(stream) if r["mode"] == mode]
        assert [r["seed"] for r in earlier] == [r["seed"] for r in rows]
        a = np.array([r["outcome"] == "success" for r in earlier])
        b = successes[names[0]]
        print("vs", mode, "gains", (~a & b).sum(), "regressions", (a & ~b).sum())
    if len(names) == 2:
        a, b = successes.values()
        print("same-start gains", (~a & b).sum(), "regressions", (a & ~b).sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    path = args.output or RESULT / (args.suite + ".csv")
    if args.runs:
        values = list(collect(args.runs, args.suite))
        with path.open("x", newline="") as stream:
            out = csv.DictWriter(stream, fieldnames=list(values[0]), lineterminator="\n")
            out.writeheader()
            out.writerows(values)
    with path.open(newline="") as stream:
        summarize(list(csv.DictReader(stream)), args.suite)
