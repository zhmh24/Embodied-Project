"""Verify and summarize the Dec 16 SO-101 camera trials. Reads reports only."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from paired import check_run
from stability import verify_attempt
from track1.real_front import profile
from track1.stack_mount import CORRECTED_SHA, PREPARED, nominal_wrist


def shared(folder, task, view, start, mode):
    path = folder/"runs"/f"{task}_{view}_{mode}_{start}"/"metrics.json"
    run = json.loads(path.read_text())
    assert run["urdf_sha256"] == CORRECTED_SHA
    assert run["task"].lower() == task and "RGB" in run["policy"]
    cal = run["front_calibration"]
    np.testing.assert_allclose(cal["intrinsics"], profile(view)["rectified_K"], atol=1e-4)
    np.testing.assert_allclose(cal["world_to_camera"], profile(view)["front_from_base"], atol=1e-6)
    rows = run["attempts"]
    assert [a["seed"] for a in rows] == list(range(start, start+100))
    assert run["attempt_count"] == 100 and run["success_count"] == sum(a["success"] for a in rows)
    cfg = run["config"]
    assert cfg["physics_hz"] == 240 and cfg["substeps"] == 8
    assert cfg["success_hold_steps"] == (3 if task == "lift" else 15)
    if task == "stack":
        check_run(path, start, 100, 0, True)
        np.testing.assert_allclose(cal["wrist_from_gripper"], nominal_wrist(PREPARED), atol=1e-5)
    starts = []
    for a in rows:
        assert 0 <= a["steps"] <= cfg["max_steps"]
        if mode == "both":
            rng = np.random.default_rng([9461, a["seed"]])
            assert a["front_error"]["mode"] == "both"
            np.testing.assert_allclose(a["front_error"]["mm"], rng.uniform(-2, 2, 2))
            np.testing.assert_allclose(a["front_error"]["deg"], rng.uniform(-.3, .3, 3))
        else:
            assert "front_error" not in a
        if task == "lift":
            starts.append(a["initial_cube_position_m"])
            assert not a["success"] or a["peak_clearance_m"] >= run["success_clearance_m"] == .05
        elif task == "sort":
            assert run["color_to_region"] == {"green":"left","red":"right"}
            starts.append([a["cubes"][c]["initial_position_m"] for c in ("green", "red")])
            if a["success"]:
                assert all(x["settled"] and x["in_target"] for x in a["cubes"].values())
        else:
            starts.append([a[f"initial_{c}_position_m"] for c in ("green", "red")])
    return rows, starts


def results(root, starts):
    for start in starts:
        for task, view, folder in (("lift","lift","edge"), ("stack","stack","trio"),
                                   ("sort","sort","trio"), ("sort","sort_late","trio")):
            if view == "sort_late" and start != 126000:
                continue
            for mode in ("nominal", "both"):
                rows, resets = shared(root/folder, task, view, start, mode)
                if mode == "nominal":
                    baseline = resets
                else:
                    assert resets == baseline
                if task == "lift" and start == 126000:
                    previous, other = shared(root/"trio", task, view, start, mode)
                    assert resets == other and sum(r["success"] for r in previous) == 88
                yield dict(task=task, view=view, mode=mode, start=start, n=len(rows),
                           successes=sum(a["success"] for a in rows),
                           max_steps=max(a["steps"] for a in rows),
                           arm_contacts=sum(a.get("arm_contact_steps", 0) for a in rows) if task == "sort" else "",
                           failures=" ".join(str(a["seed"]) for a in rows if not a["success"]))


def withdrawal(root, name, modes, starts):
    for start in starts:
        first = None
        for mode in modes:
            path = root/name/"runs"/f"{mode}{start}"/"metrics.json"
            run = check_run(path, start, 100, 0, mode != "free", rescan=mode == "survey")
            assert run["urdf_sha256"] == CORRECTED_SHA
            cal = run["front_calibration"]
            np.testing.assert_allclose(cal["wrist_from_gripper"], nominal_wrist(PREPARED), atol=1e-5)
            rows = run["attempts"]
            for i, a in enumerate(rows):
                verify_attempt(a, True)
                if first:
                    for key in ("initial_red_position_m", "initial_green_position_m", "jitter"):
                        assert a[key] == first[i][key]
                if name == "field":
                    assert not a["survey"] and a["mode"] == mode and a["jaw_model"] == .22
            first = rows
            ok = [a for a in rows if a["success"]]
            reasons = Counter(a["outcome"] for a in rows if not a["success"])
            yield dict(test=name, mode=mode, start=start, n=len(rows), successes=len(ok),
                       full_hold_passes=sum(a["extra"] == 30 for a in ok),
                       lost=sum(a["lost"] for a in rows), survey=sum(a["survey"] for a in rows),
                       median_mm=round(float(np.median([a["center_error_m"] for a in rows])*1e3),3),
                       failures=json.dumps(reasons,sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sets = dict(tasks=list(results(args.root, [126000,127000,128000])),
                withdrawal=list(withdrawal(args.root, "palm", ["survey","aligned"], [115000,116000,117000]))
                + list(withdrawal(args.root, "field", ["free","tracking","exposed"], [118000,119000,120000])))
    args.output.mkdir(exist_ok=True, parents=True)
    for name, values in sets.items():
        with (args.output/f"{name}.csv").open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=values[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(values)
        for mode in sorted(set((r.get("view", r.get("test")), r["mode"]) for r in values)):
            rows = [r for r in values if (r.get("view",r.get("test")), r["mode"]) == mode]
            print(*mode, sum(r["successes"] for r in rows), "/", sum(r["n"] for r in rows))
