"""Validate matched Stack evaluations. See README.md for each experiment."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from track1.real_front import profile


SUITES = {
    "first": (("before", "after"), (12000, 12300, 12600), 200),
    "confirm": (("confirmbefore", "confirmafter"), (21000, 22000, 23000), 300),
    "robust": (("confirmbefore", "robust"), (21000, 22000, 23000), 300),
    "encoder": (("original", "tracked"), (32000, 33000, 34000), 100),
    "heldout": (("control", "follow"), (41000, 42000, 43000), 300),
    "final": (("reference", "final"), (51000, 52000, 53000), 200),
}
RESULT = Path(__file__).resolve().parent


# Nominal camera and tip-link transform from the reference arm geometry.
WRIST = np.column_stack([Rotation.from_euler("x", 25, degrees=True).as_matrix(),
                         [.0079, .0217815, .0433988]])


def verify_wrist(camera, rotated, mount):
    f = 612. if rotated else 514.68164
    np.testing.assert_allclose(camera["wrist_intrinsics"], [[f, 0, 320], [0, f, 240], [0, 0, 1]],
                               rtol=0., atol=1e-4)
    transform = WRIST.copy()
    if rotated:
        transform = Rotation.from_euler("yx", [12.6, -5.2], degrees=True).as_matrix() @ transform
    transform[:, 3] -= transform[:, :2] @ np.array([mount, -mount]) / 1000.
    np.testing.assert_allclose(camera["wrist_from_gripper"], transform, rtol=0., atol=1e-5)


def check_positions(attempt):
    """Regenerate the seeded planar centers independently of SAPIEN."""
    rng = np.random.default_rng(attempt["seed"])
    for _ in range(200):
        red, green = rng.uniform([.172, -.061], [.292, .061], size=(2, 2))
        if np.linalg.norm(red - green) >= .065:
            break
    else:
        raise AssertionError("Invalid rotated reset")
    for color, xy in (("red", red), ("green", green)):
        np.testing.assert_allclose(attempt[f"initial_{color}_position_m"], [*xy, .015],
                                   rtol=0., atol=1e-5)


def check_run(path, start, count, bias, enabled, *, rescan=True):
    report = json.loads(path.read_text())
    assert report["task"] == "Stack" and report["policy"] == "front and wrist RGB with proprioception"
    assert report["cross_view"] and report["fixed_start_m"] is None
    # The public evaluation harness predates these CLI fields.
    if "rigid_tracking" in report:
        assert report["rigid_tracking"] is enabled and report["rescan_home"] is rescan
        assert report["front_profile"] == "stack" and not report["gradual_release"]
        assert report["pickup_height_m"] == .028 and report["pickup_offset_m"] == .021
    cfg = report["config"]
    assert (cfg["max_steps"], cfg["success_hold_steps"]) == (700, 15)
    assert (cfg["center_tolerance_m"], cfg["height_tolerance_m"], cfg["max_tilt_deg"]) == (.004, .002, 8.)
    assert cfg["max_linear_speed_m_s"] == .015 and cfg["max_angular_speed_rad_s"] == .2
    cam = report["front_calibration"]
    reference = profile("stack")
    np.testing.assert_allclose(cam["intrinsics"], reference["rectified_K"], rtol=0, atol=1e-5)
    ex = np.array(reference["front_from_base"])
    ex[:, 3] -= ex[:, :2] @ [bias * .001, -bias * .001]
    np.testing.assert_allclose(cam["world_to_camera"], ex, rtol=0, atol=5e-7)
    rows = report["attempts"]
    assert [r["seed"] for r in rows] == list(range(start, start + count))
    assert report["attempt_count"] == count and report["success_count"] == sum(r["success"] for r in rows)
    for row in rows:
        assert 0 <= row["steps"] <= cfg["max_steps"]
        assert row["success"] == (row["outcome"] == "success")
        delta = np.subtract(row["final_red_position_m"], row["final_green_position_m"])
        assert abs(np.linalg.norm(delta[:2]) - row["center_error_m"]) < 1e-7
        if row["success"]:
            assert row["stack_contact"] and row["center_error_m"] <= cfg["center_tolerance_m"]
            assert row["height_error_m"] <= cfg["height_tolerance_m"]
            assert row["max_tilt_deg"] <= cfg["max_tilt_deg"]
    return report


def collect(folder, suite):
    folders, starts, count = SUITES[suite]
    reference = None
    for start, bias in zip(starts, (0, 2, -2), strict=True):
        runs = [check_run(folder / f"{prefix}{start}" / "metrics.json",
                          start, count, bias, enabled)
                for prefix, enabled in zip(folders, (False, True), strict=True)]
        assert runs[0]["front_calibration"] == runs[1]["front_calibration"]
        for run in runs:
            if suite in ("encoder", "heldout", "final"):
                verify_wrist(run["front_calibration"], True, bias/2)
                for row in run["attempts"]:
                    check_positions(row)
            else:
                verify_wrist(run["front_calibration"], False, 0)
            common = [run[k] for k in ("config", "urdf_sha256", "versions", "joint_order")]
            if reference is None:
                reference = common
            assert common == reference
        for old, new in zip(*(r["attempts"] for r in runs), strict=True):
            for field in ("initial_green_position_m", "initial_red_position_m", "seed"):
                assert old[field] == new[field]
            yield dict(seed=old["seed"], dx_mm=bias, dy_mm=-bias,
                       before=old["outcome"], after=new["outcome"],
                       before_mm=round(old["center_error_m"] * 1000, 4),
                       after_mm=round(new["center_error_m"] * 1000, 4),
                       before_steps=old["steps"], after_steps=new["steps"])


def summarize(rows):
    for bias in (0, 2, -2, None):
        part = [r for r in rows if bias is None or int(r["dx_mm"]) == bias]
        print("bias", bias, "pairs", len(part))
        masks = []
        for tag in ("before", "after"):
            ok = np.array([r[tag] == "success" for r in part])
            masks.append(ok)
            errors = [float(r[tag + "_mm"]) for r in part]
            timings = [int(r[tag + "_steps"]) for r in part]
            p, n, z = ok.mean(), len(ok), 1.96
            interval = (p + z*z/(2*n) + np.array([-1, 1])*z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))) / (1+z*z/n)
            print(tag, f"{ok.sum()}/{n}", "Wilson 95% interval", np.round(interval*100, 2),
                  "error p50/p95/max mm", np.round(np.percentile(errors, [50, 95, 100]), 3),
                  "step p50/max", np.percentile(timings, [50, 100]))
        print("recovered", (~masks[0] & masks[1]).sum(), "regressed", (masks[0] & ~masks[1]).sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("--runs", type=Path, help="Verify raw evaluator outputs and write a CSV")
    parser.add_argument("--output", type=Path, help="CSV path. Defaults to the file next to this script")
    args = parser.parse_args()
    name = "confirm" if args.suite == "robust" and not args.runs else args.suite
    csv_path = args.output or RESULT / (name + ".csv")
    if args.runs:
        pairs = list(collect(args.runs, args.suite))
        with csv_path.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(pairs[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(pairs)
    with csv_path.open(newline="") as stream:
        pairs = list(csv.DictReader(stream))
    _, starts, count = SUITES[args.suite]
    assert [int(r["seed"]) for r in pairs] == [s+i for s in starts for i in range(count)]
    assert all((int(r["dx_mm"]), int(r["dy_mm"])) == (b, -b)
               for b, start in zip((0, 2, -2), starts, strict=True)
               for r in pairs if start <= int(r["seed"]) < start + count)
    summarize(pairs)
