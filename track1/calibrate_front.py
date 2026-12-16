"""Fit a fixed front camera or a tip-mounted wrist camera from measured landmarks.

Run in the course console's Python environment with NumPy and OpenCV installed.
Use raw 640 x 480 frames, before undistortion, rotation, or cropping.
Measure world coordinates in meters, with the right base at the tabletop
origin, +x into the table, +y to the robot's left, and +z up.

The measurement JSON contains image_size [width, height], intrinsics (3x3
matrix), distortion ([k1,k2,p1,p2,k3]), and two lists named fit and check.
For the front camera, each list contains rows [x_m, y_m, z_m, u_px, v_px].
Use measured K and
distortion for this camera and resolution. Spread landmarks across the
workspace, including raised landmarks when measuring working-height accuracy.
Set aside at least three distinct check landmarks before fitting.

For --camera wrist, fit and check are lists of views. Each view contains
world_from_tip (a 4x4 rigid transform for the URDF gripper_frame_link at that
exposure, translation in meters) and points (rows in the same world/UV format
as above). Supply a synchronized tip pose from surveyed geometry or from
validated joint calibration and FK. Use the raw wrist grid and its measured K
and distortion. Reserve at least one different arm pose for check; measure
across multiple poses that span the operating range. Clock/kinematic errors
enter the resulting mount estimate. An example view has this shape:
  {"world_from_tip": [[...],[...],[...],[...]], "points": [[x,y,z,u,v], ...]}

Example (a 2 px limit illustrates a team's chosen error budget):
  python -m track1.calibrate_front measurements.json --max-error-px 2 --out front.json
  python -m track1.calibrate_front wrist_measurements.json --camera wrist --max-error-px 2 --out wrist.json
Copy the resulting front or wrist object into the rig profile. Keep the inputs
and printed residuals with the run. A moved camera mount or changed capture
settings require remeasurement.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def _points(values, name, minimum, size):
    rows = np.asarray(values, dtype=np.float64)
    if (rows.ndim != 2 or rows.shape[1] != 5 or len(rows) < minimum
            or not np.isfinite(rows).all()):
        raise ValueError(f"{name} requires at least {minimum} finite rows [x_m,y_m,z_m,u_px,v_px]")
    world = np.ascontiguousarray(rows[:, :3])
    pixels = np.ascontiguousarray(rows[:, 3:])
    if np.any(pixels < 0) or np.any(pixels >= size):
        raise ValueError(f"{name} pixel coordinates must lie inside the raw frame")
    return world, pixels


def _wrist_points(views, name, size):
    if not isinstance(views, list) or not views:
        raise ValueError(f"wrist {name} must contain views with world_from_tip and points")
    poses, objects, observations = [], [], []
    for index, view in enumerate(views, start=1):
        label = f"{name} view {index}"
        pose = np.asarray(view["world_from_tip"], dtype=np.float64)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError(f"{label} requires a finite 4x4 world_from_tip matrix")
        rotation = pose[:3, :3]
        if (not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6)
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5)):
            raise ValueError(f"{label} world_from_tip must be a rigid transform with proper rotation")
        world, pixels = _points(view["points"], label, 1, size)
        objects.append((world - pose[:3, 3]) @ rotation)
        observations.append(pixels)
        poses.append(pose)
    return (np.concatenate(objects), np.concatenate(observations)), poses


def calibrate(data, max_error_px, camera="front"):
    """Return a console-compatible camera object and per-point residuals in pixels."""
    if camera not in ("front", "wrist"):
        raise ValueError("camera must be front or wrist")
    if not np.isfinite(max_error_px) or max_error_px <= 0:
        raise ValueError("max_error_px must be finite and positive")
    size = np.asarray(data["image_size"])
    if not np.array_equal(size, [640, 480]):
        raise ValueError("image_size must match the console capture grid [640, 480]")
    k = np.asarray(data["intrinsics"], dtype=np.float64)
    d = np.asarray(data["distortion"], dtype=np.float64)
    if (k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k[2], [0, 0, 1]) or not np.allclose([k[0, 1], k[1, 0]], 0)):
        raise ValueError("intrinsics must be a finite, zero-skew OpenCV camera matrix")
    if d.shape != (5,) or not np.isfinite(d).all():
        raise ValueError("distortion must contain five finite OpenCV coefficients [k1,k2,p1,p2,k3]")
    if camera == "front":
        fit = _points(data["fit"], "fit", 6, size)
        check = _points(data["check"], "check", 3, size)
    else:
        fit, fit_poses = _wrist_points(data["fit"], "fit", size)
        check, check_poses = _wrist_points(data["check"], "check", size)
        if any(np.allclose(train, test, atol=1e-6) for train in fit_poses for test in check_poses):
            raise ValueError("each check view must use a tip pose held out from fitting")
    for name, (points, _), minimum in (("fit", fit, 6), ("check", check, 3)):
        if len(points) < minimum or np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
            raise ValueError(f"{name} needs at least {minimum} landmarks spanning at least two dimensions")
    all_points = np.concatenate([fit[0], check[0]])
    if len(np.unique(all_points, axis=0)) != len(all_points):
        raise ValueError("each measured landmark in its reference frame must occur only once across fit and check")
    ok, rvec, tvec = cv2.solvePnP(*fit, k, d, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError("solvePnP could not estimate the camera pose")
    rotation = cv2.Rodrigues(rvec)[0]
    extrinsic = np.column_stack([rotation, tvec])
    depths = all_points @ rotation[2] + tvec[2, 0]
    if not np.isfinite(extrinsic).all() or np.any(depths <= 0):
        raise ValueError("all measured landmarks must be in front of the estimated camera")
    if camera == "front" and (-rotation.T @ tvec)[2, 0] <= 0:
        raise ValueError("estimated front camera must be above the table")
    residuals = {}
    for name, (points, pixels) in (("fit", fit), ("check", check)):
        projected = cv2.projectPoints(points, rvec, tvec, k, d)[0].reshape(-1, 2)
        errors = np.linalg.norm(projected - pixels, axis=1)
        if not np.isfinite(errors).all():
            raise ValueError(f"{name} reprojection errors are non-finite")
        index = int(np.argmax(errors))
        if errors[index] > max_error_px:
            raise ValueError(f"{name} row {index + 1} error {errors[index]:.3f} px exceeds "
                             f"limit {max_error_px:g} px")
        residuals[name] = errors.tolist()
    return {
        "intrinsics": k.tolist(), "distortion": d.tolist(), "image_size": [640, 480],
        ("world_to_camera" if camera == "front" else "wrist_from_tip"): extrinsic.tolist(),
    }, residuals


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("--camera", choices=["front", "wrist"], default="front")
    parser.add_argument("--max-error-px", type=float, required=True,
                        help="Maximum permitted raw-pixel Euclidean error for every fit and check point")
    parser.add_argument("--out", type=Path, required=True, help="New JSON file containing the camera object")
    args = parser.parse_args()
    try:
        data = json.loads(args.measurements.read_text(encoding="utf-8-sig"))
        camera, residuals = calibrate(data, args.max_error_px, args.camera)
        with args.out.open("x", encoding="utf-8") as output:
            json.dump({args.camera: camera}, output, indent=2, allow_nan=False)
            output.write("\n")
    except (OSError, KeyError, TypeError, ValueError, cv2.error) as error:
        parser.exit(1, f"Calibration failed: {error}\n")
    for name, errors in residuals.items():
        rms = np.sqrt(np.mean(np.square(errors)))
        print(f"{name}: n={len(errors)}, RMS={rms:.3f} px, max={max(errors):.3f} px, "
              f"errors_px={[round(e, 3) for e in errors]}")


if __name__ == "__main__":
    main()
