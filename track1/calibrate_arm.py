"""Fit one follower's console-to-URDF map from independently measured poses.

Input JSON has fit and check arrays of records, each with six-value console
(degrees, percent) and model_rad (independently measured URDF coordinates)
vectors. Include closed and open jaw endpoints among fit poses. Move every
axis across multiple angles and include a separate intermediate check pose.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from track1.console_policy import ArmMap, array, CONSOLE_HIGH, CONSOLE_LOW
from track1.arm_spec import JOINT_NAMES


def readings(data, group, minimum):
    samples = data[group]
    if len(samples) < minimum:
        raise ValueError(f"Require at least {minimum} {group} poses")
    native = np.stack([array(s["console"], (6,), "console") for s in samples])
    model = np.stack([array(s["model_rad"], (6,), "model_rad") for s in samples])
    if np.any(native < CONSOLE_LOW) or np.any(native > CONSOLE_HIGH):
        raise ValueError(f"{group} contains a pose outside the console command range")
    return native, model


def calibrate(data, angle_error_deg=2., jaw_error_percent=3.):
    if not (np.isfinite([angle_error_deg, jaw_error_percent]).all()
            and angle_error_deg > 0 and jaw_error_percent > 0):
        raise ValueError("Calibration tolerances must be finite and positive")
    native, model = readings(data, "fit", 2)
    check_native, check_model = readings(data, "check", 1)
    for axis, name in enumerate(JOINT_NAMES):
        if not any(np.min(abs(model[:, axis] - value)) > 1e-5 for value in check_model[:, axis]):
            raise ValueError(f"Supply a held-out {name} angle different from its fit angles")
    angles = np.rad2deg(model[:, :5])
    signs, zeros = [], []
    for j, name in enumerate(JOINT_NAMES[:5]):
        candidates = []
        for sign in (-1, 1):
            offsets = native[:, j] - sign * angles[:, j]
            zero = float(np.median(offsets))
            if np.max(np.abs(offsets - zero)) <= angle_error_deg:
                candidates.append((sign, zero))
        if len(candidates) != 1:
            raise ValueError(f"{name}: unable to determine a unique sign and zero within tolerance")
        sign, zero = candidates[0]
        signs.append(sign)
        zeros.append(zero)
    endpoints = [np.argmin(model[:, 5]), np.argmax(model[:, 5])]
    spec = {"joint_zero_deg": zeros, "joint_sign": signs,
            "gripper_rad": model[endpoints, 5].tolist(),
            "gripper_percent": native[endpoints, 5].tolist()}
    mapping = ArmMap(spec)
    errors = {}
    limits = np.r_[[angle_error_deg] * 5, jaw_error_percent]
    for group, observed, poses in (("fit", native, model), ("check", check_native, check_model)):
        residual = abs(mapping.to_console(poses) - observed).max(axis=0)
        if np.any(residual > limits):
            j = int(np.argmax(residual / limits))
            raise ValueError(f"{group} {JOINT_NAMES[j]} max native residual {residual[j]:.3f} "
                             f"exceeds {limits[j]:g}")
        errors[group] = residual.tolist()
    return spec, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("--side", choices=["left", "right"], required=True)
    parser.add_argument("--out", type=Path, required=True, help="New JSON fragment for the rig profile")
    parser.add_argument("--angle-error-deg", type=float, default=2.)
    parser.add_argument("--jaw-error-percent", type=float, default=3.)
    args = parser.parse_args()
    data = json.loads(args.samples.read_text(encoding="utf-8-sig"))
    spec, residuals = calibrate(data, args.angle_error_deg, args.jaw_error_percent)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump({"arms": {args.side: spec}}, out, indent=2)
        out.write("\n")
    print("Max absolute residual per joint (degrees, final joint percent)")
    print(json.dumps(residuals, indent=2))


if __name__ == "__main__":
    main()
