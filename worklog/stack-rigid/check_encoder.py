"""Test encoded target heights offline with the official V2 conversion."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from track1.arm_spec import COURSE_URDF, JOINT_NAMES
from track1.stack_demos import episodes, stages
from track1.stack_v2 import ConsoleStack


def test(console, dataset):
    sys.path.insert(0, str(console.resolve() / "scripts"))
    from joint_units import degrees_to_normalized, normalized_to_degrees, SINGLE_LIMITS_DEG

    source = COURSE_URDF.parents[2] / "calibration/robot_joints/eai-robot-right-follower-arm.json"
    cal = json.loads(source.read_text())
    spans = np.array([cal[k]["range_max"]-cal[k]["range_min"] for k in JOINT_NAMES[:5]])
    scale = np.r_[spans*360/4095/200, 1.]
    k = [[330., 0., 320.], [0., 330., 240.], [0., 0., 1.]]
    ex = [[1., 0, 0, -.23], [0, -1., 0, 0.], [0, 0, -1., .39]]
    cfg = dict(front_K=k, wrist_K=k, front_from_base=ex, offline_only=True)
    limits = SINGLE_LIMITS_DEG
    legacy = ConsoleStack(COURSE_URDF, cfg, scale, limits)
    assert not legacy.encoder_contact
    np.testing.assert_allclose(legacy._support_height(np.zeros(5)), legacy._tip_transform(np.zeros(5))[2, 3])
    cfg.update(rigid_tracking=True, wrist_from_tip=np.eye(3, 4).tolist())
    controller = ConsoleStack(COURSE_URDF, cfg, scale, limits)
    assert controller.encoder_contact and np.isnan(controller._support_height(np.zeros(5)))
    assert not controller.occlusion_tracking and not controller.rescan_home
    old = ConsoleStack(COURSE_URDF, dict(cfg, encoder_contact=False), scale, limits)
    assert not old.encoder_contact
    for bad in [None, 1, "true"]:
        try:
            ConsoleStack(COURSE_URDF, dict(cfg, encoder_contact=bad), scale, limits)
        except ValueError as error:
            assert "encoder_contact" in str(error)
        else:
            raise AssertionError("Accepted a non-boolean contact setting")

    readings, interior = [], []
    for _, _, q, action in episodes(dataset):
        readings.append(q)
        segment = stages(q, action)
        if segment:
            interior.append(q[segment["close"] + 6:segment["release"] - 6, 5])
    # The segment detector itself uses jaw position. This checks consistency
    # only. It does not label successful grasps or rule out slippage.
    widths = np.concatenate(interior)
    profile = Path(__file__).resolve().parents[2] / "track1/stack_v2_profile.json"
    lo, hi = json.loads(profile.read_text())["band"]
    assert len(interior) == 98 and len(widths) == 6921 and lo <= widths.min() <= widths.max() <= hi
    print("Median, min and max observed opening inside held segments (%)",
          np.round(np.percentile(widths, [50, 0, 100]), 3))
    rows = np.concatenate(readings)
    assert rows.shape == (24883, 6)
    # Treat measured samples as hypothetical targets to exercise float32
    # boundaries. No trajectory or command is sent anywhere.
    degrees = normalized_to_degrees(rows, scale)
    native = degrees_to_normalized(degrees, scale)
    wanted = np.floor(degrees[:, :5].astype(float)*4095/360 + spans/2)
    radians = (wanted-spans/2)*(2*np.pi/4095)
    predicted = []
    for row in native:
        controller.record_command(row)
        predicted.append(controller._sent_arm_rad)
    np.testing.assert_allclose(predicted, radians, atol=1e-12, rtol=0.)
    for i in range(0, len(rows), 113):
        planned = np.deg2rad(degrees[i, :5].astype(float))
        controller.record_command(native[i])
        expected = controller._tip_transform(radians[i])[2, 3]
        assert abs(controller._support_height(planned)-expected) < 1e-10
        # A command still more than one encoder tick short is not a valid
        # reference for the vertical contact test.
        assert np.isnan(controller._support_height(planned+.01))
    print("Encoded targets matched", len(rows), "samples,", wanted.size,
          "arm ticks. Missing and rate-limited targets rejected.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("console", type=Path)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    test(args.console, args.dataset)
