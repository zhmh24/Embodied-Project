"""Prepare and inspect the corrected SO-101 wrist mount without opening a device."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from track1.arm_spec import COURSE_URDF


ORIGINAL_SHA = "5c9544efb6ebb38f65301635e6a96d7e8e1233447d29254be511150b85eb8415"
CORRECTED_SHA = "5a33a31f925c729af42ae772696862b54c51c639b220f45c0e9baed049f4cd38"
PREPARED = COURSE_URDF.with_name("so101_stack.urdf")
CV_FROM_SAPIEN = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])


def _checked(data):
    if sha256(data).hexdigest() != CORRECTED_SHA:
        raise ValueError("Expected the Dec 16 SO-101 file. For a different model, use --urdf explicitly.")
    return data


def prepare(source, dest=PREPARED):
    """Place the supplied file next to the original meshes. Never replace a model."""
    data = _checked(Path(source).read_bytes().replace(b"\r\n", b"\n"))
    for mesh in ET.fromstring(data).iter("mesh"):
        path = dest.parent / mesh.attrib["filename"]
        if not path.is_file():
            raise FileNotFoundError(f"Extract the reference model first. Missing {path}")
    try:
        stream = dest.open("xb")
    except FileExistsError:
        if dest.read_bytes() != data:
            raise FileExistsError(f"Refusing to replace {dest}") from None
    else:
        with stream:
            stream.write(data)
    return dest


def stack_urdf():
    """Only an explicitly prepared Stack model takes priority over the course copy."""
    if PREPARED.is_file():
        _checked(PREPARED.read_bytes())
        return PREPARED
    return COURSE_URDF


def origin(joint):
    node = joint.find("origin")
    pose = np.eye(4)
    pose[:3, 3] = np.fromstring(node.get("xyz"), sep=" ")
    pose[:3, :3] = Rotation.from_euler("xyz", np.fromstring(node.get("rpy"), sep=" ")).as_matrix()
    return pose


def wrist_from_tip(camera, tip):
    """Convert gripper-link poses to the pinhole transform used for projection."""
    return CV_FROM_SAPIEN @ np.linalg.solve(camera, tip)[:3]


def nominal_wrist(urdf):
    root = ET.parse(urdf)
    joints = []
    for name, child in [("gripper_camera_joint", "camera_link"), ("gripper_frame_joint", "gripper_frame_link")]:
        joint = root.find(f"joint[@name='{name}']")
        if (joint is None or joint.get("type") != "fixed" or joint.find("parent").get("link") != "gripper_link"
                or joint.find("child").get("link") != child):
            raise ValueError(f"Expected a fixed gripper_link to {child} joint")
        joints.append(origin(joint))
    return wrist_from_tip(*joints)


def center(pose):
    """Camera center in tip coordinates, in metres."""
    return -pose[:, :3].T @ pose[:, 3]


def report(urdf, calibration):
    """Describe nominal and actual transforms without changing the active calibration."""
    from track1.stack_v2 import extrinsics
    pose = nominal_wrist(urdf)
    supplied = "wrist_from_tip" in calibration
    used = extrinsics(calibration["wrist_from_tip"]) if supplied else pose
    source = "JSON wrist_from_tip" if supplied else "URDF"
    original = sha256(Path(urdf).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == ORIGINAL_SHA
    print("Stack URDF", urdf)
    print("Active wrist source", source, "center in tip frame (mm)", np.round(1000 * center(used), 3))
    if supplied:
        difference = np.linalg.norm(center(used) - center(pose)) * 1000
        angle = np.rad2deg(np.arccos(np.clip(used[2, :3] @ pose[2, :3], -1., 1.)))
        print(f"Compared with URDF, center distance {difference:.2f} mm, optical axis angle {angle:.2f} deg")
        if center(pose)[1] * center(used)[1] < 0:
            print("WARNING: JSON and URDF put the camera on opposite sides. Check frames and mounting.")
    if original:
        print("Original reference geometry. Use python -m track1.stack_mount --prepare FILE for the Dec 16 mount.")
    if not supplied:
        print("Nominal mount only. No measured wrist_from_tip in this configuration.")
    return used


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--prepare", type=Path, help="Check and stage the Dec 16 SO-101 URDF for Stack")
    choice.add_argument("--urdf", type=Path, help="Inspect a specific model without copying it")
    parser.add_argument("--camera", type=Path, help="Compare with the active calibration JSON")
    args = parser.parse_args()
    try:
        path = prepare(args.prepare) if args.prepare else args.urdf or stack_urdf()
        calibration = json.loads(args.camera.read_text()) if args.camera else {}
        report(path, calibration)
    except (OSError, ValueError, ET.ParseError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
