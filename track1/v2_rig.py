"""Offline checks for normalized V2 measured profiles. No device I/O."""
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from track1.stack_v2 import origin, matrix, extrinsics, intrinsics


def mount(path):
    joints = {j.get("name"): j for j in ET.parse(path).getroot().findall("joint")}
    camera = joints["gripper_camera_joint"]
    if (camera.find("parent").get("link") != "gripper_link" or
            camera.find("child").get("link") != "camera_link" or camera.get("type") != "fixed"):
        raise ValueError("Unexpected wrist mounting chain")
    transform = origin(camera)
    tip = origin(joints["gripper_frame_joint"])
    cv = np.array([[0,-1,0],[0,0,-1],[1,0,0]])
    return transform, cv @ np.linalg.solve(transform, tip)[:3]


def inspect_mount(path):
    pose, wrist = mount(path)
    xyz = pose[:3,3]
    expected = Rotation.from_euler("xyz", [-3.14159,1.1344639,-1.570795853590]).as_matrix()
    corrected = bool(np.allclose(xyz,[0,.0383,-.068],atol=1e-6) and
                     np.allclose(pose[:3,:3],expected,atol=1e-5))
    return dict(corrected=corrected, xyz_mm=(1000*xyz).tolist(),
                wrist_from_tip=wrist.tolist())


def check_wrist_sources(cfg):
    sources = {}
    if "stack" in cfg["tasks"]:
        sources["stack/right"] = cfg
    if "swap" in cfg["tasks"]:
        for s in ("left","right"):
            sources["swap/"+s] = cfg["swap"]["wrists"][s]
    result = inspect_mount(cfg["urdf"])
    for side,camera in sources.items():
        if "wrist_from_tip" in camera:
            ex = extrinsics(camera["wrist_from_tip"])
            if camera.get("wrist_source") != "measured":
                raise ValueError(f"{side}: remove stale wrist_from_tip or declare wrist_source=measured after independent verification")
            print(side, "explicit measured wrist_from_tip overrides URDF",ex.tolist())
        else:
            if not result["corrected"]:
                raise ValueError(f"{side}: select the TA corrected URDF or supply independently measured wrist_from_tip")
            print(side, "TA URDF nominal wrist mount (mm)", result["xyz_mm"])


def wrist_errors(cfg, side, samples):
    """Project independently surveyed points in the corresponding arm's base frame."""
    import cv2
    from track1.console_policy import ArmMap
    from track1.kinematics import UrdfKinematics
    from joint_units import normalized_to_degrees
    from policy_v2 import scale_from_spans
    camera = cfg["swap"]["wrists"][side] if "swap" in cfg else cfg
    if side=="left" and "swap" not in cfg:
        raise ValueError("Select the Swap profile for the left wrist")
    k = intrinsics(camera["wrist_K"])
    d = matrix(camera.get("wrist_dist",[0]*5),(5,))
    ex = extrinsics(camera.get("wrist_from_tip",mount(cfg["urdf"])[1]))
    model = UrdfKinematics(cfg["urdf"])
    mapping = ArmMap(cfg["arms"][side])
    scale = scale_from_spans(cfg["encoder_spans"][side])
    rows = []
    for point in samples:
        q = matrix(point["normalized"],(6,))
        uv = matrix(point["pixel"],(2,))
        if (max(abs(q[:5]))>100 or not 0<=q[5]<=100 or np.any(uv<0) or np.any(uv>=[640,480])):
            raise ValueError("Invalid normalized reading or original pixel")
        angles = mapping.to_model(normalized_to_degrees(q,scale))[:5]
        xyz = matrix(point["base_m"],(3,))
        camera_point = ex @ np.linalg.solve(model.transform(angles),np.r_[xyz,1.])
        if camera_point[2]<=0:
            raise ValueError("Point behind wrist camera, check frame and mount")
        predicted = cv2.projectPoints(camera_point,np.zeros(3),np.zeros(3),k,d)[0].ravel()
        rows.append(dict(predicted=predicted.tolist(),error_px=float(np.linalg.norm(predicted-uv))))
    if not rows:
        raise ValueError("Supply wrist check points")
    errors = [row["error_px"] for row in rows]
    return dict(side=side,count=len(rows),rms_px=float(np.sqrt(np.mean(np.square(errors)))),
                maximum_px=max(errors),points=rows)


def swap_profile(data):
    # Use the right base frame shared with front_from_base. Never inherit a
    # standalone adapter's permission flags or synthetic calibration.
    if data.get("domain") != "measured" or data.get("fixture_only"):
        raise ValueError("Provide measured Swap data")
    fields = ("origins_m","heading_rad","buffer_xy_m","wrists","reset_deg_pct","jaws")
    cfg = {k:data[k] for k in fields}
    origins = cfg["origins_m"]
    if (not np.allclose(matrix(origins["right"],(3,)),0) or
            matrix(origins["left"],(3,))[1] <= 0 or
            abs(matrix(cfg["heading_rad"],(2,))[1])>1e-6):
        raise ValueError("Use the right base frame for Swap (right origin and heading zero)")
    matrix(cfg["buffer_xy_m"],(2,))
    for side in ("left","right"):
        spec = cfg["wrists"][side]
        if set(spec)-{"wrist_K","wrist_dist","wrist_from_tip","wrist_source"}:
            raise ValueError("Unexpected wrist setting")
    return cfg
