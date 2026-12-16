"""Renderer-free Stack geometry for the normalized SO-101 console."""
import xml.etree.ElementTree as ET

import numpy as np

from track1.arm_spec import JOINT_NAMES
from track1.feedback_policy import CameraStack, FrontCubeLocator
from track1.stack_mount import origin
from track1.stack_v2 import intrinsics, extrinsics, Rectifier, ConsoleLocator, calibrated_limits


class ExteriorLocator(ConsoleLocator):
    """Optional real RGB cleanup. Keep the largest blob and fill enclosed print."""
    @staticmethod
    def _colored_pixels(rgb, color):
        from scipy.ndimage import binary_fill_holes, label
        pixels = FrontCubeLocator._colored_pixels(rgb, color)
        if pixels is None:
            return None
        cols, rows = pixels.astype(int).T
        x0, y0 = cols.min(), rows.min()
        mask = np.zeros((int(np.ptp(rows)) + 1, int(np.ptp(cols)) + 1), bool)
        mask[rows - y0, cols - x0] = True
        if color == "red":
            regions, _ = label(mask, np.ones((3, 3)))
            mask = regions == (np.argmax(np.bincount(regions.ravel())[1:]) + 1)
        if mask.sum() < 16:
            return None
        v, u = np.where(binary_fill_holes(mask))
        return np.column_stack((u + x0, v + y0)) + .5


class ConsoleStack(CameraStack):
    """Same waypoint generator as CameraStack, with FK from the course URDF."""

    def __init__(self, urdf, calibration, scale, limits):
        joints = {j.get("name"): j for j in ET.parse(urdf).getroot().findall("joint")}
        chain = [joints[name] for name in JOINT_NAMES[:5]]
        parent = "base_link"
        bounds = []
        self.frames = []
        for joint in chain:
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            if joint.find("parent").get("link") != parent or not np.array_equal(axis, [0, 0, 1]):
                raise ValueError("Unexpected SO-101 joint chain")
            parent = joint.find("child").get("link")
            self.frames.append(origin(joint))
            bounds.append([float(joint.find("limit").get(k)) for k in ("lower", "upper")])
        self.tip_frame = origin(joints["gripper_frame_joint"])
        self.zero, self.sign, self.lower, self.upper = calibrated_limits(calibration, scale, limits, bounds)
        locator = ExteriorLocator if calibration.get("outer_contours") is True else ConsoleLocator
        self.locator = locator(intrinsics(calibration["front_K"]),
                               extrinsics(calibration["front_from_base"]))
        if self.locator.camera_origin[2] <= 0:
            raise ValueError("Front camera must be above table in right base coordinates")
        self.wrist_intrinsics = intrinsics(calibration["wrist_K"])
        if "wrist_from_tip" in calibration:
            self.wrist_from_tip = extrinsics(calibration["wrist_from_tip"])
        else:
            camera = origin(joints["gripper_camera_joint"])
            cv = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
            self.wrist_from_tip = cv @ np.linalg.solve(camera, self.tip_frame)[:3]
        self.held_ticks = 0
        self.rectify = {
            "front": Rectifier(self.locator.intrinsics, calibration.get("front_dist")),
            "wrist": Rectifier(self.wrist_intrinsics, calibration.get("wrist_dist")),
        }
        self.cross_view_calibration = calibration.get("cross_view") is True
        self.visual_feedback = calibration.get("visual_feedback") is True
        self.placement_feedback = calibration.get("placement_feedback") is True
        if self.visual_feedback and self.cross_view_calibration:
            raise ValueError("Select visual_feedback or cross_view, not both")

    def _nominal_tip(self, angles):
        pose = np.eye(4)
        for frame, c, s in zip(self.frames, np.cos(angles), np.sin(angles), strict=True):
            pose = pose @ frame
            pose[:, :2] = pose[:, :2] @ [[c, -s], [s, c]]
        return pose @ self.tip_frame

    def record_width(self, percent):
        lo, hi = self.profile["band"]
        self.held_ticks = self.held_ticks + 1 if lo <= percent <= hi else 0

    def _has_grip(self, joints):
        # The sixth component is always measured percent in this backend.
        lo, hi = self.profile["band"]
        return self.held_ticks >= 6 and lo <= joints[5] <= hi
