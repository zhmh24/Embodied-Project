"""Renderer-free Stack geometry for the normalized SO-101 console."""
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from track1.arm_spec import JOINT_NAMES
from track1.front_policy import CameraStack, FrontCubeLocator


def matrix(value, shape):
    x = np.asarray(value, dtype=float)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f"Expected finite matrix of shape {shape}")
    return x


def intrinsics(value):
    k = matrix(value, (3, 3))
    if (min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[2], [0, 0, 1])
            or not 0 < k[0, 2] < 640 or not 0 < k[1, 2] < 480):
        raise ValueError("Expected calibrated 640x480 pinhole intrinsics")
    return k


def extrinsics(value):
    t = matrix(value, (3, 4))
    r = t[:, :3]
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-4) or np.linalg.det(r) < 0:
        raise ValueError("Expected a rigid camera transform")
    return t


def origin(joint):
    node = joint.find("origin")
    pose = np.eye(4)
    pose[:3, 3] = np.fromstring(node.get("xyz"), sep=" ")
    pose[:3, :3] = Rotation.from_euler("xyz", np.fromstring(node.get("rpy"), sep=" ")).as_matrix()
    return pose


class ConsoleLocator(FrontCubeLocator):
    @classmethod
    def _bounds(cls, rgb, color):
        if color != "red":
            return super()._bounds(rgb, color)
        # Isolated red speckles in recorded frames stretch the initial box.
        # Leave edge fitting unchanged for partially occluded descent views.
        from scipy.ndimage import label
        pixels = cls._colored_pixels(rgb, color)
        if pixels is None:
            return None
        mask = np.zeros(rgb.shape[:2], dtype=bool)
        u, v = pixels.astype(int).T
        mask[v, u] = True
        groups, _ = label(mask, np.ones((3, 3)))
        largest = np.argmax(np.bincount(groups.ravel())[1:]) + 1
        pixels = pixels[groups[v, u] == largest]
        if len(pixels) < 16:
            return None
        return np.r_[pixels.min(axis=0), pixels.max(axis=0)]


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
        # Optional measured offsets for the combined V2 workflow. Standalone
        # Stack configurations retain the original identity mapping.
        arm = calibration.get("arms", {}).get("right", {})
        self.zero = matrix(arm.get("joint_zero_deg", np.zeros(5)), (5,))
        self.sign = matrix(arm.get("joint_sign", np.ones(5)), (5,))
        if not np.isin(self.sign, [-1, 1]).all():
            raise ValueError("Invalid right joint direction")
        bound = 100 * scale[:5]
        lo, hi = limits[:5].T
        ends = np.stack([np.maximum(lo,-bound), np.minimum(hi,bound)])
        lo, hi = np.sort(np.deg2rad((ends-self.zero)*self.sign),axis=0)
        self.lower = np.maximum(np.array(bounds)[:, 0], lo)
        self.upper = np.minimum(np.array(bounds)[:, 1], hi)
        if np.any(self.lower >= self.upper):
            raise ValueError("Stack has no calibrated joint range")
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


class Rectifier:
    """Cache inverse maps for the five OpenCV distortion coefficients."""
    def __init__(self, k, coefficients):
        self.coords = None
        if coefficients is None:
            return
        k1, k2, p1, p2, k3 = matrix(coefficients, (5,))
        v, u = np.indices((480, 640))
        x, y, _ = np.linalg.inv(k) @ np.stack([u, v, np.ones_like(u)]).reshape(3, -1)
        r2 = x*x + y*y
        radial = 1 + r2*(k1 + r2*(k2 + r2*k3))
        a = x*radial + 2*p1*x*y + p2*(r2+2*x*x)
        b = y*radial + 2*p2*x*y + p1*(r2+2*y*y)
        px, py, _ = k @ np.stack([a,b,np.ones_like(a)])
        self.coords = np.stack([py,px]).reshape(2,480,640).astype(np.float32)

    def __call__(self, image):
        if self.coords is None:
            return image
        from scipy.ndimage import map_coordinates
        return np.stack([map_coordinates(channel, self.coords, order=1)
                         for channel in image.transpose(2,0,1)], axis=-1)
