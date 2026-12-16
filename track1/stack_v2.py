"""Renderer-free Stack geometry for the normalized SO-101 console."""
import xml.etree.ElementTree as ET

import numpy as np

from track1.arm_spec import JOINT_NAMES
from track1.front_policy import CameraStack, FrontCubeLocator
from track1.stack_mount import origin, wrist_from_tip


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


class PrintedStackLocator(ConsoleLocator):
    """Fill internal letter holes before scoring either visible silhouette."""

    @classmethod
    def _colored_pixels(cls, rgb, color):
        from track1.real_front import LetterLocator
        return LetterLocator._colored_pixels(rgb, color)


def calibrated_limits(calibration, scale, limits, bounds):
    # Optional measured offsets for the combined V2 workflow. Standalone
    # Stack configurations retain the original identity mapping.
    arm = calibration.get("arms", {}).get("right", {})
    zero = matrix(arm.get("joint_zero_deg", np.zeros(5)), (5,))
    sign = matrix(arm.get("joint_sign", np.ones(5)), (5,))
    if not np.isin(sign, [-1, 1]).all():
        raise ValueError("Invalid right joint direction")
    bound = 100 * scale[:5]
    lo, hi = limits[:5].T
    ends = np.stack([np.maximum(lo,-bound), np.minimum(hi,bound)])
    lo, hi = np.sort(np.deg2rad((ends-zero)*sign),axis=0)
    lower = np.maximum(np.array(bounds)[:, 0], lo)
    upper = np.minimum(np.array(bounds)[:, 1], hi)
    if np.any(lower >= upper):
        raise ValueError("Stack has no calibrated joint range")
    return zero, sign, lower, upper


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
        from track1.real_front import TableLocator
        locator = TableLocator if calibration.get("recorded_view") in ("sort","sort_late") else ConsoleLocator
        self.recorded_stack = calibration.get("recorded_view") == "stack"
        self.rigid_tracking = calibration.get("rigid_tracking", False)
        if type(self.rigid_tracking) is not bool:
            raise ValueError("rigid_tracking must be a boolean")
        self.encoder_contact = calibration.get("encoder_contact", self.rigid_tracking)
        if type(self.encoder_contact) is not bool:
            raise ValueError("encoder_contact must be a boolean")
        self._arm_spans = np.rint(scale[:5] * 4095 * 200 / 360)
        self._sent_arm_rad = None
        if self.rigid_tracking:
            if "wrist_from_tip" not in calibration:
                raise ValueError("Rigid tracking requires measured wrist_from_tip")
            if self.recorded_stack:
                locator = PrintedStackLocator
        self.locator = locator(intrinsics(calibration.get("rectified_K", calibration["front_K"])),
                               extrinsics(calibration["front_from_base"]))
        if self.locator.camera_origin[2] <= 0:
            raise ValueError("Front camera must be above table in right base coordinates")
        self.wrist_intrinsics = intrinsics(calibration["wrist_K"])
        if "wrist_from_tip" in calibration:
            self.wrist_from_tip = extrinsics(calibration["wrist_from_tip"])
        else:
            camera = origin(joints["gripper_camera_joint"])
            self.wrist_from_tip = wrist_from_tip(camera, self.tip_frame)
        self.held_ticks = 0
        self.rectify = {
            "front": Rectifier(intrinsics(calibration["front_K"]), calibration.get("front_dist"),
                               calibration.get("rectified_K")),
            "wrist": Rectifier(self.wrist_intrinsics, calibration.get("wrist_dist")),
        }
        self.cross_view_calibration = calibration.get("cross_view") is True
        self.refined_tracking = self.rigid_tracking and self.cross_view_calibration
        for name in ("auto_table", "visual_feedback"):
            if type(calibration.get(name, False)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        self.visual_feedback = calibration.get("visual_feedback", False)
        self.occlusion_tracking = self.refined_tracking and self.visual_feedback

    def align_front(self, cfg, rgb, task):
        """Validate once per episode before allowing the first target."""
        from track1.real_front import check_view
        if not cfg.get("auto_table") or np.any(cfg.get("correction_mm", [0, 0])):
            check_view(cfg, rgb, task)
            return None
        from track1.table_alignment import align_view
        self.locator, report = align_view(self.locator, self.rectify["front"], rgb, task,
                                          cfg.get("recorded_view"))
        print("Table alignment", report, flush=True)
        return report

    def _green_pose(self, image):
        xy, quality = super()._green_pose(image)
        if not self.recorded_stack or xy is None or quality >= .80:
            return xy, quality
        from track1.real_front import silhouette_pose
        from track1.stack_tracking import silhouette_overlap
        # A letter can cut through the outer edge. Fit the same bounded
        # support-line model as for red, with the green color mask.
        fit = silhouette_pose(self.locator, image, xy, color="green")
        if fit is None:
            return xy, quality
        center, yaw = fit
        return center, silhouette_overlap(self.locator, image, "green", center, yaw)

    def _initial_pose(self, image, red, locator=None):
        if not self.recorded_stack:
            return super()._initial_pose(image, red, locator)
        # Printed side letters split the red mask. Only change the initial
        # front silhouette, never the wrist or the guarded descent checks.
        from track1.real_front import TableLocator, LetterLocator
        for cls in (LetterLocator, TableLocator):
            candidate = cls(self.locator.intrinsics, self.locator.world_to_camera)
            center, yaw = super()._initial_pose(image, red, candidate)
            if (center is not None and np.linalg.norm(center-red)<.009
                    and .15<=center[0]<=.314 and abs(center[1])<=.083):
                return center, yaw
        from track1.real_front import LowContrastLocator, inset_red_pose, silhouette_pose
        result = silhouette_pose(self.locator, image, red)
        if result is None and self.rigid_tracking:
            result = silhouette_pose(self.locator, image, red, mask=LowContrastLocator)
        if result is None and self.rigid_tracking:
            result = inset_red_pose(self.locator, image, red)
        return result if result is not None else (None, 0.)

    def _tip_transform(self, angles):
        pose = np.eye(4)
        for frame, c, s in zip(self.frames, np.cos(angles), np.sin(angles), strict=True):
            pose = pose @ frame
            pose[:, :2] = pose[:, :2] @ [[c, -s], [s, c]]
        return pose @ self.tip_frame

    def record_width(self, percent):
        lo, hi = self.profile["band"]
        self.held_ticks = self.held_ticks + 1 if lo <= percent <= hi else 0

    def record_command(self, native):
        """Predict the integer arm targets encoded by the last normalized action."""
        if self.encoder_contact:
            spans = self._arm_spans
            ticks = np.floor((native[:5].astype(float) + 100.) * spans / 200.)
            degrees = (ticks - spans / 2) * (360. / 4095)
            self._sent_arm_rad = np.deg2rad((degrees - self.zero) * self.sign)

    def _support_height(self, angles):
        if not self.encoder_contact:
            return super()._support_height(angles)
        # Ignore quantization as a source of apparent contact. A target that
        # is still rate-limited by more than one tick cannot establish support.
        sent = self._sent_arm_rad
        if sent is None or np.max(abs(angles - sent)) > 2 * np.pi / 4095 + 1e-6:
            return float("nan")
        return self._tip_transform(sent)[2, 3]

    def _has_grip(self, joints):
        # The sixth component is always measured percent in this backend.
        lo, hi = self.profile["band"]
        return self.held_ticks >= 6 and lo <= joints[5] <= hi


class Rectifier:
    """Cache inverse maps for the five OpenCV distortion coefficients."""
    def __init__(self, k, coefficients, output_k=None):
        self.coords = None
        if coefficients is None:
            if output_k is None:
                return
            coefficients = np.zeros(5)
        k1, k2, p1, p2, k3 = matrix(coefficients, (5,))
        v, u = np.indices((480, 640))
        x, y, _ = np.linalg.inv(k if output_k is None else intrinsics(output_k)) @ np.stack([u, v, np.ones_like(u)]).reshape(3, -1)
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
