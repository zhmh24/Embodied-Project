"""Estimate colored cube positions from calibrated front RGB."""

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from track1.arm_spec import CUBE_HALF


def recover_dim_rgb(frame):
    """Bounded common gain on dim RGB. Preserve channel ratios and frame subtype."""
    thumb = frame[::8, ::8]
    dark, white = np.percentile(thumb.max(axis=2), [5, 90])
    if white >= 150 or white < 32 or white-dark < 15:
        return frame
    lut = np.minimum(255, np.arange(256)*min(2.5, 175/white)).astype(np.uint8)
    return lut[frame].view(type(frame))


class FrontCubeLocator:
    def __init__(self, intrinsics, world_to_camera):
        self.intrinsics = np.asarray(intrinsics, dtype=float)
        self.world_to_camera = np.asarray(world_to_camera, dtype=float)
        rotation = self.world_to_camera[:, :3]
        self.camera_origin = -rotation.T @ self.world_to_camera[:, 3]
        self.pixel_to_world_ray = rotation.T @ np.linalg.inv(self.intrinsics)
        self.corners = np.array([
            [x, y, z]
            for x in (-CUBE_HALF, CUBE_HALF)
            for y in (-CUBE_HALF, CUBE_HALF)
            for z in (0, 2 * CUBE_HALF)
        ])

    @staticmethod
    def _colored_pixels(rgb, color):
        red, green, blue = rgb.transpose(2, 0, 1)
        if color == "red":
            mask = (red > 65) & (red > 1.8 * green) & (red > 1.8 * blue)
        elif color == "green":
            other = np.maximum(red, blue).astype(np.int16)
            mask = (green > 65) & (green > 1.12 * other) & (green >= other + 18)
            # A few green pixels on the robot can otherwise stretch the box across the table.
            labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
            if not count:
                return None
            sizes = np.bincount(labels.ravel())[1:]
            mask = labels == (1 + np.argmax(sizes))
        else:
            raise ValueError(f"Unsupported cube color {color!r}")
        rows, cols = np.where(mask)
        if rows.size < 16:
            return None
        return np.column_stack((cols, rows)) + 0.5

    @classmethod
    def _bounds(cls, rgb, color):
        pixels = cls._colored_pixels(rgb, color)
        if pixels is None:
            return None
        return np.r_[pixels.min(axis=0), pixels.max(axis=0)]

    @staticmethod
    def _project(corners, intrinsics, extrinsics):
        camera_points = corners @ extrinsics[:, :3].T + extrinsics[:, 3]
        pixels = camera_points @ intrinsics.T
        return pixels[:, :2] / np.maximum(pixels[:, 2:3], 0.004)

    def _projected_bounds(self, corners):
        projected = self._project(corners, self.intrinsics, self.world_to_camera)
        return np.r_[projected.min(axis=0), projected.max(axis=0)]

    def locate(self, rgb, color="red", *, max_residual_px=4,
               allow_hidden_top=False, allow_hidden_left=False):
        observed = self._bounds(rgb, color)
        if observed is None:
            return None
        center = (observed[:2] + observed[2:]) / 2
        ray = self.pixel_to_world_ray @ [*center, 1]
        if ray[2] >= -1e-6:
            return None
        initial = self.camera_origin + (CUBE_HALF - self.camera_origin[2]) / ray[2] * ray

        def residual(xy):
            corners = self.corners + [*xy, 0]
            return self._projected_bounds(corners) - observed

        fit = least_squares(residual, initial[:2])
        # Lift can lose the top of the red silhouette near the parked arm.
        # Only accept a short inward truncation with three consistent edges.
        if (allow_hidden_top and fit.success and fit.fun[1] < 0
                and np.max(np.abs(fit.fun)) > max_residual_px):
            retry = least_squares(lambda xy: residual(xy)[[0, 2, 3]], fit.x)
            if (retry.success and np.max(np.abs(retry.fun)) <= 2
                    and -12 <= residual(retry.x)[1] < 0):
                return retry.x
        # The parked right arm covers the left edge in the rectified Lift
        # view. Require a substantial, filled region and three good edges.
        # A clipped box on another side cannot justify this particular fit.
        if (allow_hidden_left and color == "red" and fit.success and fit.fun[0] < 0
                and observed[2] < self.intrinsics[0, 2]
                and np.max(np.abs(fit.fun)) > max_residual_px):
            width, height = observed[2:] - observed[:2] + 1
            pixels = self._colored_pixels(rgb, color)
            if pixels is not None and len(pixels) >= max(300, .55 * width * height):
                retry = least_squares(lambda xy: residual(xy)[1:], fit.x)
                if (retry.success and np.max(np.abs(retry.fun)) <= 2
                        and -1.25 * width <= residual(retry.x)[0] < 0):
                    return retry.x
        if not fit.success or np.linalg.norm(fit.fun, ord=np.inf) > max_residual_px:
            return None
        return fit.x

    def locate_oriented(self, rgb, color="red", *, max_residual_px=4):
        """Fit the outer silhouette of a fully visible, rotated cube at reset."""
        pixels = self._colored_pixels(rgb, color)
        if pixels is None:
            return None
        low, high = pixels.min(axis=0), pixels.max(axis=0)
        if np.any(low < 1) or np.any(high >= np.array(rgb.shape[1::-1]) - 1):
            return None
        ray = self.pixel_to_world_ray @ [*((low + high) / 2), 1.]
        if ray[2] >= -1e-6:
            return None
        seed = self.camera_origin + (CUBE_HALF - self.camera_origin[2]) / ray[2] * ray
        angles = np.arange(32) * (2 * np.pi / 32)
        directions = np.stack([np.cos(angles), np.sin(angles)])
        observed = (pixels @ directions).max(axis=0)

        def residual(pose):
            x, y, yaw = pose
            corners = Rotation.from_euler("z", yaw).apply(self.corners) + [x, y, 0.]
            uv = self._project(corners, self.intrinsics, self.world_to_camera)
            return (uv @ directions).max(axis=0) - observed

        for yaw in (0., -.4, .4):
            fit = least_squares(residual, [*seed[:2], yaw], loss="soft_l1", max_nfev=60)
            if fit.success and np.max(np.abs(fit.fun)) <= max_residual_px:
                return fit.x[:2]
        return None

    def tabletop_red_center(self, rgb, intrinsics, extrinsics, prior, yaw=0.):
        """Fit visible edges at the heading measured before the gripper occludes the cube."""
        pixels = self._colored_pixels(rgb, "red")
        if pixels is None:
            return None
        cols, rows = pixels.astype(int).T
        mask = np.zeros(rgb.shape[:2], dtype=bool)
        mask[rows, cols] = True
        boundary = mask & ~ndimage.binary_erosion(mask)
        boundary[[0, -1], :] = False
        boundary[:, [0, -1]] = False
        rows, cols = np.where(boundary)
        if len(rows) < 16:
            return None
        edges = np.column_stack((cols, rows))[::max(1, len(rows) // 200)] + 0.5

        corners = Rotation.from_euler("z", yaw).apply(self.corners) if yaw else self.corners

        def edge_errors(xy):
            world = corners + [*xy, 0]
            projected = self._project(world, intrinsics, extrinsics)
            planes = ConvexHull(projected).equations
            return (edges @ planes[:, :2].T + planes[:, 2]).max(axis=1)

        fit = least_squares(edge_errors, prior, bounds=(prior - .025, prior + .025),
                            loss="soft_l1", max_nfev=40)
        if not fit.success or np.percentile(abs(fit.fun), 75) > 2:
            return None
        return fit.x

    def refine_held_xy(self, rgb, color, pose):
        """Use the gripper model's predicted height and rotation to fit x and y."""
        observed = self._bounds(rgb, color)
        if observed is None:
            return None
        offsets = (self.corners - [0., 0., CUBE_HALF]) @ pose[:3, :3].T
        height = pose[2, 3]

        def residual(xy):
            return self._projected_bounds(offsets + [*xy, height]) - observed

        initial = pose[:2, 3]
        fit = least_squares(residual, initial)
        if not fit.success or np.linalg.norm(fit.fun, ord=np.inf) > 4:
            return None
        return fit.x if np.linalg.norm(fit.x - initial) <= 0.025 else None

    def refine_held_pose(self, front, wrist, prior, wrist_intrinsics, wrist_extrinsics):
        """Fit the red cube to its front outline and the visible wrist edges."""
        pixels = self._colored_pixels(front, "red")
        wrist_bounds = self._bounds(wrist, "red")
        if pixels is None or wrist_bounds is None:
            return None
        height, width = wrist.shape[:2]
        usable = (wrist_bounds > 1) & (wrist_bounds < [width - 1, height - 1] * 2)
        if usable.sum() < 2:
            return None
        angles = np.arange(16) * (2 * np.pi / 16)
        directions = np.column_stack((np.cos(angles), np.sin(angles)))
        observed = (pixels @ directions.T).max(axis=0)
        corners = self.corners - [0., 0., CUBE_HALF]

        def apply_delta(delta):
            rotation = Rotation.from_rotvec(delta[3:]).as_matrix() @ prior[:3, :3]
            return rotation, prior[:3, 3] + delta[:3]

        def residual(delta):
            rotation, center = apply_delta(delta)
            world = corners @ rotation.T + center
            projected = self._project(world, self.intrinsics, self.world_to_camera)
            support = (projected @ directions.T).max(axis=0)
            wrist_pixels = self._project(world, wrist_intrinsics, wrist_extrinsics)
            expected_wrist = np.r_[wrist_pixels.min(axis=0), wrist_pixels.max(axis=0)]
            # When a jaw hides a cube edge, the visible outline is shorter.
            # Weight outward residuals less, and express both images at
            # comparable scale because the wrist camera is much closer.
            front_error = support - observed
            wrist_error = (expected_wrist - wrist_bounds)[usable] * 0.20
            return np.r_[np.where(front_error > 0, front_error * 0.4, front_error),
                         wrist_error, delta[:3] * 120, delta[3:] * 2]

        extent = np.array([0.020, 0.020, 0.020, 0.56, 0.56, 0.56])
        fit = least_squares(
            residual, np.zeros(6), bounds=(-extent, extent), loss="soft_l1", max_nfev=65,
        )
        if not fit.success or np.linalg.norm(fit.fun[:16], ord=np.inf) > 4:
            return None
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = apply_delta(fit.x)
        return pose
