"""Estimate the stationary red cube's tabletop position from front RGB."""

import numpy as np
from scipy.optimize import least_squares

from track1.lift import CUBE_HALF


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

    def locate(self, rgb):
        red, green, blue = rgb.transpose(2, 0, 1)
        rows, cols = np.where((red > 65) & (red > 1.8 * green) & (red > 1.8 * blue))
        if rows.size < 16:
            return None
        observed = np.array([cols.min(), rows.min(), cols.max(), rows.max()]) + 0.5
        center = (observed[:2] + observed[2:]) / 2
        ray = self.pixel_to_world_ray @ [*center, 1]
        if ray[2] >= -1e-6:
            return None
        initial = self.camera_origin + (CUBE_HALF - self.camera_origin[2]) / ray[2] * ray

        def residual(xy):
            corners = self.corners + [*xy, 0]
            camera_points = corners @ self.world_to_camera[:, :3].T + self.world_to_camera[:, 3]
            pixels = camera_points @ self.intrinsics.T
            projected = pixels[:, :2] / pixels[:, 2:3]
            return np.r_[projected.min(axis=0), projected.max(axis=0)] - observed

        fit = least_squares(residual, initial[:2])
        if not fit.success or np.linalg.norm(fit.fun, ord=np.inf) > 4:
            return None
        return fit.x
