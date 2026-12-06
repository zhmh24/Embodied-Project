"""Gymnasium environment for right-arm red-on-green Stack."""

from dataclasses import dataclass

import numpy as np

from track1.lift import CUBE_HALF, GRIPPER_LINKS, LiftConfig, TabletopEnv


@dataclass(frozen=True)
class StackConfig(LiftConfig):
    gripper_torque_limit_nm: float = 0.64
    max_steps: int = 700
    success_hold_steps: int = 15
    min_spawn_separation_m: float = 0.065
    center_tolerance_m: float = 0.004
    height_tolerance_m: float = 0.002
    max_tilt_deg: float = 8.0
    max_linear_speed_m_s: float = 0.015
    max_angular_speed_rad_s: float = 0.20


class StackEnv(TabletopEnv):
    def __init__(self, config: StackConfig = StackConfig(), **kwargs):
        super().__init__(config, **kwargs)

    def _build_cubes(self):
        self.red, self.red_body = self._make_cube("red_cube", [0.85, 0.03, 0.03])
        self.green, self.green_body = self._make_cube("green_cube", [0.04, 0.62, 0.08])

    def _reset_cubes(self, options):
        separation = self.config.min_spawn_separation_m
        if "red_xy" in options or "green_xy" in options:
            if "red_xy" not in options or "green_xy" not in options:
                raise ValueError("Provide both red_xy and green_xy for a fixed Stack start")
            red_xy = np.asarray(options["red_xy"], dtype=float)
            green_xy = np.asarray(options["green_xy"], dtype=float)
            self._validate_cube_xy(red_xy)
            self._validate_cube_xy(green_xy)
            if np.linalg.norm(red_xy - green_xy) < separation:
                raise ValueError(f"Stack cube centers must be at least {separation:g} m apart")
        else:
            low, high = self._cube_center_bounds()
            for _ in range(200):
                red_xy, green_xy = self.np_random.uniform(low, high, size=(2, 2))
                if np.linalg.norm(red_xy - green_xy) >= separation:
                    break
            else:
                raise ValueError("Could not sample two sufficiently separated cube positions")
        self._reset_cube(self.red, self.red_body, red_xy)
        self._reset_cube(self.green, self.green_body, green_xy)

    def _diagnostics(self):
        red_pose, green_pose = self.red.pose, self.green.pose
        red_p, green_p = red_pose.p, green_pose.p
        pairs = set(self._active_contacts())
        red_jaws = {jaw for jaw in GRIPPER_LINKS if frozenset((self.red.name, jaw)) in pairs}
        jaws_touch = any(
            frozenset((cube.name, jaw)) in pairs
            for cube in (self.red, self.green) for jaw in GRIPPER_LINKS
        )
        bodies = (self.red_body, self.green_body)
        vertical = np.array([pose.to_transformation_matrix()[2, :3] for pose in (red_pose, green_pose)])
        tilts = np.rad2deg(np.arccos(np.clip(np.abs(vertical[:, 2]), 0., 1.)))
        return {
            "red_position_m": red_p.copy(),
            "green_position_m": green_p.copy(),
            "center_error_m": float(np.linalg.norm(red_p[:2] - green_p[:2])),
            "height_error_m": abs(float(red_p[2] - green_p[2]) - 2 * CUBE_HALF),
            "vertical_gap_m": float(red_p[2] - green_p[2] - CUBE_HALF * np.abs(vertical).sum()),
            "stack_contact": frozenset((self.red.name, self.green.name)) in pairs,
            "green_on_table": frozenset((self.green.name, "table")) in pairs,
            "max_tilt_deg": float(max(tilts)),
            "max_linear_speed_m_s": float(max(np.linalg.norm(body.linear_velocity) for body in bodies)),
            "max_angular_speed_rad_s": float(max(np.linalg.norm(body.angular_velocity) for body in bodies)),
            "grasped": red_jaws == GRIPPER_LINKS,
            "jaws_touch": jaws_touch,
            "success": self._held_steps >= self.config.success_hold_steps,
        }

    def _satisfies_task(self, info):
        return (
            info["stack_contact"] and info["green_on_table"] and not info["jaws_touch"]
            and info["center_error_m"] <= self.config.center_tolerance_m
            and info["height_error_m"] <= self.config.height_tolerance_m
            and info["max_tilt_deg"] <= self.config.max_tilt_deg
            and info["max_linear_speed_m_s"] <= self.config.max_linear_speed_m_s
            and info["max_angular_speed_rad_s"] <= self.config.max_angular_speed_rad_s
        )
