"""Two-arm Sort environment following the completed course Figure 6."""

from dataclasses import dataclass

import numpy as np

from track1.lift import CUBE_HALF, GRIPPER_LINKS, MIDDLE_REGION_WIDTH_M, REGION_BAND_M, LiftConfig, TabletopEnv


SORT_TARGETS = {"green": "left", "red": "right"}


@dataclass(frozen=True)
class SortConfig(LiftConfig):
    max_steps: int = 960
    success_hold_steps: int = 15
    min_spawn_separation_m: float = 0.055
    placement_clearance_limit_m: float = 0.008
    max_linear_speed_m_s: float = 0.015
    max_angular_speed_rad_s: float = 0.20


class SortEnv(TabletopEnv):
    def __init__(self, config: SortConfig = SortConfig(), **kwargs):
        right = config.region_y
        middle_start = right[1] + REGION_BAND_M
        middle = (middle_start, middle_start + MIDDLE_REGION_WIDTH_M)
        left_start = middle[1] + REGION_BAND_M
        self.region_y = {
            "right": right, "middle": middle, "left": (left_start, left_start + 0.166),
        }
        super().__init__(config, **kwargs)
        for robot in self.robots.values():
            robot.active_joints[-1].set_drive_properties(stiffness=4, damping=0.20, force_limit=0.25)

    def _arm_origins(self):
        # Both bases face +x. Joint action and proprioception order is left, right.
        return {"left": np.array([0., np.mean(self.region_y["left"]), 0.]), "right": np.zeros(3)}

    def _front_view(self):
        middle_y = np.mean(self.region_y["middle"])
        return np.array([-0.09, middle_y, 0.60]), np.array([0.20, middle_y, 0.04]), 56

    def _build_cubes(self):
        self.cubes = {
            "red": self._make_cube("red_cube", [0.85, 0.03, 0.03]),
            "green": self._make_cube("green_cube", [0.04, 0.62, 0.08]),
        }

    def region_bounds(self, region):
        return np.array([self.config.region_x, self.region_y[region]]).T

    def _reset_cubes(self, options):
        low, high = self.region_bounds("middle")
        low, high = low + CUBE_HALF, high - CUBE_HALF
        separation = self.config.min_spawn_separation_m
        if "red_xy" in options or "green_xy" in options:
            if "red_xy" not in options or "green_xy" not in options:
                raise ValueError("Provide both red_xy and green_xy for a fixed Sort start")
            xy = np.asarray([options["red_xy"], options["green_xy"]], dtype=float)
            if xy.shape != (2, 2) or not np.all(np.isfinite(xy)) or np.any(xy < low) or np.any(xy > high):
                raise ValueError("Both Sort cubes must start fully inside the middle region")
            if np.linalg.norm(xy[0] - xy[1]) < separation:
                raise ValueError(f"Sort cube centers must be at least {separation:g} m apart")
        else:
            for _ in range(200):
                xy = self.np_random.uniform(low, high, size=(2, 2))
                if np.linalg.norm(xy[0] - xy[1]) >= separation:
                    break
            else:
                raise ValueError("Could not sample two sufficiently separated Sort cubes")
        for (cube, body), center in zip(self.cubes.values(), xy, strict=True):
            self._reset_cube(cube, body, center)

    def _diagnostics(self):
        pairs = set(self._active_contacts())
        cubes = {}
        for color, (cube, body) in self.cubes.items():
            pose = cube.pose
            rotation = pose.to_transformation_matrix()[:3, :3]
            extent = CUBE_HALF * np.abs(rotation[:2]).sum(axis=1)
            target = SORT_TARGETS[color]
            low, high = self.region_bounds(target)
            position = pose.p
            inside = bool(np.all(position[:2] - extent >= low) and np.all(position[:2] + extent <= high))
            touching = {name for pair in pairs if cube.name in pair for name in pair if name != cube.name}
            target_jaws = {f"{target}_{jaw}" for jaw in GRIPPER_LINKS}
            settled = (
                "table" in touching
                and not any(name.startswith(("left_", "right_")) for name in touching)
                and np.linalg.norm(body.linear_velocity) <= self.config.max_linear_speed_m_s
                and np.linalg.norm(body.angular_velocity) <= self.config.max_angular_speed_rad_s
            )
            cubes[color] = {
                "position_m": position.copy(),
                "table_clearance_m": float(position[2] - CUBE_HALF * np.abs(rotation[2]).sum()),
                "target": target,
                "in_target": inside,
                "settled": bool(settled),
                "grasped": target_jaws.issubset(touching),
            }
        arm_contact = any(
            any(name.startswith("left_") for name in pair)
            and any(name.startswith("right_") for name in pair)
            for pair in pairs
        )
        return {"cubes": cubes, "arm_contact": arm_contact,
                "success": self._held_steps >= self.config.success_hold_steps}

    @staticmethod
    def _satisfies_task(info):
        return all(cube["in_target"] and cube["settled"] for cube in info["cubes"].values())
