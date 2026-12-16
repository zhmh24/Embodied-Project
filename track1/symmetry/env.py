"""Three physical cubes. Privileged checks stay exclusively in the evaluator."""
from dataclasses import dataclass
import numpy as np

from track1.arm_spec import GRIPPER_LINKS, SWAP_PARK as PARK
from track1.sort import SortConfig, SortEnv
from track1.symmetry.task import COLORS, REFERENCE_LIMIT, aligned, errors, layout


@dataclass(frozen=True)
class SymmetryConfig(SortConfig):
    max_steps: int = 1050
    success_hold_steps: int = 30
    gripper_torque_limit_nm: float = .16


class SymmetryEnv(SortEnv):
    def __init__(self, pattern, radius_mm, config=SymmetryConfig(), **kwargs):
        self.pattern, self.radius_mm = pattern, radius_mm
        super().__init__(config, **kwargs)
        for robot in self.robots.values():
            robot.active_joints[-1].set_drive_properties(
                stiffness=4, damping=.20, force_limit=config.gripper_torque_limit_nm)

    def _build_cubes(self):
        super()._build_cubes()
        self.cubes["yellow"] = self._make_cube("yellow_cube", [1., .78, .015])

    def _reset_cubes(self, options):
        if options:
            raise ValueError("Use seeded resets")
        initial = layout(self.np_random)
        self.center = initial["yellow"].copy()
        self.fault = None
        self.lifted = set()
        for color, xy in initial.items():
            self._reset_cube(*self.cubes[color], xy)

    def _advance_physics(self):
        for _ in range(self.config.substeps):
            self.scene.step()
            contacts = list(self._active_contacts())
            for pair in contacts:
                if "yellow_cube" in pair and "table" not in pair:
                    self.fault = "reference_contact"
                if any(n.startswith("left_") for n in pair) and any(n.startswith("right_") for n in pair):
                    self.fault = "arm_contact"
            if np.linalg.norm(self.cubes["yellow"][0].pose.p[:2]-self.center) > REFERENCE_LIMIT:
                self.fault = "reference_moved"
            for side, color in (("left", "red"), ("right", "green")):
                cube = self.cubes[color][0]
                if cube.pose.p[2] > .025 and all(
                        frozenset((cube.name, side+"_"+jaw)) in contacts for jaw in GRIPPER_LINKS):
                    self.lifted.add(color)

    def _diagnostics(self):
        positions = {c: obj.pose.p[:2].copy() for c, (obj, _) in self.cubes.items()}
        delta, midpoint = errors(positions, self.center, self.pattern, self.radius_mm)
        contacts = set(self._active_contacts())
        settled = all(
            frozenset((cube.name, "table")) in contacts
            and not any(cube.name in pair and "table" not in pair for pair in contacts)
            and cube.pose.to_transformation_matrix()[2, 2] >= np.cos(np.deg2rad(8))
            and np.linalg.norm(body.linear_velocity) <= self.config.max_linear_speed_m_s
            and np.linalg.norm(body.angular_velocity) <= self.config.max_angular_speed_rad_s
            for cube, body in self.cubes.values())
        q = np.concatenate([arm.get_qpos() for arm in self.robots.values()])
        return dict(error_m=delta, midpoint_m=midpoint, settled=bool(settled),
                    parked=bool(np.max(abs(q-PARK)) < .025), fault=self.fault,
                    both_lifted=self.lifted == set(COLORS),
                    success=self._held_steps >= self.config.success_hold_steps)

    @staticmethod
    def _satisfies_task(info):
        return (not info["fault"] and info["parked"] and info["settled"] and info["both_lifted"]
                and aligned(info["error_m"], info["midpoint_m"]))
