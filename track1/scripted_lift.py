"""Privileged, simulator-only controller for collecting Lift trajectories."""

from dataclasses import dataclass

import numpy as np
import sapien
from scipy.optimize import least_squares

from track1.lift import HOME, RightArmTabletopEnv, load_so101


@dataclass(frozen=True)
class Waypoint:
    phase: str
    target: np.ndarray
    steps: int


class ScriptedLift:
    def __init__(self, env: RightArmTabletopEnv):
        # A second robot computes FK from candidate angles without touching the
        # benchmark scene or relying on a system Pinocchio installation.
        self.kinematics = sapien.Scene([sapien.physx.PhysxCpuSystem()])
        self.model = load_so101(self.kinematics, env.urdf, visuals=False)
        self.tip = next(link for link in self.model.links if link.name == "gripper_frame_link")
        self.lower = env.action_space.low[:5].astype(float)
        self.upper = env.action_space.high[:5].astype(float)

    def _tip_transform(self, angles):
        self.model.set_qpos(np.r_[angles, HOME[-1]])
        return self.tip.entity_pose.to_transformation_matrix()

    def _solve(self, position, seed):
        radial = np.array([*position[:2], 0.])
        radial /= np.linalg.norm(radial)
        tilt = np.deg2rad(-10)
        down = np.sin(tilt) * radial + np.array([0., 0., -np.cos(tilt)])
        lateral = np.cross([0., 0., 1.], radial)

        def residual(angles):
            tip = self._tip_transform(angles)
            return np.r_[
                tip[:3, 3] - position,
                0.075 * (tip[:3, 2] - down),
                0.040 * (tip[:3, 1] - lateral),
            ]

        return self._fit(residual, seed)

    def _fit(self, residual, seed):
        # SAPIEN poses are float32, so use a finite difference larger than
        # SciPy's default step for float64 inputs.
        def jacobian(angles):
            base = residual(angles)
            return np.column_stack([
                (residual(angles + direction) - base) / 0.0002
                for direction in 0.0002 * np.eye(5)
            ])

        result = least_squares(
            residual, np.clip(seed, self.lower, self.upper),
            jac=jacobian, bounds=(self.lower, self.upper),
            max_nfev=100, ftol=1e-6, xtol=1e-6, gtol=1e-6,
        )
        return result.x, np.linalg.norm(result.fun[:3])

    def plan(self, cube_xy):
        # The jaw opening is offset from the URDF's nominal gripper frame.
        xy = np.asarray(cube_xy, dtype=float)
        x, y = xy - 0.021 * xy / np.linalg.norm(xy)
        approach, approach_error = self._solve([x, y, 0.082], HOME[:5])
        grasp, grasp_error = self._solve([x, y, 0.024], approach)
        lift, lift_error = self._solve([x, y, 0.126], grasp)
        error = max(approach_error, grasp_error, lift_error)
        # Joint limits can shorten the final waypoint. Lift only requires
        # clearance, while approach and descent must align the jaws to the cube.
        if max(approach_error, grasp_error) > 0.012 or lift_error > 0.030:
            return (), error
        return (
            Waypoint("approach", np.r_[approach, 0.60], 50),
            Waypoint("descend", np.r_[grasp, 0.60], 35),
            Waypoint("close", np.r_[grasp, 0.0], 26),
            Waypoint("lift", np.r_[lift, 0.0], 89),
        ), error
