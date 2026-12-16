"""Privileged, simulator-only controller for collecting Lift trajectories."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from track1.arm_spec import HOME


@dataclass(frozen=True)
class Waypoint:
    phase: str
    target: np.ndarray
    steps: int


class ArmPlanner:
    def __init__(self, urdf, low, high, *, kinematics=None):
        self.urdf_fk = kinematics
        if kinematics is None:
            import sapien
            from track1.lift import load_so101

            # Simulated FK uses a second robot without moving the benchmark scene.
            self.kinematics = sapien.Scene([sapien.physx.PhysxCpuSystem()])
            self.model = load_so101(self.kinematics, urdf, visuals=False)
            self.tip = next(link for link in self.model.links if link.name == "gripper_frame_link")
        self.lower = low[:5].astype(float)
        self.upper = high[:5].astype(float)

    def _tip_transform(self, angles):
        if self.urdf_fk is not None:
            return self.urdf_fk.transform(angles)
        self.model.set_qpos(np.r_[angles, HOME[-1]])
        return self.tip.entity_pose.to_transformation_matrix()

    def _solve(self, position, seed, tilt_deg=-10, pinch_axis=None):
        radial = np.array([*position[:2], 0.])
        radial /= np.linalg.norm(radial)
        tilt = np.deg2rad(tilt_deg)
        down = np.sin(tilt) * radial + np.array([0., 0., -np.cos(tilt)])
        lateral = np.cross([0., 0., 1.], radial)
        if pinch_axis is not None:
            lateral = np.cross(pinch_axis, down)
            lateral /= np.linalg.norm(lateral)

        def residual(angles):
            tip = self._tip_transform(angles)
            return np.r_[
                tip[:3, 3] - position,
                0.075 * (tip[:3, 2] - down),
                0.040 * (tip[:3, 1] - lateral),
            ]

        return self._fit(residual, seed)

    def _fit(self, residual, seed, upper=None):
        # SAPIEN poses are float32, so use a finite difference larger than
        # SciPy's default step for float64 inputs.
        def jacobian(angles):
            base = residual(angles)
            return np.column_stack([
                (residual(angles + direction) - base) / 0.0002
                for direction in 0.0002 * np.eye(5)
            ])

        upper = self.upper if upper is None else upper
        result = least_squares(
            residual, np.clip(seed, self.lower, upper),
            jac=jacobian, bounds=(self.lower, upper),
            max_nfev=100, ftol=1e-6, xtol=1e-6, gtol=1e-6,
        )
        return result.x, np.linalg.norm(result.fun[:3])

    def _solve_held_position(
        self, gripper, cube, target, joint_seed, base=(0, 0, 0), preserve_rotation=False, upper=None,
    ):
        rotation = gripper[:3, :3]
        offset = rotation.T @ (cube[:3, 3] - gripper[:3, 3])
        local_up = rotation.T @ cube[:3, 2]
        local_target = np.asarray(target) - base

        def residual(angles):
            tip = self._tip_transform(angles)
            tip_rotation = tip[:3, :3]
            orientation = (
                0.075 * (tip_rotation - rotation).ravel() if preserve_rotation
                else 0.065 * (tip_rotation @ local_up - [0, 0, 1])
            )
            return np.r_[
                tip[:3, 3] + tip_rotation @ offset - local_target,
                orientation,
            ]

        return self._fit(residual, joint_seed, upper)

    def plan(self, cube_xy, *, axis=None):
        # The jaw opening is offset from the URDF's nominal gripper frame.
        xy = np.asarray(cube_xy, dtype=float)
        direction = xy / np.linalg.norm(xy) if axis is None else axis[:2]
        x, y = xy - 0.021 * direction
        tilt = -10 if axis is None else 0
        approach, approach_error = self._solve([x, y, 0.082], HOME[:5], tilt, axis)
        grasp, grasp_error = self._solve([x, y, 0.024], approach, tilt, axis)
        lift, lift_error = self._solve([x, y, 0.126], grasp, tilt, axis)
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


class ScriptedLift(ArmPlanner):
    def __init__(self, env):
        super().__init__(env.urdf, env.action_space.low, env.action_space.high)
