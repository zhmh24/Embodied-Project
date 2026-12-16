"""Sequential, simulator-privileged Sort controller."""

import numpy as np

from track1.arm_spec import CUBE_HALF, HOME, SORT_TARGETS
from track1.scripted_lift import ScriptedLift, Waypoint


class ScriptedSort(ScriptedLift):
    def __init__(self, env):
        super().__init__(env)
        self.grippers = {
            side: next(link for link in robot.links if link.entity.name == f"{side}_gripper_frame_link")
            for side, robot in env.robots.items()
        }
        self.action_slices = {side: slice(i * 6, (i + 1) * 6) for i, side in enumerate(env.robots)}

    def _move(self, waypoint, side, env):
        action = env.home_action.copy()
        action[self.action_slices[side]] = waypoint.target
        return Waypoint(f"{side}_{waypoint.phase}", action, waypoint.steps)

    def _place(self, env, color, side, center, z, *, preserve_rotation=False):
        cube, _ = env.cubes[color]
        return self._solve_held_position(
            self.grippers[side].entity_pose.to_transformation_matrix(),
            cube.pose.to_transformation_matrix(),
            [*center, z],
            env.robots[side].get_qpos()[:5],
            env.arm_origins[side],
            preserve_rotation=preserve_rotation,
        )

    def _arm_phases(self, env, color, side):
        cube, _ = env.cubes[color]
        origin = env.arm_origins[side][:2]
        pickup = plan_sort_pickup(self, cube.pose.p[:2] - origin)
        if not pickup:
            return
        yield from pickup
        if not env._diagnostics()["cubes"][color]["grasped"]:
            return
        for height in (0.040, 0.075):
            radial = cube.pose.p[:2] - origin
            lift_xy = cube.pose.p[:2] - 0.002 * radial / np.linalg.norm(radial)
            lift, error = self._place(env, color, side, lift_xy, height, preserve_rotation=True)
            if error > 0.014:
                return
            yield Waypoint("lift", np.r_[lift, 0.0], 29)
            if not env._diagnostics()["cubes"][color]["grasped"]:
                return
        center = env.region_bounds(side).mean(axis=0)
        carry, error = self._place(env, color, side, center, 0.115)
        if error > 0.025:
            return
        yield Waypoint("carry", np.r_[carry, 0.0], 75)
        if not env._diagnostics()["cubes"][color]["grasped"]:
            return
        lower, error = self._place(env, color, side, center, CUBE_HALF + 0.003)
        if error > 0.006:
            return
        yield Waypoint("lower", np.r_[lower, 0.0], 45)
        for _ in range(2):
            status = env._diagnostics()["cubes"][color]
            if not status["grasped"] or status["table_clearance_m"] <= env.config.placement_clearance_limit_m:
                break
            correction, error = self._place(env, color, side, center, CUBE_HALF + 0.003)
            if error > 0.006:
                break
            lower = correction
            yield Waypoint("lower", np.r_[lower, 0.0], 24)
        if env._diagnostics()["cubes"][color]["table_clearance_m"] > env.config.placement_clearance_limit_m:
            return
        yield Waypoint("release", np.r_[lower, 0.65], 20)
        yield Waypoint("retreat", np.r_[carry, 0.65], 45)

    def phases(self, env):
        for color in ("red", "green"):
            side = SORT_TARGETS[color]
            for waypoint in self._arm_phases(env, color, side):
                yield self._move(waypoint, side, env)
            if env._diagnostics()["cubes"][color]["grasped"]:
                # An incomplete placement must not become a release during parking.
                return
            yield self._move(Waypoint("park", HOME, 55), side, env)


def plan_sort_pickup(planner, local_xy, *, axis=None, yaw=0., height=None, tilt_deg=None):
    distance = np.linalg.norm(local_xy)
    # Grip opposite faces instead of opposing corners.
    measured = axis is not None
    if not measured:
        axis = np.zeros(3)
        major = np.argmax(np.abs(local_xy))
        axis[major] = np.sign(local_xy[major])
    if yaw:
        if measured:
            raise ValueError("Supply either axis or yaw")
        c, s = np.cos(yaw), np.sin(yaw)
        axes = np.array([[c, s], [-s, c]])
        projections = axes @ local_xy
        major = np.argmax(np.abs(projections))
        axis[:2] = np.sign(projections[major]) * axes[major]
    # A farther cube can require a more inclined wrist at pickup.
    tilt = float(np.clip(-10 + 650 * (distance - 0.305), -10, 42))
    if measured and distance <= .305:
        tilt = 0
    if distance > 0.325:
        offset = 0.028
        tilt -= 12
    else:
        offset = 0.021
    if tilt_deg is not None:
        tilt = tilt_deg
    x, y = local_xy - offset * axis[:2]
    for angle in (tilt, tilt + 14, tilt - 10):
        approach, approach_error = planner._solve([x, y, 0.081], HOME[:5], angle, axis)
        z = .026 if measured and distance <= .305 else .024
        grasp, grasp_error = planner._solve([x, y, z if height is None else height], approach, angle, axis)
        if approach_error <= 0.014 and grasp_error <= 0.009:
            return (
                Waypoint("approach", np.r_[approach, 0.60], 55),
                Waypoint("descend", np.r_[grasp, 0.60], 40),
                Waypoint("close", np.r_[grasp, 0.0], 27),
            )
    return ()
