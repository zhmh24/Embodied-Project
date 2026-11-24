"""Stack collector with simulator poses for pickup and placement feedback."""

import numpy as np

from track1.lift import CUBE_HALF
from track1.scripted_lift import ScriptedLift, Waypoint


class ScriptedStack(ScriptedLift):
    def __init__(self, env):
        super().__init__(env)
        self.gripper_frame = next(
            link for link in env.robot.links if link.name == "gripper_frame_link"
        )

    def _place_at(self, env, goal_z):
        gripper = self.gripper_frame.entity_pose.to_transformation_matrix()
        rotation, position = gripper[:3, :3], gripper[:3, 3]
        red = env.red.pose.to_transformation_matrix()
        offset = rotation.T @ (red[:3, 3] - position)
        local_up = rotation.T @ red[:3, 2]
        target = np.array([*env.green.pose.p[:2], goal_z])

        def residual(angles):
            tip = self._tip_transform(angles)
            tip_rotation = tip[:3, :3]
            return np.r_[
                tip[:3, 3] + tip_rotation @ offset - target,
                0.065 * (tip_rotation @ local_up - [0, 0, 1]),
            ]

        return self._fit(residual, env.robot.get_qpos()[:5])

    def phases(self, env):
        pickup, _ = self.plan(env.red.pose.p[:2])
        if not pickup:
            return
        yield from pickup[:-1]
        yield Waypoint("lift", pickup[-1].target, 36)
        if not env._diagnostics()["grasped"]:
            return
        carry, error = self._place_at(env, goal_z=0.115)
        if error > 0.025:
            return
        yield Waypoint("carry", np.r_[carry, 0.0], 55)
        if not env._diagnostics()["grasped"]:
            return
        lower, error = self._place_at(env, goal_z=float(env.green.pose.p[2]) + 2 * CUBE_HALF + 0.003)
        if error > 0.006:
            return
        yield Waypoint("lower", np.r_[lower, 0.0], 40)
        yield Waypoint("release", np.r_[lower, 0.65], 18)
        yield Waypoint("retreat", np.r_[carry, 0.65], 96)
