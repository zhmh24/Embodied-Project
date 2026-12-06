"""Gymnasium environment for the right-arm SO-101 Lift benchmark."""

from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import sapien
from scipy.spatial.transform import Rotation


COURSE_URDF = (
    Path(__file__).resolve().parents[1]
    / "track1_details/track1_reference_scripts/assets/SO101/so101.urdf"
)
JOINT_NAMES = (
    "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper",
)
GRIPPER_LINKS = {"gripper_link", "moving_jaw_so101_v1_link"}
CUBE_HALF = 0.015
LIFT_CLEARANCE = 0.05
HOME = np.array([0., -0.45, 0.55, 0.55, 0., 1.0], dtype=np.float32)
TARGET_DELTA_LIMIT = np.array([0.05] * 5 + [0.035], dtype=np.float32)
REGION_BAND_M = 0.018
MIDDLE_REGION_WIDTH_M = 0.156


@dataclass(frozen=True)
class LiftConfig:
    # The right arm's base is the origin, +x points into the table, +y points left.
    # Region interior from the measured tabletop diagram, with the base origin
    # aligned approximately to the marked footprint.
    region_x: tuple[float, float] = (0.150, 0.314)
    region_y: tuple[float, float] = (-0.083, 0.083)
    physics_hz: int = 240
    substeps: int = 8
    max_steps: int = 200
    success_hold_steps: int = 3
    gripper_torque_limit_nm: float = 0.16


def load_so101(scene, urdf, *, visuals):
    loader = scene.create_urdf_loader()
    loader.fix_root_link = True
    loader.set_material(1.15, 1.0, 0.0)
    builder = loader.load_file_as_articulation_builder(str(urdf))
    if not visuals:
        for link in builder.link_builders:
            link.visual_records.clear()
    return builder.build()


class TabletopEnv(gym.Env):
    """Shared SO-101 scene, joint controls, and episode handling."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        config: LiftConfig = LiftConfig(),
        *,
        urdf: Path = COURSE_URDF,
        render_mode: str | None = None,
        rgb_observations: bool = False,
    ):
        if render_mode not in (None, "rgb_array"):
            raise ValueError(f"Unsupported render mode {render_mode!r}")
        if not urdf.is_file():
            raise FileNotFoundError(
                f"SO-101 URDF missing: {urdf}. Extract the Track 1 course reference "
                "bundle under track1_details/ or pass --urdf with the model path."
            )
        self.config = config
        self.urdf = urdf.resolve()
        self.render_mode = render_mode
        self.rgb_observations = rgb_observations
        self._has_visuals = render_mode is not None or rgb_observations
        self.scene = (
            sapien.Scene() if self._has_visuals
            else sapien.Scene([sapien.physx.PhysxCpuSystem()])
        )
        self.scene.set_timestep(1 / config.physics_hz)
        self._build_table()
        self.arm_origins = self._arm_origins()
        self.robots = {}
        self.joints = []
        self.wrist_links = {}
        limits = []
        for side, origin in self.arm_origins.items():
            robot = load_so101(self.scene, self.urdf, visuals=self._has_visuals)
            robot.set_root_pose(sapien.Pose(origin))
            joints = robot.active_joints
            if tuple(joint.name for joint in joints) != JOINT_NAMES:
                raise ValueError("Unexpected SO-101 articulation joint order")
            for joint in joints[:-1]:
                joint.set_drive_properties(stiffness=350, damping=20, force_limit=10)
            joints[-1].set_drive_properties(stiffness=2, damping=0.12, force_limit=config.gripper_torque_limit_nm)
            self.robots[side] = robot
            self.joints.extend(joints)
            self.wrist_links[side] = next(link for link in robot.links if link.name == "camera_link")
            limits.append(robot.get_qlimits())
        self.robot = self.robots["right"]
        self.dual_arm = len(self.robots) == 2
        if self.dual_arm:
            for side, robot in self.robots.items():
                for link in robot.links:
                    link.entity.name = f"{side}_{link.name}"
        low, high = np.concatenate(limits).astype(np.float32).T
        self.action_space = spaces.Box(low, high, dtype=np.float32)
        self.home_action = np.tile(HOME, len(self.robots))
        self._target_delta = np.tile(TARGET_DELTA_LIMIT, len(self.robots))
        self.state_key = "arm" if self.dual_arm else "right_arm"

        self._build_cubes()
        self.steps = 0
        self._held_steps = 0
        self._done = True
        self.cameras = {}
        observation_spaces = {
            "state": spaces.Dict({self.state_key: spaces.Box(low, high, dtype=np.float32)})
        }
        if self._has_visuals:
            self._build_cameras()
        if rgb_observations:
            observation_spaces["image"] = spaces.Dict({
                key: spaces.Box(0, 255, shape=(480, 640, 3), dtype=np.uint8)
                for key in self.cameras
            })
        self.observation_space = spaces.Dict(observation_spaces)

    def _arm_origins(self):
        return {"right": np.zeros(3)}

    def _make_cube(self, name, color):
        builder = self.scene.create_actor_builder()
        builder.add_box_collision(
            half_size=[CUBE_HALF] * 3, density=500,
            material=sapien.physx.PhysxMaterial(1.15, 1.0, 0.0),
        )
        if self._has_visuals:
            builder.add_box_visual(half_size=[CUBE_HALF] * 3, material=color)
        cube = builder.build(name=name)
        body = cube.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        return cube, body

    def _build_table(self):
        # Nominal 60 cm depth and 118.2 cm total width.
        builder = self.scene.create_actor_builder()
        builder.add_box_collision(half_size=[0.300, 0.591, 0.020])
        if self._has_visuals:
            builder.add_box_visual(half_size=[0.300, 0.591, 0.020], material=[0.76, 0.77, 0.74])
        builder.set_initial_pose(sapien.Pose([0.27, 0.478, -0.020]))
        builder.build_static(name="table")
        if not self._has_visuals:
            return
        x0, x1 = self.config.region_x
        y0, y1 = self.config.region_y
        band = REGION_BAND_M
        outer_left = y1 + MIDDLE_REGION_WIDTH_M + 0.166 + 2 * band
        marking = self.scene.create_actor_builder()
        for x in (x0 - band / 2, x1 + band / 2):
            marking.add_box_visual(
                pose=sapien.Pose([x, (y0 + outer_left) / 2, 0.0001]),
                half_size=[band / 2, (outer_left - y0) / 2 + band, 0.0001],
                material=[0.04, 0.05, 0.05],
            )
        for y in (
            y0 - band / 2, y1 + band / 2, y1 + 1.5 * band + MIDDLE_REGION_WIDTH_M,
            outer_left + band / 2,
        ):
            marking.add_box_visual(
                pose=sapien.Pose([(x0 + x1) / 2, y, 0.0001]),
                half_size=[(x1 - x0) / 2, band / 2, 0.0001],
                material=[0.04, 0.05, 0.05],
            )
        marking.build_static(name="region_markings")

    def _build_cameras(self):
        self.scene.set_ambient_light([0.55] * 3)
        self.scene.add_directional_light([0.5, -0.5, -1], [1.1] * 3)
        position, look_at, fovy = self._front_view()
        front = self.scene.add_camera("front", 640, 480, np.deg2rad(fovy), 0.01, 5)
        forward = look_at - position
        forward /= np.linalg.norm(forward)
        left = np.cross([0, 0, 1], forward)
        left /= np.linalg.norm(left)
        rotation = Rotation.from_matrix(np.column_stack([forward, left, np.cross(forward, left)]))
        front.set_local_pose(sapien.Pose(position, rotation.as_quat(scalar_first=True)))
        self.cameras = {"front": front}
        for side, link in self.wrist_links.items():
            name = f"{side}_wrist" if self.dual_arm else "wrist"
            self.cameras[name] = self.scene.add_mounted_camera(
                name, link.entity, sapien.Pose(), 640, 480, np.deg2rad(50), 0.01, 5,
            )

    def _front_view(self):
        # Approximate pinhole viewpoint; the real course lens is distorted.
        return np.array([0.49, 0.24, 0.407]), np.array([0.19, 0.02, 0.045]), 46

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._reset_cubes(options or {})
        for robot in self.robots.values():
            robot.set_qpos(HOME)
            robot.set_qvel(np.zeros(len(JOINT_NAMES)))
        self._targets = self.home_action.copy()
        self._set_targets(self._targets)
        for _ in range(self.config.substeps * 4):
            self.scene.step()
        self.steps = 0
        self._held_steps = 0
        self._done = False
        return self._observation(), self._diagnostics()

    def _cube_center_bounds(self):
        low = np.array([self.config.region_x[0], self.config.region_y[0]]) + CUBE_HALF
        high = np.array([self.config.region_x[1], self.config.region_y[1]]) - CUBE_HALF
        return low, high

    def _validate_cube_xy(self, xy):
        low, high = self._cube_center_bounds()
        if xy.shape != (2,) or not np.all(np.isfinite(xy)) or np.any(xy < low) or np.any(xy > high):
            raise ValueError("Cube must start fully inside the right region")

    @staticmethod
    def _reset_cube(cube, body, xy):
        cube.set_pose(sapien.Pose([*xy, CUBE_HALF + 0.0001]))
        body.set_linear_velocity([0, 0, 0])
        body.set_angular_velocity([0, 0, 0])

    def _set_targets(self, action):
        for joint, target in zip(self.joints, action, strict=True):
            joint.set_drive_target(float(target))

    def step(self, action):
        if self._done:
            raise gym.error.ResetNeeded("Call reset() before starting another episode")
        action = np.asarray(action, dtype=np.float32)
        if action.shape != self.action_space.shape or not np.all(np.isfinite(action)):
            raise ValueError(f"Expected {len(self.joints)} finite joint targets in radians")
        action = np.clip(action, self.action_space.low, self.action_space.high)
        # Slew from the preceding command so contact deflection does not move
        # the reference the drives are trying to hold.
        self._targets += np.clip(action - self._targets, -self._target_delta, self._target_delta)
        self._set_targets(self._targets)
        for _ in range(self.config.substeps):
            self.scene.step()
        self.steps += 1
        info = self._diagnostics()
        self._held_steps = self._held_steps + 1 if self._satisfies_task(info) else 0
        terminated = self._held_steps >= self.config.success_hold_steps
        info["success"] = terminated
        truncated = self.steps >= self.config.max_steps and not terminated
        self._done = terminated or truncated
        return self._observation(), float(terminated), terminated, truncated, info

    def _active_contacts(self):
        for contact in self.scene.get_contacts():
            if any(np.linalg.norm(point.impulse) > 1e-6 for point in contact.points):
                yield frozenset(body.entity.name for body in contact.bodies)

    def _observation(self):
        qpos = np.concatenate([robot.get_qpos() for robot in self.robots.values()])
        qpos = np.clip(qpos, self.action_space.low, self.action_space.high)
        observation = {"state": {self.state_key: qpos.astype(np.float32)}}
        if self.rgb_observations:
            observation["image"] = self.render_cameras()
        return observation

    def render_cameras(self, *views):
        if not self.cameras:
            raise RuntimeError("Create the environment with rendering enabled")
        self.scene.update_render()
        images = {}
        for name in views or tuple(self.cameras):
            camera = self.cameras[name]
            camera.take_picture()
            rgb = camera.get_picture("Color")[..., :3]
            images[name] = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
        return images

    def render(self):
        if self.render_mode == "rgb_array":
            return self.render_cameras("front")["front"]


class LiftEnv(TabletopEnv):
    def _build_cubes(self):
        self.cube, self.cube_body = self._make_cube("lift_cube", [0.85, 0.03, 0.03])

    def _reset_cubes(self, options):
        xy = (
            np.asarray(options["cube_xy"], dtype=float) if "cube_xy" in options
            else self.np_random.uniform(*self._cube_center_bounds())
        )
        self._validate_cube_xy(xy)
        self._reset_cube(self.cube, self.cube_body, xy)

    def _diagnostics(self):
        pose = self.cube.pose
        rotation = pose.to_transformation_matrix()[:3, :3]
        clearance = float(pose.p[2] - CUBE_HALF * np.abs(rotation[2]).sum())
        jaw_contacts = set()
        for pair in self._active_contacts():
            if self.cube.name in pair:
                jaw_contacts.update(pair & GRIPPER_LINKS)
        return {
            "cube_position_m": pose.p.copy(),
            "clearance_m": clearance,
            "jaw_contacts": sorted(jaw_contacts),
            "grasped": jaw_contacts == GRIPPER_LINKS,
            "success": self._held_steps >= self.config.success_hold_steps,
        }

    @staticmethod
    def _satisfies_task(info):
        return info["grasped"] and info["clearance_m"] >= LIFT_CLEARANCE
