"""Exercise RGB Stack on rotated cubes and a second synthetic wrist view.

All perturbations are in the evaluator. The controller sees only the two
images and encoder readings. This file does not supply a robot calibration.
"""
import io
import os

import numpy as np
from PIL import Image
import sapien
from scipy.spatial.transform import Rotation

from track1 import evaluate_stack as evaluator
from track1.front_policy import CameraStack
from track1.lift import TabletopEnv
from track1.stack import StackEnv


def rotated_reset(self, options):
    if options:
        raise ValueError("The rotation suite uses seeded resets without fixed coordinates")
    # A 30 mm square contains a 21.22 mm half-diagonal. Keep every
    # orientation inside the original spawn rectangle with a 22 mm margin.
    for _ in range(200):
        red, green = self.np_random.uniform([.172, -.061], [.292, .061], size=(2, 2))
        if np.linalg.norm(red - green) >= self.config.min_spawn_separation_m:
            break
    else:
        raise ValueError("No valid rotated start")
    for cube, body, xy in ((self.red, self.red_body, red), (self.green, self.green_body, green)):
        self._reset_cube(cube, body, xy)
        half = np.deg2rad(self.np_random.uniform(-45., 45.)) / 2
        cube.set_pose(sapien.Pose(cube.pose.p, [np.cos(half), 0, 0, np.sin(half)]))


def install(condition, bias, mount):
    if condition not in ("rotated", "wristview", "degraded"):
        raise ValueError(condition)
    StackEnv._reset_cubes = rotated_reset
    front = evaluator.front_calibration

    def shifted(env):
        k, t = front(env)
        t = t.copy()
        t[:, 3] -= t[:, :2] @ (np.array([bias, -bias]) / 1000)
        return k, t

    evaluator.front_calibration = shifted
    if condition == "rotated":
        return

    rotation = Rotation.from_euler("yx", [12.6, -5.2], degrees=True).as_matrix()
    cv = np.array([[0., -1, 0], [0, 0, -1], [1, 0, 0]])
    build_cameras = TabletopEnv._build_cameras
    initialize = CameraStack.__init__

    def build(env):
        build_cameras(env)
        sensor = env.cameras["wrist"]
        orientation = Rotation.from_matrix(cv.T @ rotation.T @ cv)
        sensor.set_local_pose(sapien.Pose([0, 0, 0], orientation.as_quat(scalar_first=True)))
        sensor.set_perspective_parameters(.01, 5, 612, 612, 320, 240, 0)

    def configure(policy, *args, **kwargs):
        initialize(policy, *args, **kwargs)
        policy.wrist_from_tip = rotation @ policy.wrist_from_tip
        if condition == "degraded":
            ex = policy.wrist_from_tip
            ex[:, 3] -= ex[:, :3] @ (np.array([mount, -mount, 0]) / 1000)

    TabletopEnv._build_cameras = build
    CameraStack.__init__ = configure
    if condition == "degraded":
        read = evaluator.read_cameras

        def compressed(*args, **kwargs):
            obs = read(*args, **kwargs)
            for name, rgb in obs["image"].items():
                payload = io.BytesIO()
                Image.fromarray(rgb).save(payload, format="JPEG", quality=70)
                payload.seek(0)
                with Image.open(payload) as decoded:
                    obs["image"][name] = np.array(decoded)
            return obs

        evaluator.read_cameras = compressed


def install_arm():
    """Quantize the first five joints only, leaving jaw and scoring in SAPIEN."""
    from track1 import lift
    from track1.stack_v2 import ConsoleStack

    previous = CameraStack.__init__
    read = evaluator.read_cameras
    send = lift.TabletopEnv.step
    tick = 2 * np.pi / 4095
    # Synthetic encoder phases, including a half-step origin on wrist roll.
    phase = np.array([0., 0., 0., 0., .5])

    def configure(policy, urdf, low, high, k, t, wrist):
        previous(policy, urdf, low, high, k, t, wrist)
        camera = dict(front_K=k, front_from_base=t, wrist_K=wrist, wrist_from_tip=policy.wrist_from_tip)
        limits = np.rad2deg(np.column_stack([low, high]))
        geometry = ConsoleStack(urdf, camera, np.full(6, 2.), limits)
        policy._tip_transform = geometry._tip_transform

    def measured(*args, **kwargs):
        observation = read(*args, **kwargs)
        joints = observation["state"]["right_arm"].astype(float)
        joints[:5] = (np.rint(joints[:5] / tick + phase) - phase) * tick
        observation["state"]["right_arm"] = joints
        return observation

    def command(env, action):
        target = np.array(action, dtype=float)
        target[:5] = (np.floor(target[:5] / tick + phase) - phase) * tick
        return send(env, target)

    CameraStack.__init__ = configure
    evaluator.read_cameras = measured
    lift.TabletopEnv.step = command


if __name__ == "__main__":
    install(os.environ["STACK_CONDITION"], float(os.environ["STACK_BIAS_MM"]),
            float(os.getenv("STACK_MOUNT_MM", "0")))
    if os.getenv("STACK_ENCODER") == "1":
        install_arm()
    evaluator.main()
