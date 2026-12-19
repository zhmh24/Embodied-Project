"""SAPIEN simulation worker. JSON lines on stdin/stdout, length-prefixed RGB.

Only 'finish' reports diagnostic truth. This module never imports a controller.
"""
import argparse
import io
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from track1.lift import LiftEnv, sapien
from track1.sort import SortEnv
from track1.stack import StackEnv


ENVS = dict(lift=LiftEnv, stack=StackEnv, sort=SortEnv)
CV = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])


def sample(seed, size, domain):
    if domain == "offset":
        params = sample(seed, size, "nominal")
        params["front_mm"][:2] = [12., -9.]
        params["front_deg"][0] = 2.
        return params
    if domain not in ("nominal", "camera", "rotated", "mixed", "stress", "nudge"):
        raise ValueError(domain)
    rng = np.random.default_rng([1729, seed])
    visual = float(domain in ("mixed", "camera", "stress"))
    physics = float(domain in ("mixed", "stress"))
    if domain == "stress":
        visual = physics = 1.65

    def draw(scale, n=None):
        return rng.uniform(-1, 1, n) * scale

    return dict(front_mm=draw(4*visual, 3), front_deg=draw(.65*visual, 3),
                focal=1+draw(.008*visual), wrist_mm=draw(.8*physics, 3),
                wrist_deg=draw(.35*physics, 3), gain=1+draw(.22*visual)+draw(.08*visual, 3),
                gamma=1+draw(.12*visual), mass=1+draw(.20*physics),
                friction=1+draw(.18*physics), torque=1+draw(.12*physics),
                bias_deg=draw(.12*physics, size), delay=int(rng.integers(0, 3)*physics),
                yaw=draw(45 if domain in ("mixed", "rotated", "stress") else 0, 2))


class Scene:
    def __init__(self, task, urdf, views):
        self.env = env = ENVS[task](urdf=urdf, render_mode="rgb_array")
        self.task = task
        self.views = views
        self.cubes = (list(env.cubes.values()) if task == "sort" else
                      [(env.cube, env.cube_body)] if task == "lift" else
                      [(env.red, env.red_body), (env.green, env.green_body)])
        self.bodies = [(float(b.mass), b.inertia.copy()) for _, b in self.cubes]

    def reset(self, seed, domain, view):
        e = self.env
        if self.task == "stack" and domain.startswith(("cam2", "cam-2", "z")):
            # Stack-only simulator probes. The policy never receives the domain.
            cam, _, height = domain.partition("z")
            pitch = float(cam[3:]) if cam else 0.
            dz = float(height or 0.)
            if pitch not in (-2., 0., 2.) or dz not in (-5., -3., 0., 3., 5.):
                raise ValueError(domain)
            self._stack_offset_probe = True
        else:
            pitch = dz = 0.
        probe = getattr(self, "_stack_offset_probe", False)
        if probe:
            robot = e.robots["right"]
            root = sapien.Pose([0., 0., dz * .001])
            robot.set_root_pose(root)
        p = self.params = sample(seed, e.home_action.size, "nominal" if pitch or dz else domain)
        if pitch:
            p["front_deg"][0] = pitch
        m = np.asarray(self.views[view])
        r = Rotation.from_rotvec(np.deg2rad(p["front_deg"])).as_matrix() @ m[:, :3]
        center = -m[:, :3].T @ m[:, 3] + p["front_mm"] * .001
        rotation = Rotation.from_matrix(r.T @ CV)
        camera = e.cameras["front"]
        camera.set_local_pose(sapien.Pose(center, rotation.as_quat(scalar_first=True)))
        f = 330 * p["focal"]
        camera.set_perspective_parameters(.01, 5., f, f, 320., 240., 0.)
        wrist = Rotation.from_rotvec(np.deg2rad(p["wrist_deg"]))
        for name, cam in e.cameras.items():
            if name.endswith("wrist"):
                cam.set_local_pose(sapien.Pose(.001*p["wrist_mm"], wrist.as_quat(scalar_first=True)))
        self.lut = np.clip(np.rint(255 * (np.arange(256)[:, None]/255)**p["gamma"]
                                   * p["gain"]), 0, 255).astype(np.uint8)
        for (_, b), (mass, inertia) in zip(self.cubes, self.bodies):
            b.mass = mass * p["mass"]
            b.inertia = inertia * p["mass"]
            mat = b.collision_shapes[0].physical_material
            mat.static_friction = 1.15*p["friction"]
            mat.dynamic_friction = p["friction"]
            assert abs(b.mass - mass*p["mass"]) < 1e-7
            assert abs(mat.dynamic_friction - p["friction"]) < 1e-5
        for robot in e.robots.values():
            force = .25 if e.dual_arm else e.config.gripper_torque_limit_nm
            k, d = (4., .2) if e.dual_arm else (2., .12)
            robot.active_joints[-1].set_drive_properties(stiffness=k, damping=d, force_limit=force*p["torque"])
        self.bias = np.deg2rad(p["bias_deg"])
        self.bias[5::6] = 0
        self.pending = [e.home_action.copy() for _ in range(p["delay"])]
        e.reset(seed=seed)
        if probe:
            robot.set_root_pose(root)
            p["root_mm"] = float(robot.pose.p[2]*1000)
        # Keep the footprint inside the task region and preserve inter-cube separation.
        lo, hi = (e.region_bounds("middle") if e.dual_arm else
                  np.asarray([e.config.region_x, e.config.region_y]).T)
        for i, (cube, body) in enumerate(self.cubes):
            pose = cube.pose
            angle = p["yaw"][i]
            while abs(angle) > 1e-5:
                rot = Rotation.from_euler("z", angle, degrees=True)
                radius = .015*np.abs(rot.as_matrix()[0]).sum()
                if np.all(pose.p[:2]-lo >= radius) and np.all(hi-pose.p[:2] >= radius):
                    cube.set_pose(sapien.Pose([*pose.p[:2], .0151], rot.as_quat(scalar_first=True)))
                    body.set_linear_velocity([0., 0., 0.])
                    body.set_angular_velocity([0., 0., 0.])
                    break
                angle *= .5
            p["yaw"][i] = angle
        for _ in range(e.config.substeps*4):
            e.scene.step()
        if domain == "nudge":
            # An exogenous 5 mm change after the first reading, before descent.
            y = self.cubes[0][0].pose.p[1]
            p["slide"] = .005 if y < (lo[1]+hi[1])/2 else -.005
        self.start = [c.pose.p.copy() for c, _ in self.cubes]
        self.first = None
        self.lost = self.contact = False
        self.peak = 0.
        self.centers = []
        self.finish_positions = None
        self.drift_mm = 0.
        self.interruptions = []
        return dict(q=self.q(), cap=e.config.max_steps)

    def q(self):
        return self.env._observation()["state"][self.env.state_key] - self.bias

    def advance(self, actions):
        e = self.env
        measured = []
        for target in actions:
            if e.steps >= e.config.max_steps:
                raise ValueError("Episode cap")
            if e.steps == 25 and "slide" in self.params:
                red = self.cubes[0][0]
                pose = red.pose
                red.set_pose(sapien.Pose(pose.p + [0, self.params["slide"], 0], pose.q))
            self.pending.append(np.asarray(target) + self.bias)
            _, _, done, _, info = e.step(self.pending.pop(0))
            if done:
                if self.first is None:
                    self.first = e.steps
                # Keep scoring after the latch to check withdrawal.
                e._done = False
            elif self.first is not None:
                self.lost = True
            if self.task == "sort" and self.first is not None:
                positions = np.array([cube.pose.p for cube, _ in self.cubes])
                if self.finish_positions is None:
                    self.finish_positions = positions
                movement = 1000*np.linalg.norm(positions-self.finish_positions, axis=1)
                self.drift_mm = max(self.drift_mm, float(max(movement)))
                if not done and not e._held_steps and len(self.interruptions) < 10:
                    pairs = list(e._active_contacts())
                    self.interruptions.append(dict(step=e.steps, cubes=[
                        dict(name=cube.name, speed=np.linalg.norm(b.linear_velocity),
                             spin=np.linalg.norm(b.angular_velocity),
                             touching=sorted(n for pair in pairs if cube.name in pair
                                             for n in pair if n != cube.name))
                        for cube, b in self.cubes]))
            self.contact |= bool(info.get("arm_contact", False))
            self.peak = max(self.peak, float(self.cubes[0][0].pose.p[2]))
            measured.append(self.q())
        self.centers.append([e.steps, *[c.pose.p.copy() for c, _ in self.cubes]])
        return dict(q=measured)

    def finish(self):
        return dict(first=self.first, lost=self.lost, contact=self.contact, peak=self.peak,
                    start=self.start, centers=self.centers, final=self.env._diagnostics(),
                    drift_mm=self.drift_mm, interruptions=self.interruptions,
                    params=self.params)

    def frames(self, names):
        parts = []
        for frame in self.env.render_cameras(*names).values():
            out = io.BytesIO()
            Image.fromarray(self.lut[frame, np.arange(3)]).save(out, format="PNG", compress_level=2)
            parts.append(out.getvalue())
        return parts


def serve(args, stream):
    if args.views:
        views = json.loads(args.views.read_text())
    else:
        from track1.real_front import profile
        views = {k: profile(k)["front_from_base"] for k in [*ENVS, "sort_late"]}
    sim = Scene(args.task, args.urdf, views)
    for line in sys.stdin:
        request = json.loads(line)
        op = request.pop("op")
        parts = []
        if op == "images":
            parts = sim.frames(**request)
            result = dict(lengths=list(map(len, parts)))
        elif op in ("advance", "reset", "finish"):
            result = getattr(sim, op)(**request)
        else:
            raise ValueError(op)
        stream.write((json.dumps(result, default=lambda x: np.asarray(x).tolist(),
                                 allow_nan=False)+"\n").encode())
        for part in parts:
            stream.write(part)
        stream.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=ENVS)
    parser.add_argument("urdf", type=Path)
    parser.add_argument("--views", type=Path)
    stream = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    serve(parser.parse_args(), stream)
