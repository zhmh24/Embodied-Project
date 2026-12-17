"""Paired camera experiments in SAPIEN with the offline normalized V2 runner."""
import argparse
from pathlib import Path

import numpy as np
import sapien
from scipy.spatial.transform import Rotation

from fit_camera import estimate
from track1.lift import LiftEnv, LiftConfig
from track1.stack import StackEnv, StackConfig
from track1.sort import SortEnv, SortConfig
from track1.v2_offline import official, rollout, save, sha


def move_camera(cam, old, seed):
    rng = np.random.default_rng([1712, seed])
    delta = rng.uniform([-20, -20, 25], [20, 20, 60]) / 1000
    rot = Rotation.from_rotvec(np.deg2rad(rng.uniform(-4, 4, 3))).as_matrix()
    r = rot @ old[:, :3]
    center = -old[:, :3].T @ old[:, 3] + delta
    axes = r.T @ np.array([[0,-1,0],[0,0,-1],[1,0,0]])
    cam.set_local_pose(sapien.Pose(center, Rotation.from_matrix(axes).as_quat(scalar_first=True)))
    k = cam.get_intrinsic_matrix()
    pose = cam.get_extrinsic_matrix()[:3]
    # Simulated surveyed marks, projected before the arm enters the scene.
    # Only in-frame marks are available. No object positions are read.
    xy = np.array([[x, y] for x in (.141,.232,.323) for y in (-.08,.006,.092,.179,.266,.352,.438)])
    uvw = np.c_[xy,np.ones(len(xy))] @ pose[:,[0,1,3]].T @ k.T
    uv = uvw[:,:2] / uvw[:,2:]
    valid = np.all((uv > 3) & (uv < [637,477]), axis=1)
    marks = np.c_[xy[valid], uv[valid]+rng.normal(0,.45,uv[valid].shape)]
    return pose, marks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--console", type=Path, default=Path("runs/course-v2/robot_console"))
    parser.add_argument("--urdf", type=Path, default=Path("runs/ta-v2/so101.urdf"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[181100,181101,181102])
    args = parser.parse_args()
    console = official(args.console)
    args.out.mkdir(parents=True)
    rows = []
    for task, cls, config in (("lift", LiftEnv, LiftConfig), ("stack", StackEnv, StackConfig),
                             ("sort", SortEnv, SortConfig)):
        env = cls(config(max_steps=int(console.TASK_RUN_SECONDS*30)), urdf=args.urdf, rgb_observations=True)
        try:
            cam = env.cameras["front"]
            old = cam.get_extrinsic_matrix()[:3].copy()
            for seed in args.seeds:
                pose, points = move_camera(cam, old, seed)
                for mode in ("old", "refit"):
                    path = args.out/task/str(seed)/mode
                    path.mkdir(parents=True)
                    save(path/"camera.json", dict(actual=pose, original=old, points=points))
                    try:
                        ex = old if mode == "old" else estimate(cam.get_intrinsic_matrix(),points)[0]
                    except ValueError as exc:
                        row = dict(success=False, reason=str(exc), task=task, seed=seed)
                    else:
                        row = rollout(env, console, task, seed, path, False, 0,
                                      feedback=dict(visual_feedback=True, placement_feedback=True),
                                      front_estimate=ex)
                    row.update(mode=mode, marks=len(points))
                    save(path/"result.json", row)
                    rows.append(row)
                    save(args.out/"metrics.json", dict(urdf=sha(args.urdf), attempts=rows))
                    print(task, seed, mode, len(points), row["success"], row["reason"], flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
