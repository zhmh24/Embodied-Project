"""Matched V2 physics trials. Same camera installation, survey, drift and reset per trio."""
import argparse
from pathlib import Path

import numpy as np
import sapien
from scipy.spatial.transform import Rotation

from recheck_sim import move_camera, estimate, LiftEnv, LiftConfig, StackEnv, StackConfig, SortEnv, SortConfig
from track1.swap import SwapEnv, SwapConfig
from track1.v2_offline import official, rollout, save, sha

TASKS = dict(lift=(LiftEnv,LiftConfig), stack=(StackEnv,StackConfig),
             sort=(SortEnv,SortConfig), swap=(SwapEnv,SwapConfig))
MODES = ("old", "refit", "auto")


def drift(cam, survey, seed):
    rng = np.random.default_rng([17123,seed])
    delta = rng.uniform(-.004,.004,3)
    angles = rng.uniform(-.55,.55,3)
    r = Rotation.from_rotvec(np.deg2rad(angles)).as_matrix() @ survey[:,:3]
    center = -survey[:,:3].T @ survey[:,3] + delta
    axes = r.T @ np.array([[0,-1,0],[0,0,-1],[1,0,0]])
    cam.set_local_pose(sapien.Pose(center, Rotation.from_matrix(axes).as_quat(scalar_first=True)))
    return dict(actual=cam.get_extrinsic_matrix()[:3], drift_m=delta, drift_deg=angles)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--console",type=Path,default=Path("runs/course-v2/robot_console"))
    cli.add_argument("--urdf",type=Path,default=Path("runs/ta-v2/so101.urdf"))
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--tasks",choices=TASKS,nargs="+",default=list(TASKS))
    cli.add_argument("--start",type=int,default=183100)
    cli.add_argument("--n",type=int,default=10)
    cli.add_argument("--full-rgb",action="store_true")
    args = cli.parse_args()
    if args.n<1 or args.start<0 or len(set(args.tasks))!=len(args.tasks):
        cli.error("Use distinct tasks, nonnegative start and positive trial count")
    console = official(args.console)
    args.out.mkdir(parents=True)
    save(args.out/"protocol.json",dict(tasks=args.tasks, modes=MODES, start=args.start, n=args.n,
         urdf=sha(args.urdf), adapter=sha(args.console/"scripts/policy_adapter.py"),
         full_rgb=args.full_rgb, steps=int(console.TASK_RUN_SECONDS*30)))
    for task in args.tasks:
        cls, config = TASKS[task]
        view = "sort" if task=="swap" else task
        env = cls(config(max_steps=int(console.TASK_RUN_SECONDS*30)),urdf=args.urdf,
                  rgb_observations=True,front_profile=view)
        try:
            cam = env.cameras["front"]
            old = cam.get_extrinsic_matrix()[:3].copy()
            for seed in range(args.start,args.start+args.n):
                root = args.out/task/str(seed)
                root.mkdir(parents=True)
                survey, points = move_camera(cam,old,seed)
                scene = drift(cam,survey,seed)
                try:
                    fit, residual = estimate(cam.get_intrinsic_matrix(),points)
                    scene.update(fit=fit,residual_px=residual)
                except ValueError as exc:
                    fit = None
                    scene["fit_error"] = str(exc)
                save(root/"camera.json",dict(scene,old=old,survey=survey,points=points))
                for mode in MODES:
                    path = root/mode
                    path.mkdir()
                    ex = old if mode=="old" else fit
                    if ex is None:
                        row = dict(seed=seed,task=task,success=False,reason=scene["fit_error"],steps=0)
                    else:
                        row = rollout(env,console,task,seed,path,False,0,
                                      feedback=dict(visual_feedback=True,placement_feedback=True),
                                      front_estimate=ex,auto_table=mode=="auto",sparse_rgb=not args.full_rgb)
                    row.update(mode=mode,passed=bool(row["success"] and not row.get("arm_contact_sampled")))
                    save(path/"result.json",row)
                    print(task,seed,mode,row["passed"],row["reason"],flush=True)
        finally:
            env.close()


if __name__=="__main__":
    main()
