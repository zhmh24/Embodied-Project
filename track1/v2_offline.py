"""Offline-only Console V2 trials. No physical cameras, serial or motor I/O."""
from pathlib import Path
from time import perf_counter
import hashlib
import json
import os
import sys
import subprocess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT/"policy_v2.py"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    def convert(obj):
        return obj.tolist()
    path.write_text(json.dumps(data, indent=2, allow_nan=False, default=convert), encoding="utf-8")


def official(root):
    scripts = (root/"scripts").resolve(strict=True)
    sys.path.insert(0, str(scripts))
    import robot_console as console
    for name in ("robot_console", "policy_adapter", "joint_units"):
        if Path(sys.modules[name].__file__).resolve().parent != scripts:
            raise RuntimeError(f"Unexpected {name} import. Use a fresh process with the correct V2 directory")
    if not hasattr(console.PolicyFileAdapter, "set_normalized_scales"):
        raise ValueError("Need course console V2")
    return console


def reset_adapter(console, task, profile, path):
    from console_simulation import SIMULATED_SPANS
    save(path, profile)
    os.environ.update(TRACK1_V2_PROFILE=str(path.resolve()), TRACK1_V2_OFFLINE="1")
    controller = console.Controller({}, {}, submission=ENTRY, normalized=True)
    os.environ["TRACK1_V2_SWAP"] = "1" if task=="swap" else "0"
    task = "sort" if task=="swap" else task
    controller.policy.reset(task, normalized=True)
    controller.scales = {k:console.normalized_scale(SIMULATED_SPANS[k]) for k in console.TASKS[task].homes}
    if task != "lift":
        controller.policy.set_normalized_scales(controller.scales)
    return controller


def base_profile(urdf, task, profile):
    from console_simulation import SIMULATED_SPANS
    front = profile["front"]
    cfg = dict(domain="offline", tasks=[task], urdf=str(urdf.resolve()),
               front_K=front["intrinsics"], front_dist=front["distortion"],
               front_from_base=front["world_to_camera"], arms=profile["arms"],
               encoder_spans={k.removesuffix("_arm"):v for k,v in SIMULATED_SPANS.items()})
    if "rectified_intrinsics" in front:
        cfg["rectified_intrinsics"] = front["rectified_intrinsics"]
    if task == "sort":
        cfg["sort"] = profile["sort"]
    if task == "stack":
        wrist = profile["wrist"]
        # Virtual jaw maps the URDF aperture to 0..100%, unlike physical encoders.
        scale = 100/profile["arms"]["right"]["gripper_rad"][1]
        cfg.update(wrist_K=wrist["intrinsics"], wrist_from_tip=wrist["wrist_from_tip"],
                   jaw_profile=dict(close=0., width=.27*scale, band=[.10*scale, .49*scale],
                                    approach=.60*scale, release=.65*scale, settle_steps=9))
    return cfg


def predict(controller, task, images, state):
    task = "sort" if task=="swap" else task
    obs = dict(images=images, state=state, task=dict(name=task, prompt=__import__("robot_console").TASKS[task].prompt))
    start = perf_counter()
    target = controller.action(obs, len(state))
    latency = perf_counter()-start
    clipped = any(not np.allclose(v.raw,v.limited,atol=1e-5,rtol=0) for v in controller.action_values.values())
    return target, latency, clipped


def _needs_next_frame(policy):
    """Synchronous benchmark only. Interior slew ticks cannot advance a visual plan."""
    p = policy.backend
    if policy.task == "lift":
        return False  # Lift localizes only at startup.
    if policy.task == "sort":
        # _arrived cannot advance while the previous command is still moving.
        return policy.finished or np.max(abs(p.last[p.active]-p.goal[p.active])) <= 1e-5
    return p.remaining == 0


def rollout(env, console, task, seed, path, video, offset_mm, cross_view=False, feedback=None,
            *, front_estimate=None, auto_table=False, sparse_rgb=False):
    from track1.evaluate_console_sim import sim_profile
    from joint_units import normalized_to_degrees
    jaw_scale = np.array([180/np.pi]*5+[100/env.action_space.high[5]])
    home = console.TASKS["sort" if task=="swap" else task].homes
    # Benchmark the policy from the standard simulator reset. Console homes
    # depend on the physical joint zero offsets and are checked separately.
    obs, initial = env.reset(seed=seed)
    cfg = base_profile(env.urdf, task, sim_profile(env, task))
    cfg["auto_table"] = auto_table
    if task=="stack":
        cfg.update(cross_view=cross_view, **(feedback or {}))
    if task=="swap":
        # Simulator-only jaw positions. The hardware setup requires separate measurements.
        sides = ("left","right")
        cfg["swap"] = dict(
            reset_deg_pct=(env.home_action.reshape(2,6)*np.r_[jaw_scale[:5],100.]).tolist(),
            origins_m={s:env.arm_origins[s].tolist() for s in sides},
            heading_rad=[0.,0.],buffer_xy_m=[.22,.303],
            wrists={s:dict(wrist_K=env.cameras[s+"_wrist"].get_intrinsic_matrix().tolist()) for s in sides},
            jaws={s:dict(close=0.,width=27.,band=[10.,49.],approach=60.,release=65.,park=100.) for s in sides})
    ext = np.array(cfg["front_from_base"] if front_estimate is None else front_estimate)
    ext[:,3] += ext[:,0]*(offset_mm/1000)
    cfg["front_from_base"] = ext.tolist()
    controller = reset_adapter(console, task, cfg, path/"offline-only.json")
    policy = controller.policy.policy
    stages, trace = [], []
    first, arm_contact, clipped = None, False, 0
    elapsed = 0.
    # Video uses sensor images captured BEFORE each command.
    movie = None
    if video:
        from track1.v2_video import Movie
        movie = Movie(path/"demo.mp4", task, f"SAPIEN   /   SEED {seed}")
    success = False
    try:
        for tick in range(1, env.config.max_steps+1):
            native = obs["state"][env.state_key].reshape(-1,6)*jaw_scale
            native[:,5] = np.clip(native[:,5], 0.,100.)
            if task=="swap":
                native[:,5] = np.clip(obs["state"][env.state_key].reshape(2,6)[:,5]*100,0.,100.)
            state = {s:(q/controller.scales[s]).astype(np.float32) for s,q in zip(home,native,strict=True)}
            try:
                action, latency, changed = predict(controller, task, obs["image"], state)
            except (RuntimeError, ValueError) as exc:
                from PIL import Image
                Image.fromarray(obs["image"]["front"]).save(path/"rejected.png")
                if movie:
                    movie.add(obs["image"],tick,"rejected",np.stack(list(state.values())),final=False)
                return dict(seed=seed,task=task,domain="simulation",front_offset_mm=offset_mm,
                            success=False, reason=str(exc), table_fit=policy.table_fit, phases=stages+[[tick,"rejected"]],
                            initial=initial, final=env._diagnostics(), limited_steps=clipped,
                            arm_contact_sampled=arm_contact, policy_steps=len(trace),steps=tick-1)
            clipped += int(changed)
            elapsed += (1/30+latency if task=="lift" else max(1/30,latency if tick>1 else 0.))
            phase = policy.phase
            if not stages or stages[-1][1]!=phase:
                stages.append([tick,phase])
            if movie and tick%2:
                movie.add(obs["image"],tick,phase,action)
            trace.append(dict(step=tick, phase=phase, state=state, target=action,
                              inference_ms=latency*1000, limited=changed))
            model = np.concatenate([normalized_to_degrees(a,controller.scales[s])/jaw_scale
                                    for s,a in zip(home,action,strict=True)])
            if task=="swap":
                model[5::6] = action[:,5]/100.
            if sparse_rgb and not video and not policy.finished and not _needs_next_frame(policy):
                images = obs["image"]
                env.rgb_observations = False
                try:
                    obs,_,success,truncated,info = env.step(model)
                finally:
                    env.rgb_observations = True
                obs["image"] = images
            else:
                obs,_,success,truncated,info = env.step(model)
            arm_contact |= bool(info.get("arm_contact"))
            if success and first is None:
                first = tick
            if truncated or tick == env.config.max_steps:
                break
            if success:
                env._done = False
            if policy.finished:
                # The completed policy emits a constant hold. Keep simulating contacts
                # and possible slips without spending the remaining 45 s rendering it.
                env.rgb_observations = False
                try:
                    while tick < env.config.max_steps:
                        env._done = False
                        _,_,success,_,info = env.step(model)
                        tick += 1
                        if success and first is None:
                            first = tick
                        arm_contact |= bool(info.get("arm_contact"))
                finally:
                    env.rgb_observations = True
                break
        if movie:
            movie.add(env.render_cameras(),tick,phase,action,final=bool(success))
    finally:
        if movie:
            movie.close()
        save(path/"trajectory.json",trace)
    if task=="swap":
        save(path/"transfers.json",policy.controller.events)
    if task=="stack":
        save(path/"feedback.json",dict(pickup=getattr(policy.controller,"feedback_log",[]),
                                      placement=getattr(policy.controller,"placement_log",[])))
    return dict(seed=seed,task=task,domain="simulation",front_offset_mm=offset_mm,
                steps=tick,policy_steps=len(trace),hold_steps=tick-len(trace),first_success_step=first,
                success=bool(success),arm_contact_sampled=arm_contact,limited_steps=clipped,
                phases=stages,reason=policy.reason,initial=initial,final=info,table_fit=policy.table_fit,
                active_time_s_excluding_io=elapsed,
                inference_p95_ms=float(np.percentile([r["inference_ms"] for r in trace],95)))


def evaluate(args):
    from track1.lift import LiftEnv,LiftConfig
    from track1.stack import StackEnv,StackConfig
    from track1.sort import SortEnv,SortConfig
    from track1.swap import SwapEnv,SwapConfig
    console = official(args.console)
    rows = []
    args.out.mkdir(parents=True)
    for task in args.tasks:
        cls, config = {"lift":(LiftEnv,LiftConfig), "stack":(StackEnv,StackConfig),
                       "sort":(SortEnv,SortConfig), "swap":(SwapEnv,SwapConfig)}[task]
        view = ("sort" if task=="swap" else task) if getattr(args,"course_view",False) else None
        env = cls(config(max_steps=int(console.TASK_RUN_SECONDS*30)),urdf=args.urdf,rgb_observations=True,
                  front_profile=view)
        try:
            for seed in args.seeds:
                path = args.out/task/str(seed)
                path.mkdir(parents=True)
                row = rollout(env, console, task, seed, path, args.video and seed==args.seeds[0],
                              args.offset_mm, args.cross_view, args.feedback, auto_table=bool(args.auto_table))
                rows.append(row)
                save(path/"result.json",row)
                print(task,seed,row["success"],row["phases"][-1],row["reason"],flush=True)
                save(args.out/"metrics.json", dict(
                    domain="simulation",start="simulator HOME",normalized=True,seconds=console.TASK_RUN_SECONDS,
                    adapter_sha256=sha(args.console/"scripts/policy_adapter.py"),urdf_sha256=sha(args.urdf),
                    front_offset_mm=args.offset_mm,cross_view=args.cross_view,feedback=args.feedback,attempts=rows,
                    auto_table=bool(args.auto_table),course_view=args.course_view,
                    summary={t:dict(success=sum(r["success"] for r in rows if r["task"]==t),
                                    total=sum(r["task"]==t for r in rows)) for t in args.tasks}))
        finally:
            env.close()



def replay(args):
    """Fixed real video, virtual encoders. No contact or task score."""
    from contextlib import ExitStack
    import av
    from track1.calibrate_front import calibrate
    from track1.check_console import RECORDING_POINTS, fixture
    from track1.v2_video import Movie
    console = official(args.console)
    files = {v:args.console/f"data/eai/lift/videos/observation.images.{v}/chunk-000/file-000.mp4"
             for v in ("front","wrist")}
    points = json.loads(RECORDING_POINTS.read_text(encoding="utf8"))
    if sha(files["front"]) != points["front_video_sha256"]:
        raise ValueError("The annotated front landmarks do not match this recording")
    if getattr(args,"course_view",False):
        from track1.real_front import profile as camera_profile
        cfg = camera_profile("lift")
        front = dict(intrinsics=cfg["front_K"], world_to_camera=cfg["front_from_base"],
                     distortion=cfg["front_dist"], rectified_intrinsics=cfg["rectified_K"])
        check = np.asarray(points["check"])
        from track1.front_checks import rectify_clicks
        from track1.front_cube import FrontCubeLocator
        k = np.asarray(front["intrinsics"])
        uv = rectify_clicks(check[:,3:],k,front["distortion"])
        projected = FrontCubeLocator._project(check[:,:3],k,np.array(front["world_to_camera"]))
        errors = {"check":np.linalg.norm(uv-projected,axis=1)}
    else:
        front, errors = calibrate(points,4.)
        k = np.asarray(front["intrinsics"])
        k[[0,1],[0,1]] *= .68
        front["rectified_intrinsics"] = k.tolist()
    source = fixture(args.urdf)
    source["front"] = front
    profile = base_profile(args.urdf,"lift",source)
    profile["auto_table"] = bool(getattr(args,"auto_table",False))
    args.out.mkdir(parents=True)
    controller = reset_adapter(console,"lift",profile,args.out/"recording-only.json")
    from joint_units import degrees_to_normalized
    q = degrees_to_normalized(console.TASKS["lift"].homes["right_arm"],controller.scales["right_arm"])
    rows = []
    with ExitStack() as opened:
        feeds = [opened.enter_context(av.open(str(files[v]))).decode(video=0) for v in files]
        if args.video:
            movie = Movie(args.out/"replay.mp4","lift","RECORDED RGB   /   VIRTUAL ARM")
            opened.callback(movie.close)
        for i,pair in enumerate(zip(*feeds,strict=True)):
            images = {v:f.to_ndarray(format="rgb24") for v,f in zip(files,pair)}
            target,latency,clipped = predict(controller,"lift",images,{"right_arm":q})
            policy = controller.policy.policy
            if args.video and i%2==0:
                movie.add(images,i+1,policy.phase,target)
            rows.append(dict(step=i+1,phase=policy.phase,measured_virtual=q,
                             target=target[0],limited=clipped,latency_ms=latency*1000))
            q = target[0].copy()
    if not rows or not any(row["phase"]=="close" for row in rows):
        raise RuntimeError("Replay did not reach closure")
    result = dict(domain="video replay, virtual arm",frames=len(rows),reason=policy.reason,
                  table_fit=policy.table_fit,course_view=bool(getattr(args,"course_view",False)),
                  held_out_rms_px=float(np.sqrt(np.mean(np.square(errors["check"])))),
                  limited=sum(r["limited"] for r in rows),trajectory=rows)
    save(args.out/"metrics.json",result)
    print("Lift playback",len(rows),"frames",policy.reason)
    # Same loader exercised through the official headless program; --simulate is mandatory here.
    subprocess.run([sys.executable,str(args.console/"scripts/robot_console.py"),str(ENTRY),
                    "--headless","--normalized","--simulate","--task","lift","--operation","check",
                    "--log-dir",str(args.out/"official")],check=True,timeout=60)
