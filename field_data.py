"""Track 1 data collection. practice is offline. photos reads only RGB. collect opens the TA GUI."""
import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
import json
import platform
from pathlib import Path
import shutil
import subprocess
import time
from uuid import uuid4

import av
from PIL import Image
import cv2
import numpy as np

import v2_lab
from track1 import stack_record as rec
from track1.field_dataset import audit, join_episode, load, pack, require, sha, write_rows
from track1.stack_v2 import intrinsics
from track1.front_checks import rectify_clicks

ROOT = Path(__file__).resolve().parent
SCHEMA = "so101-field-1"
KINDS = ("calibration","empty","lift","stack","sort","swap","flow")
VIEWS = ("front","left_wrist","right_wrist")
RAW = {"planner.json","events.jsonl","config.json","calibration.json","result.json",
       "states.csv","actions.csv","perception.csv","front.mp4","wrist.mp4",
       "left_wrist.mp4","right_wrist.mp4"}
REVIEW = ROOT/"track1/field_review.html"


def create(args):
    root = args.out
    root.mkdir(parents=True,exist_ok=False)
    try:
        head = subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,stderr=subprocess.DEVNULL,text=True).strip()
    except (OSError,subprocess.CalledProcessError):
        head = None
    packages = {}
    for name in ("numpy","scipy","av","pillow","opencv-python","opencv-python-headless","lerobot"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    sources = [ROOT/n for n in ("field_data.py","swap_v2_policy.py","policy_v2.py","v2_lab.py","stack_v2_policy.py")]
    sources += list((ROOT/"track1").glob("*.py"))+[ROOT/"track1/stack_v2_profile.json"]
    console = args.console if args.cmd!="collect" else Path(v2_lab.read(v2_lab.settings_path(args))["console"])
    sources += list((console/"scripts").glob("*.py"))
    files = {(p.relative_to(ROOT).as_posix() if p.parent!=console/"scripts"
              else "console/"+p.name):sha(p) for p in sources}
    domain={"collect":"hardware","photos":"camera_only","practice":"simulation"}[args.cmd]
    meta=dict(schema=SCHEMA,id=uuid4().hex,domain=domain,station=args.station,
              condition=args.condition,started_utc=datetime.now(timezone.utc).isoformat(),
              git_head=head,source_sha256=files,python=platform.python_version(),packages=packages,
              free_gib=round(shutil.disk_usage(root).free/2**30,2))
    rec.save(root/"session.json",meta)
    print("Session",root.resolve(),"domain",domain,"free GiB",meta["free_gib"],flush=True)
    if args.cmd=="collect":
        shutil.copyfile(v2_lab.settings_path(args).parent/"rig.json",root/"rig.json")
    return root


def synced_images(frames, ports, max_skew, timeout=8.):
    deadline = time.monotonic()+timeout
    while time.monotonic()<deadline:
        samples={role:frames.get(port) for role,port in ports.items()}
        now=time.monotonic()
        if all(samples.values()):
            times=[f[0] for f in samples.values()]
            if max(times)<=now and now-min(times)<=.25 and max(times)-min(times)<=max_skew/1000:
                return ({k:cv2.cvtColor(v[1],cv2.COLOR_BGR2RGB) for k,v in samples.items()},
                        {k:round(1000*(now-v[0]),3) for k,v in samples.items()})
        time.sleep(.005)
    raise ValueError("No fresh camera set within requested skew. Check ports or other camera users.")


def snapshot(root, kind, images, ages, note, source):
    folder=root/("photo_"+uuid4().hex[:12])
    folder.mkdir()
    for role,rgb in images.items():
        require(role in VIEWS and rgb.shape==(480,640,3) and rgb.dtype==np.uint8,"Expected 640x480 RGB")
        Image.fromarray(rgb).save(folder/(role+".png"))
    rec.save(folder/"photo.json",dict(kind=kind,source=source,views=list(images),
             saved_utc=datetime.now(timezone.utc).isoformat(),age_ms=ages,
             skew_ms=round(max(ages.values())-min(ages.values()),3) if ages else None,note=note))
    print(folder.resolve().as_uri(),flush=True)


def photos(args,root):
    ports={"front":args.front,"right_wrist":args.right}
    if args.left:
        ports["left_wrist"]=args.left
    require(args.kind not in ("flow","sort","swap") or args.left,"Flow/Sort/Swap needs --left")
    require(len(set(Path(p).resolve() for p in ports.values()))==len(ports),"Use distinct camera paths")
    require(0<args.max_skew_ms<=250,"Skew must be in (0,250] ms")
    rec.save(root/"cameras.json",dict(ports=ports,max_skew_ms=args.max_skew_ms))
    console=v2_lab.official(args.console)
    frames={}
    workers=console.CameraWorkers(frames)
    try:
        workers.update(ports)
        print("Camera only. Enter a block/scene note or press Enter to save. Type /q to finish.")
        while True:
            try:
                note=input("Capture > ").strip()
            except EOFError:
                break
            if note=="/q":
                break
            try:
                images,ages=synced_images(frames,ports,args.max_skew_ms)
            except ValueError as exc:
                print("Nothing saved.",exc,"Retry or type /q to finish.")
                continue
            snapshot(root,args.kind,images,ages,note,"camera_only")
            print("Latest frame ages (ms)",ages)
    finally:
        workers.close()


def replay_photo(args,root):
    # Exercises the still-image data path without accessing any device.
    images={}
    for role,name in (("front","front"),("right_wrist","wrist")):
        path=args.console/f"data/eai/lift/videos/observation.images.{name}/chunk-000/file-000.mp4"
        with av.open(str(path)) as video:
            images[role]=next(video.decode(video=0)).to_ndarray(format="rgb24")
    snapshot(root,"lift",images,{},"TA recording, frame 0","simulation")


def get_labels(meta,items,path):
    data=load(path)
    require(data["session"]==meta["id"],"Labels belong to another session")
    labels=data["labels"]
    require(isinstance(labels,dict) and set(labels)=={r["id"] for r in items},"Label list differs from session")
    for item in items:
        row=labels[item["id"]]
        require(isinstance(row,dict) and set(row)=={"result","reason","group","condition","split","truth"}
                and all(isinstance(s,str) for s in row.values()),"Malformed label row")
        require(row["condition"].strip(),"Missing condition")
        legal=("pass","fail","skip","unreviewed") if item["type"]=="run" else ("keep","skip","unreviewed")
        require(row["result"] in legal and row["split"] in ("unassigned","calibration","dev","test"),
                "Invalid label or split")
        if row["result"] in ("fail","skip"):
            require(row["reason"].strip(),"Explain failures and exclusions")
        if row["result"]=="pass":
            require(item.get("sent_steps",0)>0,"No verified full-arm command for pass")
        item["label"]=row


def photo_info(folder,domain):
    info=load(folder/"photo.json")
    require(domain in ("camera_only","simulation") and info["source"]==domain and info["kind"] in KINDS,
            "Photo domain mismatch")
    roles=set(info["views"])
    require(roles in ({"front","right_wrist"},set(VIEWS)) and len(roles)==len(info["views"]),"Invalid photo roles")
    if info["kind"] in ("flow","sort","swap"):
        require(roles==set(VIEWS),"Missing dual arm view")
    if domain=="camera_only":
        config=load(folder.parent/"cameras.json")
        ages=info["age_ms"]
        require(set(config["ports"])==set(ages)==roles and all(0<=v<=250 for v in ages.values()),
                "Invalid camera timing or roles")
        skew=round(max(ages.values())-min(ages.values()),3)
        require(skew==info["skew_ms"] and skew<=config["max_skew_ms"]+.001,"Camera timing mismatch")
    for role in roles:
        with Image.open(folder/(role+".png")) as img:
            require(img.mode=="RGB" and img.size==(640,480),"Image schema mismatch")
            img.verify()
    return info


def run_inventory(logs, folders):
    """Cross-check Run starts even if the recorder never created a folder."""
    expected, recorded = Counter(), Counter()
    for paths, counts in ((logs,expected),([p/"events.jsonl" for p in folders],recorded)):
        for path in paths:
            with path.open(encoding="utf-8-sig") as src:
                for line in src:
                    e=json.loads(line)
                    if e["event"]=="operation_started" and e["operation"]=="run":
                        counts[(e["task"],e["time"])]+=1
    return [f"{kind} {task} @ {t} (x{n})" for kind,delta in
            (("Missing Run",expected-recorded),("Unconfirmed Run",recorded-expected))
            for (task,t),n in delta.items()]


def measurements(root, intrinsics_path, dest):
    """Convert clicked original pixels to rectified pixels for fit_camera.py."""
    meta=load(root/"session.json")
    require(meta["domain"]=="camera_only","Use real camera-only photos for calibration")
    cfg=load(intrinsics_path)
    require(cfg.get("domain","measured")=="measured" and "table_points" not in cfg
            and "front_from_base" not in cfg,"Use measured intrinsics from this station")
    k=intrinsics(cfg["front_K"])
    intrinsics(cfg["wrist_K"])
    dist=np.asarray(cfg["front_dist"],dtype=float)
    require(dist.shape==(5,) and np.isfinite(dist).all(),"Supply five measured front distortion coefficients")
    manifest,_=review(root)
    points=[]
    for item in manifest["items"]:
        label=item["label"]
        if item["task"]=="calibration" and item["candidate"] and label["split"]=="calibration":
            rows=np.asarray(json.loads(label["truth"]),dtype=float)
            require(rows.ndim==2 and rows.shape[1]==4 and np.isfinite(rows).all(),
                    "Expected [x_m, y_m, u_raw, v_raw] rows")
            points.extend(rows.tolist())
    require(len(points)>=6,"Need at least six retained calibration points")
    xy,pixels=np.hsplit(np.array(points),2)
    require(np.max(np.abs(xy))<=1 and len(np.unique(xy,axis=0))>=6 and
            np.linalg.matrix_rank(xy-xy.mean(axis=0))==2,"Need six distinct non-collinear table points in metres")
    require((pixels>=0).all() and (pixels<[640,480]).all(),"Point outside original frame")
    rect=rectify_clicks(pixels,k,dist)
    cfg["table_points"]=np.hstack([xy,rect]).tolist()
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open("x",encoding="utf8") as out:
        json.dump(cfg,out,indent=2,allow_nan=False)
    print("Rectified table points",len(points),dest)


def review(root, labels=None):
    meta=load(root/"session.json")
    require(meta["schema"]==SCHEMA and meta["domain"] in ("hardware","simulation","camera_only"),"Wrong session")
    domain=meta["domain"]
    items=[]
    files=[root/name for name in ("session.json","rig.json","cameras.json") if (root/name).is_file()]
    for folder in sorted([*root.glob("episode_*"),*root.glob("photo_*")]):
        require(folder.is_dir() and not folder.is_symlink(),"Unexpected entry")
        run=folder.name.startswith("episode_")
        item=dict(id=folder.name,type="run" if run else "photo",task="unknown",views=[],error=None)
        label=dict(result="unreviewed",reason="",group="",condition=meta["condition"],split="unassigned",truth="")
        item["label"]=label
        files.extend(p for p in folder.iterdir() if p.name in RAW|{"photo.json",*(v+".png" for v in VIEWS)})
        try:
            if run:
                result=load(folder/"result.json")
                require(domain==result["domain"] and domain!="camera_only" and result["task"] in v2_lab.ALL_TASKS,
                        "Unexpected Run domain or task")
                item.update(task=result["task"],operation=result["operation"],last_phase=result["last_phase"])
                label.update(result=result["result"],reason=result["reason"])
                rows,summary=join_episode(folder)
                path=folder/"aligned.jsonl"
                write_rows(path,rows)
                files.append(path)
                item.update(summary)
            else:
                info=photo_info(folder,domain)
                item.update(task=info["kind"],views=info["views"],skew_ms=info["skew_ms"])
                label["reason"]=info["note"]
        except (OSError,KeyError,TypeError,ValueError,IndexError,OverflowError,av.FFmpegError) as exc:
            item["error"]=str(exc)
        items.append(item)
    logs=sorted((root/"official").glob("*.jsonl"))
    files.extend(logs)
    require(items or logs,"Session has no Run or photo data")
    local=root/"labels.json"
    if labels or local.exists():
        get_labels(meta,items,labels or local)
    splits={}
    for item in items:
        label=item["label"]
        group=label["group"].strip()
        split=label["split"]
        if split!="unassigned":
            require(group,"Assign a scene group before setting a split")
            require(splits.setdefault(group,split)==split,"Same scene group in multiple splits")
        # A complete episode candidate is separate from task scoring.
        item["candidate"]=bool(not item["error"] and split!="unassigned" and (
            (domain=="camera_only" and label["result"]=="keep") or
            (domain=="hardware" and label["result"]=="pass" and item["operation"]=="operation_finished"
             and item["paired"]==item["samples"])))
    rates={}
    for task in v2_lab.ALL_TASKS:
        c=Counter(r["label"]["result"] for r in items if domain=="hardware"
                  and r["type"]=="run" and r["task"]==task)
        n=c["pass"]+c["fail"]
        rates[task]=dict(passed=c["pass"],failed=c["fail"],skipped=c["skip"],
                         unreviewed=c["unreviewed"],reviewed_rate=c["pass"]/n if n else None)
    problems=[r["id"] for r in items if r["error"]]
    try:
        problems.extend(run_inventory(logs,root.glob("episode_*")))
    except (OSError,ValueError,KeyError,TypeError) as exc:
        problems.append("Incomplete Run logs: "+str(exc))
    if not items:
        problems.append("No Run or photo recorded")
    if labels:
        rec.save(local,dict(session=meta["id"],labels={r["id"]:r["label"] for r in items}))
    if local.exists():
        files.append(local)
    pending=[r["id"] for r in items if r["label"]["result"]=="unreviewed"]
    groups={}
    for item in items:
        label=item["label"]
        key=(item["type"],item["task"],label["condition"].strip(),label["split"])
        counts=groups.setdefault(key,Counter())
        counts[label["result"]]+=1
        counts["candidates"]+=int(item["candidate"])
        counts["samples"]+=item.get("samples",0)
        counts["paired"]+=item.get("paired",0)
    by_condition=[dict(type=k,task=t,condition=c,split=s,counts=v) for (k,t,c,s),v in groups.items()]
    manifest=dict(schema=SCHEMA,session=meta["id"],station=meta["station"],domain=domain,
                  hardware_rates=rates,errors=problems,pending=pending,items=items,by_condition=by_condition,
                  review_complete=not (problems or pending),
                  units="normalized absolute positions, gripper percent",
                  timing="event time in seconds; video_ms relative to first encoded sample; camera_age_s is host frame age",
                  action="command_sent, null when any arm was not sent; raw=policy target; limited=console target")
    rec.save(root/"manifest.json",manifest)
    page=REVIEW.read_text(encoding="utf-8-sig").replace("__DATA__",json.dumps(manifest).replace("<","\\u003c"))
    rec.write(root/"index.html",page)
    files.extend([root/"manifest.json",root/"index.html"])
    print((root/"index.html").resolve().as_uri(),flush=True)
    print("Domain",domain,"items",len(items),"recording errors",problems,"unreviewed",len(pending))
    return manifest,files


def catalog(roots, dest):
    """One row per attempt or photo set, with scene split checks across sessions."""
    sessions=set()
    splits={}
    rows=[]
    for root in roots:
        manifest,_=review(root)
        require(manifest["session"] not in sessions,"Duplicate session")
        sessions.add(manifest["session"])
        require(manifest["review_complete"],f"Resolve recording errors and pending labels in {root}")
        for item in manifest["items"]:
            label=item["label"]
            group,split=label["group"].strip(),label["split"]
            if split!="unassigned":
                require(splits.setdefault(group,split)==split,f"Group {group} occurs in multiple splits")
            row={k:manifest[k] for k in ("domain","station","session")}
            row.update({k:item.get(k) for k in ("id","type","task","candidate","operation","last_phase",
                        "samples","sent_steps","paired","dropped","limited_steps","capture_hz","max_age_ms",
                        "p95_inference_ms","skew_ms")})
            row.update(label)
            row["path"]=str((root/item["id"]).resolve())
            rows.append(row)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open("x",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Records",len(rows),"candidates",sum(r["candidate"] for r in rows),dest)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="cmd",required=True)
    for name in ("practice","collect","photos"):
        sub=commands.add_parser(name)
        sub.add_argument("--out",type=Path,required=True,help="New session directory")
        sub.add_argument("--station",required=name!="practice",default="offline")
        sub.add_argument("--condition",default="nominal")
        if name!="collect":
            sub.add_argument("--console",type=Path,default=v2_lab.CONSOLE)
        if name=="collect":
            sub.add_argument("--approved-swap",action="store_true",help="Use Swap-only setup and authorized Sort slot")
            sub.add_argument("--video",action="store_true",help="Record RGB only with on-site permission")
        if name=="photos":
            sub.add_argument("--kind",choices=KINDS,required=True)
            sub.add_argument("--front",required=True)
            sub.add_argument("--right",required=True)
            sub.add_argument("--left")
            sub.add_argument("--max-skew-ms",type=float,default=50)
        if name=="practice":
            sub.add_argument("--urdf",type=Path,default=v2_lab.COURSE_URDF)
            sub.add_argument("--course-view",action="store_true")
            sub.add_argument("--auto-table",action=argparse.BooleanOptionalAction,default=False)
            sub.set_defaults(video=True)
    for name in ("review","pack"):
        sub=commands.add_parser(name)
        sub.add_argument("session",type=Path)
        sub.add_argument("--labels",type=Path)
        if name=="pack":
            sub.add_argument("--out",type=Path,required=True)
    commands.add_parser("audit").add_argument("archive",type=Path)
    sub=commands.add_parser("catalog",help="Merge fully reviewed sessions and check scene splits")
    sub.add_argument("sessions",nargs="+",type=Path)
    sub.add_argument("--out",type=Path,required=True)
    sub=commands.add_parser("measurements",help="Make table_points for fit_camera.py from imported calibration labels")
    sub.add_argument("session",type=Path)
    sub.add_argument("--intrinsics",type=Path,required=True)
    sub.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.cmd=="catalog":
        catalog(args.sessions,args.out)
        return
    if args.cmd=="measurements":
        measurements(args.session,args.intrinsics,args.out)
        return
    if args.cmd=="audit":
        print("Archive verified, files:",audit(args.archive))
        return
    if args.cmd in ("review","pack"):
        root=args.session
    else:
        if args.cmd=="collect" and not v2_lab.settings_path(args).is_file():
            parser.error("Run v2_lab.py setup and ready with measured calibration first.")
        require(args.station.strip() and args.condition.strip(),"Supply station and condition")
        root=create(args)
        if args.cmd=="practice":
            replay_photo(args,root)
            args.out=root
            v2_lab.practice(args)
        elif args.cmd=="collect":
            v2_lab.lab(args,recording_root=root)
        else:
            photos(args,root)
    manifest,files=review(root,getattr(args,"labels",None))
    if args.cmd=="pack":
        print("Verified local backup",args.out,pack(root,files,args.out),"files")
    if manifest["errors"]:
        raise SystemExit("Incomplete data retained. Inspect errors in index.html before using these records.")


if __name__=="__main__":
    main()
