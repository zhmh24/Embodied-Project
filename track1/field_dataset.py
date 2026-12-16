"""Offline, event-ordered alignment and integrity checks for Console V2 Run logs."""
import csv
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED

import av
import numpy as np

from track1.arm_spec import JOINT_NAMES
from track1.console_policy import TASKS
from track1.stack_record import DUAL_VIEWS, VIEWS, SWAP_PROMPT, write

PROMPTS = {v:k for k,v in TASKS.items()}
PROMPTS["swap"] = SWAP_PROMPT
END = {"operation_finished", "operation_error", "operation_stopped", "interrupted"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return Path(path).read_text(encoding="utf-8-sig")


def load(path):
    return json.loads(read(path))


def digest(file):
    return hashlib.file_digest(file, "sha256").hexdigest()


def sha(path):
    with path.open("rb") as f:
        return digest(f)


def vector(values):
    x = np.asarray(values,dtype=float)
    require(x.shape==(6,) and np.isfinite(x).all(), "Expected six finite positions per arm")
    return x.tolist()


def indexed(folder, name, columns=None):
    items = {}
    with (folder/name).open(encoding="utf-8-sig",newline="") as f:
        table = csv.DictReader(f)
        if columns:
            require(table.fieldnames == ["index","time",*columns], f"{name} joint order")
        for row in table:
            i = int(row["index"])
            require(i not in items, f"{name} duplicate index {i}")
            items[i] = row
    return items


def join_episode(folder):
    """Keep unsent and partially sent steps. A new policy sample closes the prior step."""
    result = load(folder/"result.json")
    task, domain = result["task"], result["domain"]
    require(task in PROMPTS and result["episode"]==folder.name and domain in ("simulation","hardware"),
            "Incorrect task, domain or episode ID")
    dual = task in ("sort","swap")
    route = "sort" if task=="swap" else task
    sides = ["left_arm","right_arm"] if dual else ["right_arm"]
    views = list(DUAL_VIEWS if dual else VIEWS)
    columns = [s+"_"+k for s in sides for k in JOINT_NAMES] if dual else list(JOINT_NAMES)
    cfg = load(folder/"config.json")
    require(cfg["task"]==task and cfg["units"]=="normalized" and cfg["domain"]==domain
            and list(cfg["views"])==views and cfg["joint_order"]==columns, "Config mismatch")
    require((cfg.get("prompt") or PROMPTS[task]).lower().strip()==PROMPTS[task], "Prompt mismatch")
    require(load(folder/"calibration.json")["domain"]==("measured" if domain=="hardware" else "offline"),
            "Wrong calibration domain")
    if task=="swap":
        require(cfg["console_prompt"]==PROMPTS["sort"] and load(folder/"calibration.json")["tasks"]==["swap"],
                "Unexpected Swap transport or calibration")
    states = indexed(folder,"states.csv",columns)
    actions = indexed(folder,"actions.csv",columns)
    vision = indexed(folder,"perception.csv")
    rows, sent_count = [],dict.fromkeys(sides,0)
    age = observation = current = started = end = None
    stamps = []
    with (folder/"events.jsonl").open(encoding="utf8") as f:
        for line in f:
            event = json.loads(line)
            k,t = event["event"],event["time"]
            require(math.isfinite(t) and not end, "Malformed event order")
            if k=="operation_started":
                require(not started and event["operation"]=="run" and event["task"]==route
                        and event["joint_units"]=="normalized" and list(event["joint_order"])==list(JOINT_NAMES)
                        and event["simulated"] is (domain=="simulation"), "Invalid Run header")
                started = event
                continue
            require(started, "Missing Run header")
            if k=="camera_age":
                age = event
            elif k=="measured":
                # camera_age is also logged after inference. Only the one just
                # before this measurement describes the image given to the policy.
                observation = (event,age)
                age = None
                current = None
            elif k=="policy_sample":
                i = event["index"]
                require(i==len(rows) and observation is not None, f"Missing observation {i}")
                measured,cam = observation
                observation = None
                require(cam and set(cam["seconds"])==set(views), f"Missing camera event {i}")
                require(all(math.isfinite(v) and v>=0 for v in cam["seconds"].values()), "Invalid frame age")
                state = sum((vector(measured["joints"][s]) for s in sides),[])
                require(float(states[i]["time"])==t==float(vision[i]["time"])
                        and np.allclose([float(states[i][c]) for c in columns],state,rtol=0,atol=1e-5),
                        f"State mismatch {i}")
                ms = event["video_ms"]
                require(vision[i]["video_ms"]==("" if ms is None else str(ms))
                        and vision[i]["phase"]==event["phase"], f"Perception mismatch {i}")
                if ms is not None:
                    require(cfg["video"] and (not stamps or ms>stamps[-1]), "Invalid video clock")
                    stamps.append(ms)
                require(not rows or t>=rows[-1]["time"], "System clock moved backwards")
                current = dict(index=i,time=t,measured_time=measured["time"],phase=event["phase"],
                               video_ms=ms,video_index=len(stamps)-1 if ms is not None else None,
                               camera_age_s=cam["seconds"],camera_log_time=cam["time"],
                               state=state,latency_ms=event["latency_ms"],raw=None,limited=None,
                               sent_by_arm={},sent_time={},action=None)
                rows.append(current)
            elif k=="policy_targets":
                require(current and current["raw"] is None and set(event["arms"])==set(sides),
                        "Targets without unique policy sample")
                for key in ("raw","limited"):
                    current[key] = sum((vector(event["arms"][s][key]) for s in sides),[])
                i = current["index"]
                require(float(actions[i]["time"])==current["time"]
                        and np.allclose([float(actions[i][c]) for c in columns],current["raw"],rtol=0,atol=1e-5),
                        f"Policy target mismatch {i}")
            elif k=="command_sent":
                s = event["arm"]
                require(current and current["raw"] is not None and s in sides
                        and s not in current["sent_by_arm"], "Unmatched or duplicate command")
                current["sent_by_arm"][s] = vector(event["target"])
                current["sent_time"][s] = t
                sent_count[s] += 1
                if len(current["sent_by_arm"])==len(sides):
                    current["action"] = sum((current["sent_by_arm"][side] for side in sides),[])
            elif k in END:
                end = k
    require(end and end==result["operation"] and sent_count==result["sent_by_arm"], "Terminal event or sent count mismatch")
    require(len(rows)==len(states)==len(vision)==result["samples"] and len(rows)>0, "Sample counts differ")
    require(set(actions)=={r["index"] for r in rows if r["raw"] is not None}, "Unmatched action rows")
    require(result["status"]=="saved" and len(stamps)==result["frames"], "Recording incomplete")
    if cfg["video"]:
        require(stamps and len(stamps)+result["dropped"]==len(rows), "Dropped frame accounting mismatch")
        for view in views:
            with av.open(str(folder/(view+".mp4"))) as src:
                pts=[]
                for frame in src.decode(video=0):
                    require((frame.width,frame.height)==(640,480), "Image dimensions changed")
                    pts.append(round(frame.time*1000))
                require(pts==stamps, f"{view} timestamps differ")
    valid = [r for r in rows if r["action"] is not None]
    paired = sum(r["video_ms"] is not None for r in valid)
    for r in rows:
        r["paired"] = r["action"] is not None and r["video_ms"] is not None
    return rows,dict(prompt=PROMPTS[task],console_task=route,joint_order=columns,views=views if cfg["video"] else [],
                     samples=len(rows),sent_steps=len(valid),paired=paired,
                     unsent=len(rows)-len(valid),dropped=result["dropped"],
                     capture_hz=round((len(rows)-1)/(rows[-1]["time"]-rows[0]["time"]),3)
                     if rows[-1]["time"]>rows[0]["time"] else None,
                     max_age_ms=round(1000*max(max(r["camera_age_s"].values()) for r in rows),2),
                     p95_inference_ms=round(float(np.percentile([r["latency_ms"] for r in rows],95)),3),
                     limited_steps=result["limited_steps"])


def write_rows(path, rows):
    text = "".join(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n" for r in rows)
    write(path,text)


def audit(path):
    with ZipFile(path) as z:
        index = json.loads(z.read("SHA256.json"))
        names = z.namelist()
        require(len(names)==len(set(names)) and set(names)==set(index)|{"SHA256.json"}
                and "manifest.json" in index, "Incomplete archive")
        for name,expected in index.items():
            with z.open(name) as f:
                require(digest(f)==expected, f"Checksum mismatch {name}")
        return len(index)


def pack(root, files, dest):
    require(not dest.exists() and dest.suffix.lower()==".zip", "Select a new .zip outside the session")
    require(not dest.resolve().is_relative_to(root.resolve()), "Save archive outside the session")
    dest.parent.mkdir(parents=True,exist_ok=True)
    checks = {}
    for path in sorted(set(files)):
        require(path.resolve().is_relative_to(root.resolve()) and not path.is_symlink(), "Unexpected external file")
        checks[path.relative_to(root).as_posix()] = sha(path)
    # Store encoded video as-is. Exclusive creation also protects concurrent exports.
    with ZipFile(dest,"x",compression=ZIP_STORED) as z:
        for name in checks:
            z.write(root/name,name)
        z.writestr("SHA256.json",json.dumps(checks,indent=2))
    return audit(dest)
