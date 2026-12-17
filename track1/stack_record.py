"""Optional local V2 recorder. No robot or camera access."""
import base64
import csv
from copy import deepcopy
from functools import wraps
from contextlib import ExitStack
from fractions import Fraction
import html
import io
import json
import logging
from pathlib import Path
import queue
import threading
import time
from uuid import uuid4

import av
import numpy as np
from PIL import Image, ImageDraw

from track1.arm_spec import JOINT_NAMES
from track1.stack_v2 import ConsoleLocator

ACTIVE = None
VIEWS = ("front", "wrist")
SWAP_PROMPT = "swap the red and green cubes"
DUAL_VIEWS = ("front", "left_wrist", "right_wrist")
_published = threading.RLock()


def write(path, data):
    temp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    temp.write_text(data, encoding="utf8")
    # A Windows reader may briefly keep the destination open during refresh.
    with _published:
        for attempt in range(6):
            try:
                temp.replace(path)
                return
            except PermissionError:
                if attempt == 5:
                    temp.unlink(missing_ok=True)
                    raise
                time.sleep(.01 * (attempt+1))


def optional_display(function):
    """A busy preview/summary must never interrupt saving an episode."""
    @wraps(function)
    def display(*args, **kwargs):
        try:
            with _published:
                return function(*args, **kwargs)
        except Exception as error:
            print("Diagnostic display skipped:", error, flush=True)
    return display


def save(path, value):
    write(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n")


def registration_status(report):
    if report is None:
        return "off"
    if report.get("rejected"):
        return "rejected"
    return "applied" if report["applied"] else "unchanged"


def summary(root):
    buf = io.StringIO()
    fields = ["episode", "task", "domain", "operation", "status", "frames", "dropped", "last_phase",
              "sent_by_arm", "limited_steps", "max_camera_age_ms", "p95_inference_ms",
              "duration_s", "visual", "result", "reason", "registration"]
    table = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    table.writeheader()
    for path in sorted(root.glob("episode_*/result.json")):
        row = json.loads(path.read_text())
        config = path.with_name("config.json")
        if config.is_file():
            row["registration"] = registration_status(json.loads(config.read_text(encoding="utf8")).get("table_fit"))
        table.writerow(row)
    write(root/"summary.csv", buf.getvalue())


class Video:
    def __init__(self, path):
        self.file = av.open(str(path), "w")
        self.stream = self.file.add_stream("libx264", rate=30)
        codec = self.stream.codec_context
        codec.width, codec.height = 640, 480
        codec.pix_fmt = "yuv420p"
        self.stream.time_base = Fraction(1, 1000)
        codec.time_base = Fraction(1, 1000)
        codec.options = {"preset":"ultrafast", "crf":"21", "tune":"zerolatency"}
        codec.thread_count = 1

    def add(self, image, ms):
        frame = av.VideoFrame.from_ndarray(image, format="rgb24")
        frame.pts, frame.time_base = ms, Fraction(1,1000)
        for packet in self.stream.encode(frame):
            self.file.mux(packet)

    def close(self):
        try:
            for packet in self.stream.encode():
                self.file.mux(packet)
        finally:
            self.file.close()


@optional_display
def panel(root, title, text, images=None):
    cards = ""
    if images:
        for key, rgb in zip(DUAL_VIEWS if len(images)==3 else VIEWS, images):
            picture = Image.fromarray(rgb)
            pen = ImageDraw.Draw(picture)
            for color, stroke in (("red", "#ff745d"), ("green", "#48f2bc")):
                box = ConsoleLocator._bounds(rgb, color)
                if box is not None:
                    pen.rectangle(box.tolist(), outline=stroke, width=2)
            buf = io.BytesIO()
            picture.save(buf, "JPEG", quality=75)
            cards += f'<figure>{key}<img src="data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}"></figure>'
    write(root/"live.html", f"""<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="1">
<title>SO-101 · Live</title><style>body{{background:#102334;color:#eff6ff;font:18px/1.6 system-ui;margin:4%}}
h2{{color:#62e4bc}}section{{display:flex;gap:2%}}figure{{flex:1;min-width:0;margin:0}}img{{width:100%;display:block}}
pre{{white-space:pre-wrap}}</style><small>SO-101　/　只读监视　·　{time.strftime('%H:%M:%S')}</small>
<h2>{html.escape(title)}</h2><section>{cards}</section><pre>{html.escape(text)}</pre>
彩框仅表示原图颜色区域。坐标取最近一次策略估计。画面可能滞后，请以官方控制台为准。</html>""")


class Episode:
    def __init__(self, root, start, video, task="stack", domain="unknown"):
        self.root, self.video = root, video
        self.task, self.domain = task, domain
        self.views = DUAL_VIEWS if task in ("sort","swap") else VIEWS
        self.sides = ("left_arm", "right_arm") if task in ("sort","swap") else ("right_arm",)
        self.columns = ([f"{side}_{name}" for side in self.sides for name in JOINT_NAMES]
                        if task in ("sort","swap") else list(JOINT_NAMES))
        self.path = root / (time.strftime("episode_%Y%m%d_%H%M%S_")+uuid4().hex[:6])
        self.start = start
        self.items = queue.SimpleQueue()
        self.slots = threading.BoundedSemaphore(12)
        self.dropped = self.count = self.frames = 0
        self.diagnostics = {}
        self.last = "ready"
        self.visual = None
        self.error = self.video_error = None
        self.worker = threading.Thread(target=self.consume, name="stack-writer", daemon=True)
        self.worker.start()

    def capture(self, policy, inputs, target, stamp, latency):
        if self.error:
            return
        c = policy.controller
        if not self.count:
            scale = ({key:value.tolist() for key,value in policy.scales.items()}
                     if hasattr(policy,"scales") else policy.scale.tolist())
            locator = getattr(c, "locator", None)
            active_front = getattr(locator, "world_to_camera", None)
            backend = getattr(policy, "backend", policy)
            self.items.put(("settings", dict(scale=scale, jaw_profile=getattr(c,"profile",None),
                pickup_height_m=getattr(c,"pickup_height_m",None),
                cross_view=getattr(c,"cross_view_calibration",False),
                table_fit=getattr(policy,"table_fit",None) or getattr(backend, "table_fit", None),
                stack_mode=getattr(backend, "stack_mode", None),
                active_front_from_base=active_front.tolist() if active_front is not None else None,
                task=self.task, domain=self.domain, views=self.views, units="normalized",
                prompt=(SWAP_PROMPT if self.task=="swap" else inputs.get("prompt")),
                console_prompt=inputs.get("prompt"),
                calibration=policy.calibration, joint_order=self.columns, video=self.video)))
        images = None
        if self.video and not self.video_error:
            if self.slots.acquire(False):
                images = tuple(inputs["images"][v].copy() for v in self.views)
            else:
                self.dropped += 1
        state = np.concatenate([inputs["state"][s] for s in self.sides]).tolist()
        sample = dict(index=self.count, time=stamp, phase=policy.phase, finished=policy.finished,
                      latency_ms=round(latency, 3), width_ticks=getattr(c,"held_ticks",None),
                      reason=getattr(policy,"reason",""),
                      red=getattr(c,"pickup_xy",None), green=getattr(c,"goal_xy",None),
                      shift=getattr(c,"front_shift_px",np.zeros(2)).tolist(),
                      local_shift=getattr(c, "local_shift_mm", None),
                      base_height_mm=1000*getattr(c, "base_z", 0.),
                      alignment=getattr(c,"last_alignment",None), visual=getattr(c,"inspection",None))
        # Freeze the latest compact planner evidence, including in-place updates.
        if self.task in ("stack","swap"):
            self.diagnostics = deepcopy({key:getattr(c,key) for key in
                                         ("events","feedback_log","placement_log") if hasattr(c,key)})
        self.items.put(("sample", (sample, state, None if target is None else target.tolist(), images)))
        self.count += 1

    def fail_video(self, exc):
        self.video_error = str(exc)
        print("Stack video unavailable, keeping telemetry:", exc, flush=True)

    def close_video(self, video):
        try:
            video.close()
        except Exception as exc:
            self.fail_video(exc)

    def consume(self):
        try:
            self.path.mkdir()
            with ExitStack() as files:
                def table(name, header):
                    f = files.enter_context((self.path/name).open("w", newline="", buffering=1))
                    writer = csv.writer(f)
                    writer.writerow(header)
                    return writer
                columns = ["index","time", *self.columns]
                states = table("states.csv", columns)
                actions = table("actions.csv", columns)
                perception = table("perception.csv", ["index","time","phase","red_x_m","red_y_m",
                    "green_x_m","green_y_m","shift_x_px","shift_y_px","width_ticks","latency_ms","video_ms",
                    "pickup_dx_mm","pickup_dy_mm"])
                events = files.enter_context((self.path/"events.jsonl").open("w", buffering=1))
                videos, latency = [], []
                sent = {side:0 for side in self.sides}
                limited, max_age = 0, 0.
                first, ms, next_preview = None, -1, 0
                while True:
                    kind, data = self.items.get()
                    if kind == "settings":
                        save(self.path/"calibration.json", data.pop("calibration"))
                        save(self.path/"config.json", data)
                    elif kind == "event":
                        print(json.dumps(data), file=events)
                        if data["event"] == "command_sent":
                            sent[data["arm"]] += 1
                        elif data["event"] == "camera_age":
                            max_age = max([max_age, *data["seconds"].values()])
                        elif data["event"] == "policy_targets":
                            limited += int(any(not np.allclose(v["raw"],v["limited"],atol=1e-5,rtol=0)
                                               for v in data["arms"].values()))
                        if data["event"] in ("operation_finished","operation_stopped","operation_error","interrupted"):
                            break
                    else:
                        row, q, a, images = data
                        latency.append(row["latency_ms"])
                        stamp = row["time"]
                        key = [row["index"], stamp]
                        self.last, self.visual = row["phase"], row["visual"]
                        states.writerow([*key,*q])
                        if a is not None:
                            actions.writerow([*key,*a])
                        red, green = row["red"] or [None]*2, row["green"] or [None]*2
                        if images:
                            try:
                                if self.video_error:
                                    images = None
                                else:
                                    if first is None:
                                        first = stamp
                                        for name in self.views:
                                            video = Video(self.path/(name+".mp4"))
                                            files.callback(self.close_video, video)
                                            videos.append(video)
                                    ms = max(ms+1, round((stamp-first)*1000))
                                    for video, image in zip(videos,images):
                                        video.add(image,ms)
                                    self.frames += 1
                            except Exception as exc:
                                self.fail_video(exc)
                                images = None
                            self.slots.release()
                        row["video_ms"] = ms if images else None
                        perception.writerow([*key,self.last,*red,*green,*row["shift"],row["width_ticks"],
                                             row["latency_ms"], row["video_ms"], *(row["local_shift"] or [None, None])])
                        print(json.dumps(dict(event="policy_sample", **row)), file=events)
                        if stamp >= next_preview:
                            next_preview = stamp+.5
                            jaws = "   ".join(f"{side} {width:.1f}%" for side,width in zip(self.sides,q[5::6]))
                            panel(self.root, self.task.upper()+" · "+self.path.name+" · "+self.last,
                                  f"夹爪 {jaws}   推理 {row['latency_ms']} ms   视频丢帧 {self.dropped}   {row['reason']}\n"
                                  f"抓取 XY (m) {np.round(red,4) if red[0] is not None else '—'}   目标 XY (m) {np.round(green,4) if green[0] is not None else '—'}   主点修正 (px) {np.round(row['shift'],2)}", images)
            result = dict(episode=self.path.name, task=self.task, domain=self.domain,
                          operation=data["event"], frames=self.frames,
                          sent_by_arm=sent,limited_steps=limited,max_camera_age_ms=round(max_age*1000,2),
                          p95_inference_ms=round(float(np.percentile(latency,95)),3) if latency else None,
                          dropped=self.dropped, last_phase=self.last, status="video_error" if self.video_error else ("saved" if self.count else "no_samples"),
                          video_error=self.video_error, samples=self.count,
                          duration_s=round(data["time"]-self.start,3), visual=self.visual,
                          result="unreviewed", reason="")
            if self.diagnostics:
                try:
                    save(self.path/"planner.json", self.diagnostics)
                except (ValueError,TypeError) as exc:
                    result["diagnostic_error"] = str(exc)
                    print("Planner diagnostics unavailable",exc,flush=True)
            save(self.path/"result.json", result)
            optional_display(summary)(self.root)
            panel(self.root, self.path.name+" · "+data["event"],
                  f"{self.video_error or result['status']}　最后阶段 {self.last}　视频 {self.frames} 帧　丢帧 {self.dropped}　待人工标注")
            print(self.task.title()+" saved:", self.path, flush=True)
        except Exception as exc:
            self.error = str(exc)
            print("STACK RECORDING FAILED:", self.path, exc, flush=True)
            try:
                panel(self.root, "记录失败", self.error)
            except OSError:
                pass


class Recorder(logging.Handler):
    def __init__(self, root, video, tasks=("stack",)):
        super().__init__()
        self.tasks = tasks
        self.operation = None
        self.root, self.video = root, video
        self.current = None
        self.episodes = []
        root.mkdir(parents=True, exist_ok=True)
        panel(root, "等待 Run · "+", ".join(tasks), "同步录像开启" if video else "仅记录数值")

    def finish(self):
        if self.current:
            self.current.items.put(("event", dict(event="interrupted", time=time.time())))
            self.current = None

    def emit(self, record):
        try:
            event = json.loads(record.getMessage())
            kind = event["event"]
            if kind == "operation_started":
                self.finish()
                self.operation = event
                task = "swap" if tuple(self.tasks)==("swap",) and event["task"]=="sort" else event["task"]
                if event["operation"] == "run" and task in self.tasks:
                    domain = {True:"simulation",False:"hardware"}.get(event.get("simulated"),"unknown")
                    self.current = Episode(self.root, event["time"], self.video, task, domain)
                    self.episodes.append(self.current)
            if self.current:
                self.current.items.put(("event",event))
                if kind in ("operation_finished","operation_error","operation_stopped"):
                    self.current = None
        except Exception:
            self.handleError(record)

    def drain(self):
        self.finish()
        for ep in self.episodes:
            ep.worker.join()
