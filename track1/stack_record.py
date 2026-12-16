"""Optional local Stack recorder. No robot or camera access."""
import base64
import csv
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


def write(path, data):
    temp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    temp.write_text(data, encoding="utf8")
    temp.replace(path)


def save(path, value):
    write(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n")


def summary(root):
    buf = io.StringIO()
    fields = ["episode", "operation", "status", "frames", "dropped", "last_phase",
              "duration_s", "visual", "result", "reason"]
    table = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
    table.writeheader()
    for path in sorted(root.glob("episode_*/result.json")):
        table.writerow(json.loads(path.read_text()))
    write(root/"summary.csv", buf.getvalue())


class Video:
    def __init__(self, path):
        self.file = av.open(str(path), "w")
        self.stream = self.file.add_stream("libx264", rate=30)
        self.stream.width, self.stream.height = 640, 480
        self.stream.pix_fmt = "yuv420p"
        self.stream.time_base = Fraction(1, 1000)
        self.stream.codec_context.time_base = Fraction(1, 1000)
        self.stream.options = {"preset":"ultrafast", "crf":"21", "tune":"zerolatency"}
        self.stream.thread_count = 1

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


def panel(root, title, text, images=None):
    cards = ""
    if images:
        for key, rgb in zip(VIEWS, images):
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
<title>Stack · Live</title><style>body{{background:#102334;color:#eff6ff;font:18px/1.6 system-ui;margin:4%}}
h2{{color:#62e4bc}}section{{display:flex;gap:2%}}figure{{width:49%;margin:0}}img{{width:100%;display:block}}
pre{{white-space:pre-wrap}}</style><small>STACK　/　只读监视　·　{time.strftime('%H:%M:%S')}</small>
<h2>{html.escape(title)}</h2><section>{cards}</section><pre>{html.escape(text)}</pre>
彩框仅表示原图颜色区域。坐标取最近一次策略估计。画面可能滞后，请以官方控制台为准。</html>""")


class Episode:
    def __init__(self, root, start, video):
        self.root, self.video = root, video
        self.path = root / (time.strftime("episode_%Y%m%d_%H%M%S_")+uuid4().hex[:6])
        self.start = start
        self.items = queue.SimpleQueue()
        self.slots = threading.BoundedSemaphore(12)
        self.dropped = self.count = self.frames = 0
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
            self.items.put(("settings", dict(scale=policy.scale.tolist(), jaw_profile=c.profile,
                pickup_height_m=c.pickup_height_m, cross_view=c.cross_view_calibration,
                table_fit=getattr(policy, "table_fit", None), active_front_from_base=c.locator.world_to_camera.tolist(),
                calibration=policy.calibration, joint_order=JOINT_NAMES, video=self.video)))
        images = None
        if self.video and not self.video_error:
            if self.slots.acquire(False):
                images = tuple(inputs["images"][v].copy() for v in VIEWS)
            else:
                self.dropped += 1
        state = np.asarray(inputs["state"]["right_arm"]).tolist()
        sample = dict(index=self.count, time=stamp, phase=policy.phase, finished=policy.finished,
                      latency_ms=round(latency, 3), width_ticks=c.held_ticks,
                      red=getattr(c,"pickup_xy",None), green=getattr(c,"goal_xy",None),
                      shift=getattr(c,"front_shift_px",np.zeros(2)).tolist(),
                      local_shift=getattr(c, "local_shift_mm", None),
                      base_height_mm=1000*getattr(c, "base_z", 0.),
                      alignment=getattr(c,"last_alignment",None), visual=getattr(c,"inspection",None))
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
                columns = ["index","time", *JOINT_NAMES]
                states = table("states.csv", columns)
                actions = table("actions.csv", columns)
                perception = table("perception.csv", ["index","time","phase","red_x_m","red_y_m",
                    "green_x_m","green_y_m","shift_x_px","shift_y_px","width_ticks","latency_ms","video_ms",
                    "pickup_dx_mm","pickup_dy_mm"])
                events = files.enter_context((self.path/"events.jsonl").open("w", buffering=1))
                videos = []
                first, ms, next_preview = None, -1, 0
                while True:
                    kind, data = self.items.get()
                    if kind == "settings":
                        save(self.path/"calibration.json", data.pop("calibration"))
                        save(self.path/"config.json", data)
                    elif kind == "event":
                        print(json.dumps(data), file=events)
                        if data["event"] in ("operation_finished","operation_stopped","operation_error","interrupted"):
                            break
                    else:
                        row, q, a, images = data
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
                                        for name in VIEWS:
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
                            panel(self.root, self.path.name+" · "+self.last,
                                  f"夹爪 {q[5]:.1f}%   开度匹配 {row['width_ticks']} 帧   推理 {row['latency_ms']} ms   视频丢帧 {self.dropped}\n"
                                  f"抓取 XY (m) {np.round(red,4) if red[0] is not None else '—'}   目标 XY (m) {np.round(green,4) if green[0] is not None else '—'}   主点修正 (px) {np.round(row['shift'],2)}", images)
            result = dict(episode=self.path.name, operation=data["event"], frames=self.frames,
                          dropped=self.dropped, last_phase=self.last, status="video_error" if self.video_error else ("saved" if self.count else "no_samples"),
                          video_error=self.video_error, samples=self.count,
                          duration_s=round(data["time"]-self.start,3), visual=self.visual,
                          result="unreviewed", reason="")
            save(self.path/"result.json", result)
            summary(self.root)
            panel(self.root, self.path.name+" · "+data["event"],
                  f"{self.video_error or result['status']}　最后阶段 {self.last}　视频 {self.frames} 帧　丢帧 {self.dropped}　待人工标注")
            print("Stack saved:", self.path, flush=True)
        except Exception as exc:
            self.error = str(exc)
            print("STACK RECORDING FAILED:", self.path, exc, flush=True)
            try:
                panel(self.root, "记录失败", self.error)
            except OSError:
                pass


class Recorder(logging.Handler):
    def __init__(self, root, video):
        super().__init__()
        self.root, self.video = root, video
        self.current = None
        self.episodes = []
        root.mkdir(parents=True, exist_ok=True)
        panel(root, "等待 Stack Run", "双路录像开启" if video else "仅记录数值")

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
                if event["operation"] == "run" and event["task"] == "stack":
                    self.current = Episode(self.root, event["time"], self.video)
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
