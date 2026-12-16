"""Render a synchronized two-policy dashboard from logged SAPIEN camera frames."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont


PHASES = {
    "initial": "初始位置", "survey": "移开遮挡", "approach": "靠近红块",
    "descend": "对准抓取点", "pickup_clear": "退回重新定位", "close": "闭合夹爪",
    "lift": "垂直抬起", "carry": "搬运红块", "align_above": "对准绿块",
    "seat": "缓慢下放", "settle": "确认支撑", "release": "松开夹爪",
    "hold": "撤离后静置",
    "lift_clear": "抬起夹爪", "retreat": "撤离",
    "reseat_approach": "准备重抓", "reseat_descend": "对准重抓位置",
    "reseat_close": "重抓红块", "reseat_lift": "再次抬起",
    "reseat_align": "再次对齐", "reseat_lower": "再次下放",
    "reseat_open": "松开夹爪", "reseat_clear": "向上撤离", "reseat_retreat": "撤离",
}
BG, FG, MUTED, PANEL = "#0f1821", "#f4f6f9", "#acbccd", "#1d2a38"
ORANGE, MINT = "#ffac78", "#66e3c6"


@lru_cache(maxsize=24)
def font(name, size):
    return ImageFont.truetype(name, size)


def read(root, seed):
    run = json.loads((root / "metrics.json").read_text())
    attempt, = [a for a in run["attempts"] if a["seed"] == seed]
    folder = root / f"seed_{seed}"
    frames = json.loads((folder / "index.json").read_text())
    assert frames[-1]["tick"] == attempt["steps"]
    assert abs(frames[-1]["error_mm"] - 1000*attempt["center_error_m"]) < .001
    assert run["config"]["physics_hz"] == 30*run["config"]["substeps"]
    return run, attempt, folder, frames


def render(args):
    pairs = [read(path, args.seed) for path in (args.before, args.after)]
    for key in ("initial_red_position_m", "initial_green_position_m"):
        assert pairs[0][1][key] == pairs[1][1][key]
    for key in ("config", "front_calibration", "urdf_sha256"):
        assert pairs[0][0][key] == pairs[1][0][key]
    last = max(p[1]["steps"] for p in pairs)
    if args.output.exists():
        raise FileExistsError(args.output)
    with av.open(str(args.output), "w", options={"movflags": "+faststart"}) as file:
        stream = file.add_stream("libx264", rate=15)
        stream.width, stream.height, stream.pix_fmt = 1600, 960, "yuv420p"
        stream.options = {"crf": "16", "preset": "fast"}
        for tick in range(0, last + 62, 2):
            canvas = Image.new("RGB", (1600, 960), BG)
            draw = ImageDraw.Draw(canvas)

            def label(x, y, s, size=26, fill=FG, right=False, number=False):
                f = font(args.latin if number else args.font, size)
                draw.text((x, y), s, fill, font=f, anchor="rm" if right else "lm")

            label(44, 55, "STACK", 41, MINT, number=True)
            label(222, 56, "红块叠绿块    /    同场景仿真对比", 31)
            label(1554, 35, f"SAPIEN    /    SEED {args.seed}    /    1x", 23, FG, True, True)
            change = f"前相机标定偏差  ({args.bias:+g}, {-args.bias:+g}) mm" if args.bias else "标准前相机标定"
            label(1554, 72, args.condition or change, 23, MUTED, True)
            for index, (_, result, directory, frames) in enumerate(pairs):
                x, accent = [(40, ORANGE), (815, MINT)][index]
                sample = frames[min(tick//2, len(frames)-1)]
                done = tick >= result["steps"]
                draw.rounded_rectangle((x, 105, x+745, 868), 20, fill=PANEL)
                draw.rounded_rectangle((x+20, 129, x+27, 161), 3, fill=accent)
                label(x+43, 143, [args.left_label, args.right_label][index], 30, accent)
                state = PHASES.get(sample["phase"], "重新对齐")
                if done:
                    state = ("成功" if result["success"] else "失败") + "   /   末帧保持"
                label(x+720, 143, state, 25, FG, True)
                with Image.open(directory / f"{sample['tick']:04d}-side.png") as side:
                    # The same external camera observes both runs and never controls the arm.
                    zoom = side.crop((0, 22, 640, 455)).resize((705, 477), Image.Resampling.LANCZOS)
                    canvas.paste(zoom, (x+20, 182))
                draw.rounded_rectangle((x+32, 194, x+219, 231), 6, fill=BG)
                label(x+45, 211, "回放专用侧视角", 20)
                for pos, view, title in ((20, "front", "前相机"), (255, "wrist", "腕相机")):
                    with Image.open(directory / f"{sample['tick']:04d}-{view}.png") as sensor:
                        if view == "front":
                            sensor = sensor.crop((12, 67, 340, 313))
                        canvas.paste(sensor.resize((224, 168), Image.Resampling.LANCZOS), (x+pos, 681))
                    draw.rectangle((x+pos, 681, x+pos+77, 710), fill=BG)
                    label(x+pos+8, 695, title, 18)
                label(x+500, 709, "中心偏差", 20, MUTED)
                label(x+725, 709, f"{sample['error_mm']:.2f} mm", 24, FG, True, True)
                label(x+500, 764, "红块倾角", 20, MUTED)
                label(x+725, 764, f"{sample['tilt']:.1f}°", 24, FG, True, True)
                label(x+500, 819, "用时", 20, MUTED)
                label(x+725, 819, f"{sample['tick']/30:.2f} s", 24, FG, True, True)
            draw.rounded_rectangle((44, 893, 1556, 899), 3, fill=PANEL)
            draw.rounded_rectangle((44, 893, 44+round(1512*min(1, tick/last)), 899), 3, fill=MINT)
            label(44, 928, "同一初始位置与评分标准。中心偏差和倾角仅供回放分析。", 21, MUTED)
            label(1556, 928, "中心偏差须在 4 mm 内，并连续稳定 15 帧", 21, FG, True)
            video = av.VideoFrame.from_ndarray(np.asarray(canvas), format="rgb24")
            for packet in stream.encode(video):
                file.mux(packet)
        for packet in stream.encode():
            file.mux(packet)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bias", type=float, default=0)
    parser.add_argument("--left-label", default="原策略")
    parser.add_argument("--right-label", default="优化后")
    parser.add_argument("--condition", help="Optional short text describing the replay conditions")
    parser.add_argument("--font", default="/System/Library/Fonts/Supplemental/Arial Unicode.ttf")
    parser.add_argument("--latin", default="/System/Library/Fonts/Supplemental/Arial Bold.ttf")
    render(parser.parse_args())
