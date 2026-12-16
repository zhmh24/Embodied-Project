"""Render the team's existing benchmarks and custom tasks without any robot connection."""
import argparse
from pathlib import Path
import subprocess
import sys
import json
from fractions import Fraction

ROOT = Path(__file__).resolve().parent
JOBS = {}
for task in ("lift", "stack", "sort"):
    for mode in ("rgb", "script"):
        extra = " --front-rgb" if mode == "rgb" else ""
        JOBS[f"{task}-{mode}"] = f"evaluate_{task} --seeds 100 --render-seeds 100" + extra
JOBS.update({
    "spell": "spell.evaluate --mode infer --seeds 1000 --render-seeds 1000",
    "arithmetic": "arithmetic.evaluate --methods planned --seeds 0 --render",
    "placement": "arithmetic.session --layout side --seeds 0 --render",
    "access": "arithmetic.session --method access --layout loose --output digital --probes 40 --seeds 1020 --render --audit",
    "digits": "arithmetic.session --method digits --layout loose --probes 40 --seeds 2024 --schedule worklog/2026-12-15-digit-seeds.csv --render --audit",
    "flow": "arithmetic.session --method flow --layout loose --probes 40 --seeds 3286 --schedule worklog/2026-12-15-unseen-seeds.csv --render --audit",
    "flow-3245": "arithmetic.session --method flow --layout loose --probes 40 --seeds 3245 --schedule worklog/2026-12-15-unseen-seeds.csv --render --audit",
})


def compact(folder):
    """Uniformly sample this local replay, including the last outcome frame."""
    import av
    target = folder/"overview-30s.mp4"
    if target.exists():
        raise FileExistsError(target)
    episode = json.loads((folder/"metrics.json").read_text(encoding="utf-8"))["episodes"][0]
    with av.open(str(folder/"replay/sequence.mp4")) as source:
        track = source.streams.video[0]
        count = min(track.frames,600)
        if count < 2:
            raise ValueError("Empty replay")
        indices = {round(i*(track.frames-1)/(count-1)) for i in range(count)}
        with av.open(str(target),"w",options={"movflags":"+faststart"}) as out:
            output = out.add_stream("libx264", rate=20)
            output.width, output.height = track.width,track.height
            output.pix_fmt = "yuv420p"
            output.options = {"crf":"18","preset":"veryfast"}
            n = 0
            for i,frame in enumerate(source.decode(video=0)):
                if i in indices:
                    frame.pts,frame.time_base,frame.pict_type = n,Fraction(1,20),0
                    for packet in output.encode(frame):
                        out.mux(packet)
                    n += 1
            for packet in output.encode():
                out.mux(packet)
        if n!=count:
            raise ValueError("Incomplete source replay")
    print(target,episode["status"],episode["correct"],"/",episode["total"],flush=True)


def run(module, *args):
    subprocess.run([sys.executable, "-B", "-m", "track1."+module, *args], cwd=ROOT, check=True)


def gallery(root):
    """Collect successfully rendered examples, including failed task attempts."""
    from html import escape
    rows = []
    for key in JOBS:
        folder = root/key
        metrics = folder/"metrics.json"
        if not metrics.is_file():
            continue
        data = json.loads(metrics.read_text(encoding="utf8"))
        if "episodes" in data:
            episode = data["episodes"][0]
            score = f'{episode["correct"]}/{episode["total"]} 题'
            seed = episode["seed"]
        else:
            score = f'{data["success_count"]}/{data["attempt_count"]} 次'
            seed = data["attempts"][0]["seed"]
        links = []
        for name,label in (("overview-30s.mp4","加速概览"),("replay/sequence.mp4","完整录像"),
                           ("replay/sequence.gif","动画"),(f"seed_{int(seed)}/attempt.gif","动画"),
                           ("metrics.json","数据")):
            if (folder/name).is_file():
                links.append(f'<a href="{key}/{name}">{label}</a>')
        rows.append(f'<tr><td>{key}</td><td>{int(seed)}</td><td>{escape(score)}</td>'
                    f'<td>{"　".join(links)}</td></tr>')
    path = root/"index.html"
    path.write_text("""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>团队演示 · SO-101</title>
<style>body{max-width:900px;margin:4% auto;padding:0 4%;color:#172e32;background:#f3f5f2;
font:16px/1.7 system-ui}table{width:100%;text-align:left;border-collapse:collapse;background:white}
th,td{padding:12px;border-bottom:1px solid #d5deda}a{color:#075e55}section{overflow:auto}
td:first-child{font-weight:700}th{color:white;background:#134341}</style>
<h1>SO-101 · 团队演示</h1><p>全部为仿真。script 读取仿真真值，rgb 使用相机与关节状态。
拼字与算术按各自任务规则计分。单个起点用于演示行为，无法估计总体成功率。</p>
<section><table><tr><th>示例</th><th>起点</th><th>本轮结果</th><th>查看</th></tr>"""
                    + "".join(rows) + "</table></section></html>",encoding="utf8")
    print("Team demos:",path.resolve().as_uri())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", choices=JOBS, nargs="+", default=list(JOBS))
    args = parser.parse_args()
    index = args.out/"index.html"
    if index.exists() and "<title>团队演示 · SO-101</title>" not in index.read_text(encoding="utf8"):
        parser.error("Choose a new output directory for the team demos")
    for key in args.only:
        dest = args.out.resolve() / key
        if dest.exists():
            raise FileExistsError(f"Choose a new directory for {dest}")
        print("Rendering", key, flush=True)
        run(*JOBS[key].split(), "--out", dest)
        if (dest/"replay/sequence.mp4").is_file():
            compact(dest)
    gallery(args.out)


if __name__ == "__main__":
    main()
