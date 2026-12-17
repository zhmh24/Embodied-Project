"""Generate a file:// compatible offline report next to the experiment."""
from html import escape
import json


def gallery(root):
    result = json.loads((root/"simulation/metrics.json").read_text(encoding="utf8"))
    recording = json.loads((root/"recording/metrics.json").read_text(encoding="utf8"))
    def player(path):
        if not (root/path).is_file():
            return ""
        return f'<video controls muted playsinline preload="metadata" src="{path}"></video>'
    sections = []
    clips = []
    for task,score in result["summary"].items():
        rows = [r for r in result["attempts"] if r["task"]==task]
        if not rows:
            continue
        movie = player(f'simulation/{task}/{rows[0]["seed"]}/demo.mp4')
        if movie:
            clips.append(root/f'simulation/{task}/{rows[0]["seed"]}/demo.mp4')
        lines = []
        for row in rows:
            prefix = f'simulation/{task}/{row["seed"]}'
            outcome = "通过" if row["success"] else "失败"
            fit = row.get("table_fit")
            status = ("关闭" if fit is None else "拒绝" if fit.get("rejected") else
                      "已修正" if fit["applied"] else "沿用标定")
            lines.append(f'<tr><td><a href="{prefix}/result.json">{row["seed"]}</a></td>'
                         f'<td>{outcome}</td><td>{status}</td><td>{row.get("first_success_step") or "—"}</td>'
                         f'<td>{row["limited_steps"]}</td><td>{escape(row["reason"])}</td>'
                         f'<td><a href="{prefix}/trajectory.json">轨迹</a></td></tr>')
        sections.append(f'<h2>{task.title()} · {score["success"]}/{score["total"]}</h2>{movie}'
                        '<table><tr><th>起点</th><th>末态</th><th>桌面配准</th><th>首次达标步</th><th>限幅步</th>'
                        '<th>策略结束原因</th><th>输入与输出</th></tr>'+"".join(lines)+'</table>')
    link = ""
    if len(clips)>1:
        from track1.v2_video import montage
        montage(clips,root/"overview.mp4")
        link = '<a href="overview.mp4">播放仿真合集</a>'
    (root/"index.html").write_text(f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>V2 · 离线实验</title>
<style>body{{max-width:960px;margin:4% auto;padding:0 4%;background:#112333;color:#f5f8fb;font:16px/1.65 system-ui}}
video,table{{width:100%}}table{{font-size:14px;text-align:left}}td,th{{padding:6px;border-bottom:1px solid #48627b;overflow-wrap:anywhere}}
a,h2{{color:#70e9c2}}h2{{margin-top:2em}}section{{overflow:auto}}</style>
<h1>SO-101 / V2 归一化策略 · 离线实验</h1>{link}
<p>使用官方策略加载器和指令限幅。标准仿真初始姿态、虚拟编码器、虚拟夹爪标定。
前相机外参扰动 {result["front_offset_mm"]} mm，auto_table {result.get("auto_table",False)}，课程机位 {result.get("course_view",False)}，Stack cross_view {result.get("cross_view", False)}，反馈配置 {escape(str(result.get("feedback", {})))}。
每项展示第一个起点。按 30 Hz 模拟 {result["seconds"]} 秒，视频跳过重复保持动作，末帧展示最终判定。
仿真时间不含实际设备延迟。<a href="simulation/metrics.json">全部结果</a></p>
<section>{"".join(sections)}</section>
<h2>Lift · 课程录像回放</h2>{player("recording/replay.mp4")}
<p>双路实拍共 {recording["frames"]} 步。输入画面固定，虚拟关节跟随预测。停止原因
{escape(recording["reason"])}。此项不计真机成功率。<a href="recording/metrics.json">录像指标</a></p></html>""",encoding="utf8")
    print("Report:",(root/"index.html").resolve().as_uri())
