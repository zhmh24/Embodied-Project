# 实验索引

当前版本与现场入口见 [项目首页](../README.md)。旧成绩请连同日期、控制接口、种子和结束条件一起引用。

| 要查的内容 | 入口 |
|---|---|
| Sort 双机对中误差与定点补采 | [240 对回放](2026-12-18-sort-centering.md) · [现场操作卡](../stack_field_kit/tasks/LIFT_SORT.md) |
| Stack 三种控制器，同场景对比 | [配置和结果](2026-12-16-stack-modes.md) · [逐场数据](robust/stack-modes.csv) |
| Stack 远端抓取修正 | [修改前后](2026-12-16-stack-reach.md) |
| V2 标定与鲁棒性 | [三任务](2026-12-16-robust.md) · [相机位姿](2026-12-16-camera.md) |
| 旧版实验表格 | [历史 CSV](results/) |
| 当前提案 | [三方块中心对称](../track1/symmetry/) |
| 备选任务 | [双臂 Swap](2026-12-15-swap-v2.md) |

## 历史页面与复现资料

**[Stack V2 三种策略对比与配置](2026-12-16-stack-modes.md)** · [配对结果](robust/stack-modes.csv)

**[12 月 16 日三项同条件测试与实机限制](2026-12-16-camera.md)** · [腕相机安装对照](stack-rigid/wrist.html) · [三项仿真数据](stack-rigid/tasks.csv)

**[Stack 几何法对照实验 · 逐局结果和视频](stack-rigid/results.html)** · [Reproduce the recorded-view tests](stack-rigid/README.md) · [Full withdrawal and camera perturbations](2026-12-15-stack-stability.md)

**[Swap V2](2026-12-15-swap-v2.md)** | Paired simulation trials, console checks and hardware handoff

**[Sequential dual-arm Swap](2026-12-15-swap.md)** | Simulation results, MP4 replay commands and hardware assumptions

**[Stack V2 现场速查 · 启动、双路录像、检查与标注](stack-v2/quickstart.md)** · [Recording tests](2026-12-14-stack-record.md)

[December 14 Stack V2 normalized policy](../stack_v2_policy.py) · [Console setup](stack-v2/index.html) · [Offline tests](2026-12-14-stack-v2.md)

[December 13 Stack geometry results](stack-calibration/results.html) · [Reproduction and validation](stack-calibration/README.md) · [Real demonstration replay](stack-calibration/real-data.md)

Lift, Stack and Sort are implemented. See the [course guide](../track1_guide.html) and the simulation results for [Lift](../docs/history/track1_plan.html), [Stack](../docs/history/stack_progress.html) and [Sort](../docs/history/sort_progress.html).

The [December 5 verification log](2026-12-05.md) records a rerun of all six baselines and the course data audit.
