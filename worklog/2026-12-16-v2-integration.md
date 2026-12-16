# 2026-12-16 · Normalized V2 四任务接入

[现场手册](../workflow/index.html) · [逐轮 CSV](../workflow/results.csv) · [本地四任务视频及轨迹](../runs/ta-four-100/index.html)

基于 e3125b0 的未提交工作区。保留队友的原始仿真模型和独立策略入口。仅本地离线验证。没有采集真机动作，没有硬件成绩。环境为 Windows、Python 3.12.10、[离线依赖](../requirements-v2-demo.txt)，原始 V2 来源见 [12 月 15 日记录](2026-12-15-v2-workflow.md)。当前环境无 LeRobot、pyserial 或现场机位文件。

## 文件和约定

- 原 URDF SHA-256 为 5c9544efb6ebb38f65301635e6a96d7e8e1233447d29254be511150b85eb8415。助教新文件 5a33a31f925c729af42ae772696862b54c51c639b220f45c0e9baed049f4cd38 放在忽略目录 runs/ta-v2/，旁边复制原 assets 文件夹。仅 gripper_camera_joint 的 origin 一行不同，Y 从 −38.3 mm 到 +38.3 mm，Z 为 −68 mm，yaw 从 1.5707968 到 −1.570795853590 rad。部署默认使用所指定 URDF 推导的光学外参。实测覆盖见 [v2_rig](../track1/v2_rig.py)。
- [统一入口](../policy_v2.py) 使用助教原始 PolicyFileAdapter，输入仅 RGB、任务和关节反馈。Stack 显式选用抓取与放置反馈，关闭旧 cross_view，异步与外轮廓开关另测。Swap 对每侧独立应用零偏、方向、有效行程、夹持带和腕图参数。台面坐标以右基座为原点。双臂输入与输出均先左后右，前五轴归一化，最后一维为夹爪百分比。无训练、无 checkpoint。
- [v2_lab](../v2_lab.py) 将普通配置与独立 Swap 配置分开。保留官方 sort 的原始事件，记录器在单独 Swap 场次标明任务和实际传输提示。对齐清单将 Swap 独立汇总。若未获授权，只做离线演示。Flow 保留原仿真和静态采图。
- [测试](../tests/test_v2_tasks.py) 使用临时合成数据检查投影、标定覆盖、双臂方向、拒绝混用、独立预检及单次双臂观测到三路视频、动作和对齐日志。示例标定均非实机测量。

## 复现

在根目录运行。重新跑时更换已有输出目录名。通过官方归一化控制器及限幅进入仿真，使用标准 SAPIEN HOME、合成编码器和虚拟夹爪映射。每次最多 1350 步，以末态判据打分，策略提前结束时保持最后目标继续仿真。传感器与控制结果按轮保存在 offline-only.json、trajectory.json、result.json。104 号另有 [Stack 反馈](../runs/ta-check-104/stack/104/feedback.json) 与 [Swap 搬运诊断](../runs/ta-check-104/swap/104/transfers.json)。新增诊断导出前完成的 100–103 轮只有通用轨迹。

```powershell
$py='.venv/Scripts/python.exe'
$env:PYTHONPATH='.'
$env:PYTHONUTF8='1'
$env:TRACK1_TEST_URDF=(Resolve-Path runs/ta-v2/so101.urdf).Path
$env:STACK_V2_URDF=$env:TRACK1_TEST_URDF
$env:STACK_V2_CONSOLE=(Resolve-Path runs/course-v2).Path
& $py -B workflow/check.py
& $py -B v2_lab.py demo --tasks swap stack lift sort --urdf runs/ta-v2/so101.urdf --visual-feedback --placement-feedback --seeds 100 --out runs/ta-four-100
& $py -B v2_lab.py evaluate --tasks swap stack --urdf runs/ta-v2/so101.urdf --visual-feedback --placement-feedback --seeds 101 102 103 --no-video --out runs/ta-stress-101
& $py -B v2_lab.py evaluate --tasks stack swap --urdf runs/ta-v2/so101.urdf --visual-feedback --placement-feedback --seeds 104 --no-video --out runs/ta-check-104
& $py -B -m unittest discover -s tests -q
& $py -B worklog/stack-feedback/check.py
& $py -B worklog/stack-feedback/place_checks.py
& $py -B workflow/build_kit.py --out runs/so101-kit.zip
```

12 次标准仿真均成功，Lift 和 Sort 各 1 次，Stack 和 Swap 各 5 次，控制台限幅步数均为 0。Swap 104 两个末态误差约 2.39 和 3.51 mm，已停放、无双臂接触。Swap 估计 37.00–37.28 秒，不含真实相机和通信，并未测试现场复位姿态或重新统计旧版 340 个扰动场景。策略测试 33 项、抓取反馈 9 项和放置 8 项通过。独立解压包校验 204 项文件，复跑 5 项新测试和 191 帧 Lift 录像回放。录像虚拟夹爪闭合后未得到夹持反馈，不计入仿真或硬件成绩。Chrome 在 390 和 1280 像素宽度核对手册，无横向溢出，24 个链接均可访问。

本地课程专用包 runs/so101-kit.zip 包含源代码、模板、手册、离线合集、课程模型和控制台，无现场标定和个人日志。SHA-256 为 460c5be26e3fb4b73981957eff42272f1fef6ccdd397c9c9fd03b8b87b327bdf。请勿公开发布。下一步在获准机位核对每侧 ID 与独立姿态、投影残差、载荷与夹持开度、工作空间和实际时限。

## 12 月 16 日合并复核

合并本地 `587851f` 与上游 `c4e7c65` 时复测。Stack 的 geometry、feedback、fusion 共用右臂零点与关节方向转换。新增测试使用非零偏置和反向关节，检查归一化目标及几何后端的编码器量化。现场工具包和演示脚本已去除对上游退役任务的依赖。三方块中心对称仍为离线原型。

在同一 Windows 环境（Python 3.12.10）按上文运行测试，34 项单元测试、9 项抓取与 8 项放置检查通过。下列种子 100 回归沿用上面的修正 URDF 和标准仿真判分，从仿真 HOME 开始，每轮 1350 步，使用 RGB 和关节状态。Lift、Stack、Sort、Swap 各成功 1/1，均无控制台限幅。合成对称任务检查通过。未连接硬件，本机未安装 lerobot、pyserial，需在现场运行 `workflow/check.py --lab` 并完成标定核验。

```powershell
& $py -B -m track1.symmetry.check
& $py -B v2_lab.py evaluate --tasks lift stack sort swap --urdf runs/ta-v2/so101.urdf --visual-feedback --placement-feedback --seeds 100 --no-video --out runs/merge-c4e7c65
& $py -B workflow/check.py
& $py -B workflow/build_kit.py --out runs/merge-c4e7c65/so101-kit.zip
```

本地产物为 `runs/merge-c4e7c65/metrics.json` 和通过完整性检查的 158 文件现场包。复跑请换用空目录。
