# Stack V2 现场速查

**12 月 17 日现场控制台** 只调用 `enable_normalized()`。在同一终端运行 setup、ready 或控制台之前，先将 `STACK_V2_FOLLOWER` 设为当前右臂的电机标定 JSON 绝对路径。旧版控制台若直接传入比例则优先使用。[配置及离线检查](../2026-12-17-lab-scales.md)

12 月 16 日新增[三项现场检查与仿真记录](../robust/index.html)。使用已有实测标定时，在下方 `tracking` 命令末尾加 `--robust`，即可启用胶带定位和双相机目标移动判别。

**只运行右臂 Stack，勾选 Normalized。** 使用课程 Linux 真机环境。策略无需 SAPIEN。先确认现场允许保存数据，允许录像时才加 `--video`。不改官方控制台。整个流程从本项目根目录运行。

用 `tracking --robust` 生成的 Stack 几何配置，在具备双视角刚体跟踪和编码器反馈且未指定 `geometry_recovery` 时，默认开启主动复看、抓取验证、放置支撑确认。运行 `ready` 查看实际开关。显式配置优先，空对象会关闭三项恢复。高度估计依赖实测腕相机标定和 30 mm 方块，使用前核对尺寸及基座。可用 `"auto_base_height": false` 单独关闭高度修正。[测试及限制](../2026-12-16-stack-offsets.md)

## 到场前准备

助教于 12 月 16 日修正了腕相机安装位姿。保留原资源包，在项目根目录运行 `python -m track1.stack_mount --prepare /path/to/new/so101.urdf`。再用 `python -m track1.stack_mount --camera measured.json` 对照实测标定。下文的 `--urdf` 可以省略以选择已准备的模型。已有 setup 记录仍指向原路径，需要重新 setup 才能切换。实测 `wrist_from_tip` 优先，若提示安装侧相反，先核实坐标系和实物。无需另外翻转图像。

1. 带好本项目、解压的课程 V2、课程 so101.urdf、适用于现场的相机 JSON。优先用实验室已经配好的 LeRobot / Feetech 环境。还需要 NumPy、SciPy、PyAV、Pillow、Tk 和 OpenCV。不要临场下载训练集。
2. **缺相机标定就不能启动策略。** 向助教提前确认相机内参、畸变、腕部安装和右臂基座相对于前视相机的位置。见[标定说明](index.html)。有内参和桌面对应点时，可执行下面第一条生成文件。已有现场标定文件可跳过第一条。不要用离线测试生成的合成参数。
3. 将下列路径改成实验室机器上的实际文件。配置只需在那台电脑上做一次。修改相机参数后重新执行 ready。

```bash
PYTHONPATH=. python worklog/stack-v2/fit_camera.py measurements.json camera.json
python stack_lab.py setup /path/to/robot_console /path/to/camera.json --urdf /path/to/so101.urdf
python stack_lab.py ready --video
```

setup 和 ready 不连接硬件。显示 Missing 时先处理依赖。预检能查策略加载、配置、编码器和剩余空间，不能验证物理标定、相机方向和端口。录像测试机不支持 libx264 时可去掉 --video，仅记数值。

## 使用新跟踪策略

先用现场标定。实测的相机文件已有正确的前相机参数、`wrist_K` 和 `wrist_from_tip` 时，可以用下列命令生成副本并保留原文件。副本启用 `cross_view` 和 `rigid_tracking`。前者用两次高位腕相机观测微调本次前相机投影，后者在夹爪坐标系跟踪红块。仿真的自动移臂复看在实机关闭。

```bash
python stack_lab.py tracking measured.json camera-tracked.json
python stack_lab.py setup /path/to/robot_console camera-tracked.json --urdf /path/to/so101.urdf
python stack_lab.py ready --video
```

如果助教确认前相机与课程录像同机位，也可用下面的命令生成一份候选配置。输入原始 640×480 前视 RGB 和有实测腕部参数的 JSON。命令会使用课程录像拟合的前相机参数，**不会保留原 JSON 的前相机参数**。桌面胶带匹配只做粗筛，生成后还要用独立桌面点核对位置。

```bash
python -m track1.real_front stack front.png camera-prior.json \
    --base measured.json --cross-view --rigid-tracking
python stack_lab.py setup /path/to/robot_console camera-prior.json --urdf /path/to/so101.urdf
python stack_lab.py ready --video
```

检查 `Stack settings` 输出中两项均为 True。缺少实测腕部安装位姿时不要用仿真参数或单位矩阵填充。保留原始已核验配置，先解决标定。控制台的 Normalized 负责关节单位换算，关节零位和桌面高度还需要单独核对。

## 到场开跑

```bash
python stack_lab.py start --video
```

- 启动只打开官方界面，不自动发运动指令。另开浏览器，粘贴终端输出的 Live 文件地址。每秒刷新，显示最近阶段、夹爪开度、位置估计、推理耗时及丢帧。请以官方界面为准。
- 选 **Stack → Normalized**。和助教核对右臂串口与校准 ID、前视和右腕画面、工作区及急停。按现场流程 Reset，再点 **Check readiness**。检查只验证第一步，不代表整段可行。画面、方向、夹爪开度或初始位置不对就停下排查。
- 通过 `stack_lab.py` 启动后，检查阶段会在终端显示 `Predicted tip XYZ` 和红绿方块 XY，单位为毫米，坐标原点为右臂基座。指尖指 URDF 的 gripper_frame。若画面中夹爪悬空而模型报指尖在桌面以下，或预测物体位置与实测不符，先请助教核对零位、模型和基座高度。警告只提示，不会替你拦截控制台按钮。
- 若提示 `No Stack pickup plan`，先看红块是否被手指挡住、绿块轮廓是否完整，再查图像曝光、画面边缘畸变和相机标定。只在允许重置的情况下请现场人员重新布置，避免在看不清方块时反复运行。
- 确认后点 **Run policy**。只给 Stack Run 建实验目录，Check 不计次。异常时按官方 Esc 或 Emergency Stop 停止新指令并联系助教。策略完成后保持目标，官方控制台最长运行 45 秒。
- 终端出现 Stack saved 后再核对结果。另开终端执行以下命令，把 episode_实际目录名换成 list 显示的完整名称。未标注默认为 unreviewed。人工结果可选 pass、fail、skip，最后一个参数可写原因。

```bash
python stack_lab.py list
python stack_lab.py mark episode_实际目录名 fail "搬运时滑落"
python stack_lab.py verify
```

## 离场前留两分钟

正常关闭控制台并等终端退出。verify 会逐帧解码已录视频，核对两路时间戳、状态条数和未完成目录。查看 dropped 和 status。编码失败时保留数值记录。根据课程许可，复制整个 **runs/stack-lab/** 至指定存储，不要推送到 GitHub。

| 文件 | 内容 |
|---|---|
| official/ | V2 原始会话日志，含端口、标定 ID 和发送指令 |
| live.html / summary.csv | 本地监视页和人工标记汇总 |
| episode_*/front.mp4、wrist.mp4 | 开启录像时保存的策略输入画面，非独立相机原始采集流 |
| states.csv / actions.csv | 关节实测及策略原始目标，前五项为归一化单位，末项为夹爪百分比 |
| perception.csv | 本次观测索引、时间、阶段、最近的抓取及目标 XY（米）、主点修正、视频毫秒时间戳 |
| events.jsonl | 官方事件及策略快照，实际下发看 command_sent，不要把 actions.csv 当作已执行动作 |
| calibration.json / config.json / result.json | 标定、运行参数、最终阶段和人工结论 |

时间戳取策略接收观测时刻，不是硬件曝光时间。视频队列满时两路成对跳帧，保留状态。画框是原始图像的颜色区域，视觉复检是重抓前的估计，最终成败以人工观察为准。
