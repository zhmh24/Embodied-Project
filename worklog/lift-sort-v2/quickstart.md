# Lift / Sort · V2 现场速查

**12 月 17 日现场控制台** 只调用 `enable_normalized()`。Sort 需在启动前指定 `SORT_V2_LEFT_FOLLOWER` 和 `SORT_V2_RIGHT_FOLLOWER`，分别指向当前左、右臂的电机标定文件。Lift 沿用 `LIFT_V2_FOLLOWER`。旧版控制台若直接传入 Sort 比例则优先使用。[配置及离线检查](../2026-12-17-lab-scales.md)

12 月 16 日新增[三项现场检查与仿真记录](../robust/index.html)。需要首帧胶带标定和抓前复查时按该页开启 `--robust`。原配置可以保留。

从仓库根目录启动，使用课程环境。先让助教确认机械臂、端口、相机方向、工作区和急停。只在允许保存图像时开启首帧记录。离线测试无需连接设备。

```bash
export CONSOLE=/path/to/robot_console
export PYTHONPATH="$PWD:$CONSOLE/scripts:$PYTHONPATH"
export TRACK1_V2_URDF=/path/to/so101.urdf
python worklog/lift-sort-v2/check.py
```

替换下列路径。每个任务使用对应的实测相机 JSON，格式沿用 Stack 的 front_K、front_from_base 和可选 front_dist。外参把右臂基座坐标变换到相机，长度单位为米。只有镜头、裁剪和基座关系不变时才能共用。没有外参时先按 [Stack 标定](../stack-v2/quickstart.md) 拟合。双臂假定同向且左臂基座在右臂基座的 +Y 358 mm，目标中心 X 为 232 mm，请现场核实。

```bash
export LIFT_V2_CALIBRATION=/path/to/lift-camera.json
export SORT_V2_CALIBRATION=/path/to/sort-camera.json
export LIFT_V2_FOLLOWER=/path/to/right-follower.json
python "$CONSOLE/scripts/robot_console.py" "$PWD/lift_sort_v2_policy.py" --normalized
```

Lift 使用与控制台右臂 ID 对应的 LeRobot 电机标定文件，内含各电机 range_min 和 range_max。Sort 从控制台取两套比例。只跑 Sort 可省略两个 LIFT 变量。选择对应任务，确认 Normalized、端口和前视及腕部画面，按现场要求 Reset、Check readiness、Run。Check readiness 只检查首步。异常中止后按现场流程处理持物和复位，不直接重跑。结束时仍保持目标，Lift 不会主动放下。

## 快速修正固定偏移

1. 在机械臂静止且现场允许摆放时，用已知的方块中心位置覆盖工作区。若允许保存图像，在启动控制台之前执行 `export TRACK1_V2_SNAPSHOTS="$PWD/runs/reference"`。每次 Check readiness 首帧都会保存，文件名见终端。Sort 可摆两次、每次红绿各一个。Lift 用四次红块。核对每张图片和记录的对应关系。
2. 在图片目录写 samples.json。每行数组依次是相对文件名、颜色、实际中心 X 和 Y，单位毫米，原点在右臂基座，+X 朝桌内，+Y 朝左。以下数值仅为格式示例，必须换成实测值。

```json
[["a.png","red",200,140],["a.png","green",260,210],
 ["b.png","red",260,140],["b.png","green",200,210]]
```

3. 关闭控制台后在同一终端执行。Lift 替换对应环境变量和文件名。前几项估计中位偏移，最后一项独立检查。输出是新文件，原标定保留。

```bash
python -m track1.xy_calibration "$SORT_V2_CALIBRATION" runs/reference/samples.json runs/sort-fixed.json &&
export SORT_V2_CALIBRATION="$PWD/runs/sort-fixed.json"
unset TRACK1_V2_SNAPSHOTS
python "$CONSOLE/scripts/robot_console.py" "$PWD/lift_sort_v2_policy.py" --normalized
```

任一残差超过 2 mm 或总修正超过 10 mm 时工具拒绝输出。检查坐标系、相机朝向、畸变和旋转，重新拟合外参。这个门槛是工程筛查，不保证抓取。若位置准却夹空、滑落或松不开，查看夹爪反馈。相机 JSON 可按实测填写 left_jaw 和 right_jaw，各为闭合指令、持物读数、张开指令三个百分比。只在同一夹爪的实测支持下修改。

建议前 5 分钟核对设备及首帧，5–10 分钟测偏移，10–15 分钟 Lift，15–25 分钟 Sort，最后 5 分钟复测并保留记录。与 Stack 共用时优先完成共用标定，按团队评分安排分配剩余时间。
