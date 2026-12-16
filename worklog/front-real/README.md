# 真机前视相机 · 现场核验

本目录提供真机示范的机位估计和复现脚本。课程参考内参、胶带位置和零高度桌面都是假设。摄像头或基座挪动后，必须重新核验。图像左右和机械臂左右相反是这个机位的正常投影，保持原始 RGB，不要水平翻转。

## 进场前

在项目根目录运行。按任务准备一张原始前视彩色图，640×480，保留分界线，机械臂在起始位置。只在现场允许时保存图像。可先用老师的数据检查管线，实机请换成现场图片。

```bash
python -m track1.real_front lift lift.png lift-prior.json
python -m track1.real_front sort sort.png sort-prior.json
python -m track1.real_front stack stack.png stack-prior.json --base wrist-calibration.json
```

命令会用桌面胶带自动在两个 Sort 机位之间选择。Stack 要求已有实测 wrist_K，保留腕部标定，替换前视参数。程序不会覆盖已存在的文件。优先保留有独立验证的实测标定。若实测机位与示范不一致，不应强用这些参数。

## 进场后

用 [Lift 和 Sort 速查](../lift-sort-v2/quickstart.md) 的 samples.json 格式准备至少四个实测方块中心。右臂基座为原点，单位毫米。前三个点覆盖工作区，最后一点用于复核。例如 Sort 用两张图，每张红绿各一个。校正时使用配置对应的现场原图。

```bash
python -m track1.xy_calibration sort-prior.json samples.json sort-checked.json
export SORT_V2_CALIBRATION="$PWD/sort-checked.json"
```

Lift 对应 LIFT_V2_CALIBRATION，另需右臂的 LIFT_V2_FOLLOWER。Stack 按 [Stack 速查](../stack-v2/quickstart.md) 将复核后的文件交给 setup。命令拒绝写出时请排查机位、反光、基座位置和实测点。2 mm 是参考点筛查阈值，不能证明真实夹取精度。使用带 recorded_view 的配置时，V2 首帧会复核当前画面，机位不匹配会停止，避免自动套用另一机位的残差补偿。

仿真渲染的是去畸变后的前视图，未复刻原始镜头的边缘黑区、文字、光照、机械臂起始姿态、摩擦和腕部相机。真实数据的首步可行率与真机任务成功率需分开报告。

## Stack 双相机补偿

仿真选择 --front-rgb --front-profile stack 时默认启用腕部补偿。复现原版时显式加 --no-cross-view。真实 V2 默认关闭。核实腕部内参 wrist_K 和末端到腕部相机的变换 wrist_from_tip 后，可以生成开启补偿的候选配置。

```bash
python -m track1.real_front stack stack.png stack-dual.json --base wrist-calibration.json --cross-view
```

继续按上面的流程做前视标定复核。需要腕部连续两次位置估计一致才会补偿。若腕部图像方向或外参不符，请使用关闭补偿的配置。现场不能直接套用录像回放的模拟编码器参数和占位腕部内参。
