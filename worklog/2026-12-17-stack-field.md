# 2026-12-17 Stack 现场标定和回放

基于 d4434c8，限右臂、Normalized、Stack 几何路线。默认策略沿用旧配置。仓库不收录个人路径、相机原图、示教、设备标定 JSON、测试日志或模型权重。

## 先检查能不能起步

12 月 16 日的 9 条 Stack 记录和 V2 的固定 home 在直接换算、编码器中点修正、旧视觉候选下都没有通过 policy_v2.check_start。现场缺少独立三维基准。不要根据“让检查通过”这个目标改零位。实测起姿低于门槛时先请助教确认允许的起姿和净空。不要用独立 Stack 入口、offline 配置或环境变量绕过统一入口。

## 设备标定

以下均为离线命令。选择与工作台一致的相机原图、右臂标定、带修正版腕相机的 SO-101 模型。需要 NumPy、SciPy 和 OpenCV。每次选择一个新输出路径。末端坐标指 gripper_frame_link 在 base_link 下的位置。确认基座相对桌面和标记点的几何关系后再计算。

```text
python -m track1.field_setup forms --right-cal right.json --out readings
python -m track1.field_setup propose --camera lens.json --image raw.png --out trial.json
python -m track1.field_setup zeros --right-cal right.json --urdf so101.urdf --measurements readings/poses.json --jaw-map readings/jaw.json --out right-map.json
python -m track1.field_setup station --camera lens.json --image raw.png --right-cal right.json --measurements readings/survey.json --out station.json
```

- forms 只填设备标识，空白项需实测。使用同一个文件名和同一份 right.json。变更编码器标定或 URDF 后重新拟合。
- poses.json 的 joint_sign 填已独立确认的五个 ±1。normalized5 为实际静止读数，依次为肩旋转、肩抬升、肘、腕俯仰、腕滚转。point_tip_mm 是相对夹爪参考系的离轴标记，point_base_mm 是独立测得的同一点在基座系中的三维位置。至少 6 姿态拟合，3 个不同姿态检验。每组覆盖多个关节和滚转角。拒绝重复姿态、退化、越限、工具点过低、拟合或验证最大误差超过 3 mm、验证中位超过 2 mm。代码检查工具点正高度，整臂净空仍需独立检查。
- jaw.json 提供独立测量的 gripper_percent、gripper_rad 两组端点，以及中间点 check_percent_rad=[百分比,弧度]。不提供 --jaw-map 时只输出诊断结果，不可作为完整的 right-map。零位换算使用 model_rad = radians((native_deg - joint_zero_deg) * joint_sign)。
- lens.json 保留当前机位实测 front_K、front_dist[5]、wrist_K 和正确的腕外参来源。输入未经去畸变的 640×480 图。propose 只使用中央胶带内框和线段，输出带 offline_only 标记的候选。默认右臂坐标下内框 x 为 0.150 至 0.314 m，y 为 0.101 至 0.257 m。图像方向或桌面布局变化时需重新测量。不要把 trial.json 改名作实机配置。
- survey.json 的 check 每行是 [基座 x 米, y 米, z 米, 原图 u 像素, v 像素]。至少 4 个独立于胶带拟合的点，跨工作区、两个高度和右臂工作面。XY 两方向各覆盖至少 70 mm，至少有一点高于或等于 25 mm。求交后的 XY 误差最大 3 mm，中位 2 mm。empty_pct 和 carry_pct 分别填多次空夹、带块搬运的稳定实测中位数，每种至少两次，建议三次以上。close_target_pct、open_target_pct 为独立验证的控制目标。
- station 输出给已有 V2 流程。审核测量、手眼、基座、起姿和全臂净空后，使用 v2_lab.py setup 和 ready 作无动作检查。setup 会更新本地设备配置，先保留原文件。使用对应控制台的脚本目录，若现场 runner 版本不同，先离线检查输入、限幅、复位姿态与时钟。

```text
python v2_lab.py setup --tasks stack --stack-robust --console robot_console --urdf so101.urdf --camera station.json --right-cal right.json --right-map right-map.json
python v2_lab.py ready
```

## 选项、证据和回归

- 只有含 stack_field 的校准才选择 FieldStack。颜色扩展仅限前视图，腕视图沿用原识别。现场标定不使用 recorded_view 或固定毫米补偿。局部胶带检查失败时，重新求解只接受相对于当前先验工作区偏移至多 25 mm、朝向变化至多 6° 的候选，并重过线段检验。
- fresh_frames 要求最近两个关节变化量都在 0.004 rad 以内，两路均在停稳后刷新。等待超过 9 个回调后停止，维持夹爪指令。CRC32 只用于去重，无法证明同步。低纹理、静止无噪声的仿真画面会被保守拒绝。
- high_support_check、high_rescan 和 prefer_survey 仅用于离线实验。高位先换视角可以消除部分初始遮挡。再检查、闭爪、抓稳、支撑和松爪仍走原判定。真实校准显式拒绝这些动作。高位轨迹只查了工具点和关节限位，缺整臂、线缆及相邻臂验证。
- 离线首步回放在现场 9 组中由 0 组变为 9 组，共享 23 组中由 8 组变为 23 组。录制配置参与调试，真实完整任务成功率未知。两次带块、两次空抓窗口只验证了夹爪判据。原配置 73 个仿真用例逐局结果一致，均为 69 次成功。未将设备记录写入仓库。
- 设置 TRACK1_V2_CONSOLE 指向带 scripts 的控制台目录，TRACK1_TEST_URDF 指向带 STL 的模型，TRACK1_CORRECTED_URDF 指向修正版。执行以下测试。

```text
python -m unittest discover -s tests -v
python -m unittest worklog.robust.check_selfcal worklog.robust.check_recovery -v
```
