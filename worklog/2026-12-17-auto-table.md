# 2026-12-17 · 前相机漂移下的四任务配对实验

[现场流程](../workflow/index.html#table) · [成功率 PNG](../workflow/auto-table.png) · [逐次结果 CSV](../workflow/auto-table.csv)

基于 wyx 分支 f05ee94 与未提交的相机复核、统一配准和对照脚本。Windows，Python 3.12.10，SAPIEN 3.0.3，OpenCV 4.13.0，NumPy 2.5.5，SciPy 1.17.0。仅做离线实验。使用本地课程 V2 和修正腕相机 URDF，SHA-256 分别以 e67445e5（policy_adapter.py）和 5a33a31f 开头，完整校验值在每批 protocol.json。无训练数据和学习权重。策略输入为 RGB、提示、关节读数与标定。仿真物体位置只用于检查配对和计分。

## 配对结果

种子 183100–183119，20 个起点 × 4 项任务 × 3 种方法，共 240 次。按 old、refit、auto 顺序，Lift 分别成功 4、17、19 次，Stack 0、11、13 次，Sort 3、19、19 次，Swap 0、20、20 次。合计分别为 7/80、67/80、71/80。配准组 71 轮采用修正，9 轮沿用原值，没有首帧配准拒绝。采用修正的次数与任务成功数相同只是巧合。

配准相对重新标定有 5 次转为成功、1 次转为失败。Sort 183112 的 auto 回合绿块未放入左区。Stack 仍有 7 次失败，需另查抓取和放置阶段。每个任务只有 20 个种子，不能由本次结果推断所有机位都会改善。该实验不覆盖真实夹爪、强畸变下的点击误差、胶带缺失或标定后完全固定的对照条件。

41 项单元测试、桌面配准回归与 Stack 抓取和放置检查通过。另用 field_data.py practice --course-view --auto-table 在 45 秒课程录像演练中记录 955 个样本和 955 帧，无丢帧。证据在 runs/auto-practice/。未连接真机，本机缺少 lerobot、pyserial，现场仍须独立完成机位验证、驱动检查和任务验收。

## 操作与记录

统一入口 policy_v2.py 对每次 reset 后的首帧调用 track1.table_alignment.align_rig。用标定的内参和畸变将前视图变换到 640×480、fx = fy = 330 px、主点 (320,240) 的网格以匹配既有胶带检测器。动作策略仍使用各自镜头模型。四条已测线在右臂基座坐标下的中心为 x = 141、323 mm 和 y = 92、266 mm，带宽约 18 mm。布局或基座移动后应重新实测。核验依赖桌面参考与基座的相对位置。

成功拟合只更新内存中的当轮外参。Swap 重新生成两臂基座变换，Stack 继续运行既有双反馈，不重复拟合。覆盖不足、修正过大或校验不一致时阻止第一条动作并记录原因。原位姿在 calibration.json，首帧使用的外参和报告在 config.json 的 active_front_from_base 和 table_fit。applied=false 且没有 rejected 表示保留原位姿。配准只做一次，机位在运动中发生改变需要另行停机复核。setup 使用 --auto-table 或 --no-auto-table，省略时读取 camera.json 的布尔值，缺省关闭。基准与 Swap 需分别设置。ready 不采图。实际机位先做独立点检验，保存的原始图可以用 table-check 离线预查。

## 实验设计

- 采用课程机位参数渲染校正后的针孔前视图，Swap 沿用 Sort 机位。种子 183100–183119 分两批。每个任务和种子复用同一摄像机、同一组带噪参考点、同一起点。相机从原位升高 25–60 mm，水平两轴分别 ±20 mm，旋转向量各分量 ±4°。重新标定使用视野内的模拟参考点，独立高斯点击噪声每轴标准差 0.45 px，取自理想针孔相机的空桌投影，无真实镜头残差。之后三组相机都发生同一次漂移，平移分量 ±4 mm，旋转向量分量 ±0.55°。
- old 继续使用原位姿。refit 使用二次漂移之前的拟合外参。auto 在 refit 基础上检查动作前真实渲染的桌面图像。Stack 用 visual_feedback 和 placement_feedback，其余策略、关节标定、腕相机和动作限制在组间保持一致。
- 官方 V2 Normalized 离线适配器，仿真 HOME 开始，30 Hz，最多 1350 步。按最终环境判分并排除采样到双臂接触的回合。Lift 要求夹持且底面离桌至少 5 cm，Stack 稳定 15 步且水平中心差不超过 4 mm、层高误差不超过 2 mm，Sort 绿左红右并稳定，Swap 交换两块初始位置、误差各不超过 10 mm、停放且无接触。拒绝、超时和提前终止计入分母。时间上限为仿真步数，不代表真实控制台延迟。
- 稳定行进且规划器不会读取图像的步骤省略重绘，关节与动力学每步更新。独立使用 --full-rgb 重跑种子 183100 的 12 个组合，逐步比对 trajectory.json，动作序列、长度和结果全部一致。复核轮与预演种子 183000 未纳入主表。
- 聚合脚本核对起点、种子、配置和完整性。CSV 中 passed=1 表示最终判分成功，reason 仅为规划器结束原因。例如 Stack 183102 的 auto 回合完成撤回，但中心误差 4.044 mm，按规则计失败。

## 复跑

在仓库根目录激活项目环境。使用新输出目录。默认字体为 Windows 微软雅黑，其他系统给 table_results.py 传 --regular 和 --bold 指定中文字体路径。

```powershell
$env:PYTHONPATH="."
python -B worklog/stack-v2/compare_table.py --start 183100 --n 10 --out runs/auto-table-183100
python -B worklog/stack-v2/compare_table.py --start 183110 --n 10 --out runs/auto-table-183110
python -B worklog/stack-v2/compare_table.py --start 183100 --n 1 --full-rgb --out runs/auto-frame-audit
python -B worklog/stack-v2/table_results.py runs/auto-table-183100 runs/auto-table-183110 --out runs/new-comparison
python -B v2_lab.py replay --no-video --auto-table --course-view --urdf runs/ta-v2/so101.urdf --out runs/auto-replay
```

本地原始目录遵循 runs/auto-table-批次首种子/任务/种子/方法/，包含 result.json、轨迹及运行配置。每组三种方法共用上级目录 camera.json。课件录像另存 runs/auto-replay/metrics.json，视频前视首帧识别四条线，保留课程 Lift 先验位姿。虚拟夹爪没有实物接触，回放不计成功次数。历史标注拟合的另一套机位未通过首帧胶带检查。课程机位仅供离线重放，现场需要独立测量。
