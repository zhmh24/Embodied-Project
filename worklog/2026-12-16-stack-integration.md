# Stack 自标定移植与快速回归

2026-12-16 · 基线 `34a97b5` · 原自标定 `7c4479d` · 集成版 `e557636` · 仅仿真

## 运行方式

在团队 V2 工作流 `v2_lab.py setup` 原有的实测参数后加 `--stack-robust`，用 `v2_lab.py ready` 核对输出包含 `geometry SelfCalStack` 以及 `auto_base_height False`。单任务入口 `stack_lab.py tracking --robust` 也支持相同模式。保留现场关节零位与方向映射、修正版 URDF 和独立测量的腕部外参。离线相机文件仅用于仿真。

配置启用 rigid_tracking、cross_view、auto_table 和 active_view 后，geometry 默认采用前相机标线拟合、腕部多视角和高度联合估计。两帧只能触发追加观测，更新须经过多视角验证。显式设置 `auto_base_height: true` 并省略 geometry_calibration 可回到主线两帧测高。两套高度修正不可叠加。携带时轮廓不匹配会尝试稳健重拟合，仍需用原轮廓、当前腕图和原阈值验证。

在模型与官方 V2 scripts 可用的环境运行 `python -B -m unittest worklog.robust.check_selfcal worklog.robust.check_recovery` 和 `python -B -m unittest discover -s tests`。23 项几何测试、35 项仓库测试及 check_merge、check_stack_reach、check 三组检查通过。

## 评估范围

根据用户提出的缩时要求停止全量队列。主线原批次完成 1,792 局，成功 1,566 局。第二批完成 255 局。保留全部记录。集成版执行下列 73 局，未完成两个版本各 3,584 局的全量验证。

- 主样本取 181000–181031 和 296342–296373，各 32 个布局。按 clean_0、mixed_1、angle_2、lens_5、height_5、joint_3、xyz_5、rot_3 排列。第 i 个布局使用 `(i + i // 8) % 8` 号条件，i 从 0 起。每个布局只跑一个条件。第一批主线取本轮完整实测，第二批读取同版本已存 384 局对照，原自标定读取同条件历史日志。
- 另外选取第一批中主线成功、旧本地版失败的 9 局，包含开发过程中检查过的布局。这些属于定向回归，单独报告，不并入主样本。
- 官方 V2 Normalized 适配器，Stack geometry，输入仅 RGB、提示与关节反馈。700 步内撤离并继续等待 30 步。保留全部拒绝、接触和超时，核查 seed、扰动、布局、初始读数及成功判据。模拟不能证明实机表现。
- 本机运行目录为项目根目录下 `runs/stack_integration_34a97b5`。按上一轮环境设置 PYTHONPATH、单线程数值库和 SAPIEN。策略快照为 `agreement`，命令与分片见 `short_pair/plan.json`。运行 `python -B quick_audit.py` 复核原始记录。课程资源与运行缓存留在仓库外。

## 首次结果

| 样本 | 主线 | 原自标定 | 移植版 |
|---|---:|---:|---:|
| 原布局抽样 | 19/32 | 32/32 | 32/32 |
| 第二批布局抽样 | 20/32 | 31/32 | 31/32 |
| 合计 | 39/64 | 63/64 | 63/64 |
| 另测既往回退 | 9/9 | 0/9 | 6/9 |

64 个样本的复位记录与主线一致。移植版保留原本地版全部成功局，唯一共同失败为 296356 在腕相机旋转 3° 时无法生成起始计划。移植版相对主线多通过 24 局，其中前相机焦距 8 局、关节零偏 7 局、腕相机平移 5 局、腕相机旋转 4 局。

定向复查剩余 3 次失败。181021 的腕相机焦距偏差 2% 在搬运时中止。181023 与 181027 的低位起姿复位记录与主线不同，均保留失败计分。此轮没有发现相对原本地版的新增失败，不能据此断言完整压力测试没有回退。

逐局数据见本机 results/quick_trials.csv，摘要见 results/quick_summary.csv。临时试验与未完成的主线第二批未混入抽样得分。
