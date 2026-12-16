# 2026-12-15 · SO-101 现场数据采集

[操作卡](../field_workflow.html) · [命令入口](../field_data.py) · [逐步数据对齐](../track1/field_dataset.py) · [复核页模板](../track1/field_review.html) · [测试](../tests/test_field_data.py)

基于 085d58850d7ae18c7021f648c31f008c6719206c 的本地未提交工作区。沿用 [V2 包及模型](2026-12-15-v2-workflow.md)，没有改动助教控制台。v2_lab.lab 新增可选的写盘目录，stack_record 在配置快照中保存 prompt。现场配置仍由 v2_lab.py setup 管理。采集时的代码 SHA-256、环境和机位写入 session.json。本次演练之后补充了标注持久化、按条件统计、日志核查、标定点选与跨批次汇总，对已有记录重新复核打包。

## 离线复现

Windows，Python 3.12.10，NumPy 2.5.5，SciPy 1.17.0，PyAV 19.1.0，Pillow 11.0.0，OpenCV 4.13.0.92。复现时替换下方已存在的输出名。演练使用助教 V2 自带的 Lift 录像、其模拟从臂和 policy_v2.py，无训练、随机起点或模型检查点。输入为前视与腕部 RGB、提示词及右臂状态。静态图取自两个视角第一帧。该录像无法随虚拟动作变化。

```powershell
$py='.venv/Scripts/python.exe'
$env:PYTHONPATH='.'
$env:PYTHONUTF8='1'
$env:TRACK1_TEST_URDF=(Resolve-Path 'runs/sim2real-source/track1_details/track1_reference_scripts/assets/SO101/so101.urdf').Path
& $py -B field_data.py practice --out runs/field-demo
& $py -B field_data.py review runs/field-demo
# 在 index.html 标记这轮虚拟运行失败、照片保留，将下载文件保存为 runs/demo-labels.json
& $py -B field_data.py pack runs/field-demo --labels runs/demo-labels.json --out runs/field-demo-reviewed.zip
& $py -B field_data.py audit runs/field-demo-reviewed.zip
& $py -B field_data.py catalog runs/field-demo --out runs/field-demo-reviewed.csv
& $py -B -m unittest discover -s tests -q
```

- [复核页](../runs/field-demo/index.html)、[汇总清单](../runs/field-demo/manifest.json)、[逐步数据](../runs/field-demo/episode_20261215_234859_680194/aligned.jsonl)、[CSV](../runs/field-demo-reviewed.csv)。1 次虚拟 Run，45.004 秒，1,135 个采样点，1,135 次完整发送，两个视角各 1,135 帧，0 丢帧。实际采样 25.211 Hz，策略耗时 P95 为 0.476 ms，最大观测帧龄 63 ms。最终 hold，虚拟夹爪闭合未观察到夹持开度。人为标注 fail 只验证复核流程。真机尝试 0，成功率无值，候选 0。
- 使用 Chrome 无头模式检查 1300 和 390 像素宽复核页、双路视频实际播放、静态图、中文填写、下载和导入。另用模拟页面验证点选和撤销。首次命令行向浏览器传入的中文被替换为问号，改成 UTF-8 后重新下载并检查最终 CSV。以 [已复核 ZIP](../runs/field-demo-reviewed.zip) 为准，18 个数据文件及 SHA256.json，21,460,573 字节，整包 SHA-256 为 `3d0cc53d8712698fc3beeb3f1133824b55a4d435fad71d4cd8c65081e8a542a5`。
- 28 项测试通过。其中 8 项现场工作流测试覆盖双臂乱序和单侧漏发、数值模式与计数冲突、漏记 Run、时间差与颜色转换、跨目录冲突、模拟构造的硬件日志计分、标注与打包完整性、合成相机点去畸变。测试中的硬件样例全在临时目录构造。

## 数据约定与后续

每次创建新批次，原始日志不因标注而修改。复核按事件次序对齐观测、策略预测、控制台限制和发送结果。核对 states.csv、actions.csv、perception.csv，解码每路视频并逐帧核对 PTS，再用官方日志核对 Run 是否漏记。帧没有曝光级硬同步。动作仅表示控制台报告的发出值。标注另存 labels.json。manifest.json 区分 simulation、camera_only 和 hardware。各批次汇总要求组号全局一致，test 不参与调参。缺帧或缺动作保留诊断但不作为完整轨迹候选。ZIP 是本地数据备份，代码、助教包、原始内参与关节映射输入另行保管。

下一步由获准的现场人员先核对相机角色、机位实测参数及数据保存范围，再采集现场样本。尚未用物理摄像头、驱动或机械臂验证。Flow 目前只采静态三视角图，缺少实时位姿和四位数问答交互。现场运行与示教数据、仿真结果分开统计。
