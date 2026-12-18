# Stack、Lift 与 Sort 双机现场包

- [241 操作卡](241/README.md)
- [233 操作卡](233/README.md)
- [现场清单与统一入口](tasks/LIFT_SORT.md)

从 field.py console 启动并保持同一窗口。右臂快速标定 20 次有效 Check 起，Stack 与 Lift 共用。顶摄未动时用 field.py sort 确认复用，首次补测双臂中区 10 次，激活后可自由切换。切换只清除运行许可，每局另做正式 Check。

镜头移动要由操作员申报。单臂区 guide --top --auto-photo 需要 6 次起，Sort 专用机位 sort --moved 需要 12 次起。右臂关节、夹爪和腕摄未变时继续复用。旧的 ls_console.py 单项入口仅为兼容保留。见[同机位配对实验](../worklog/2026-12-19-unified.md)。

从仓库根目录在 Python 3.10 以上运行。把教师修订版 so101.urdf 和对应 assets/ 放在同一个 SO101 目录，提供课程 V2 控制台中的 joint_units.py。请使用新的输出目录。

~~~bash
python stack_field_kit/build.py --model track1_details/track1_reference_scripts/assets/SO101 --joint-units track1_robot_console_v2/robot_console/scripts/joint_units.py --output runs/dual
cd runs/dual
python -m zipfile -e field_241_review.zip .
python field_241/field.py rehearse
python -m zipfile -e field_233_review.zip .
python field_233/field.py rehearse
~~~

打包只取清单中的源码、参数和模型。required_assets.json 校验本地课程文件。直接运行解压后的 field.py，避免在同一 Python 进程混用两套模块。模板历史文件名保留 241 后缀，生效机台由包内 reference.json、驱动签名与会话共同确认。包内没有已激活的实机 profile。

两个数字目录保存机台参数、归一化量程、脱敏角度数组和合成测试点。reset_reference.json 只用于风险提示，sim_truth.json 与 synthetic_geometries.npz 仅供离线演练。jaw241.npz 是共用的 URDF 活动指几何。没有原始视频、运行会话、凭据或缓存。顶摄基于四处固定指对中重建外参，在另外两处复核。坐标用右臂基座系，向桌面深处为 X 正向、左为 Y 正向、上为 Z 正向。关节输入为课程 Normalized，内部正运动学用弧度和米，测量报告用度和毫米。
