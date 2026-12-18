# SO-101 现场清单 · 241 / 233

**全程同一个窗口。** 终端 A 开控制台，B 负责标定和审批。换任务只在窗口里选任务，策略自动切换。首次进入 Sort 先在 B 声明镜头是否移动。不要关 A、重复开控制台、手改策略路径或运行旧的 ls_console.py。两台机器的标定互不通用。

| 现场情况 | 在 B 做什么 | 额外有效标定 Check |
|---|---|---:|
| 刚到本机，窗口选 Stack | `python field.py guide round1 --quick` | 20 起 |
| 已 APPLY，换 Stack 或 Lift，顶摄未动 | 直接切任务 | 0 |
| 首次 Sort，顶摄未动且能看全中区 | `python field.py sort round1` | 10 |
| 同窗口、同机位，已批准过 Sort，切回任一任务 | 直接切任务，不重开采集 | 0 |
| 只为 Sort 调镜头或发现顶摄已移动，要跑 Sort | `python field.py sort round1 --moved` | 12，含中区顶摄重标 |
| 顶摄动过，要跑 Stack / Lift | 窗口选 Stack，`python field.py guide round1 --top --auto-photo` | 6 起，保留右臂和腕摄 |
| 换机器、换基座、调整腕摄、改变驱动标定或关掉 A | 选对机器包，新会话从头测 | 重新计算 |

**理想情况三任务共 30 次标定，另加每局正式 Check。** 遮挡、补测和重试另计。镜头移动由现场人员声明，程序不能仅从方块画面判断支架是否被动过。移动前先结束本轮操作，执行对应的重标命令，等旧标定停用再调镜头并固定。移动后旧版本不可回滚。若已移动，先不要操作设备，在 B 申报。重标单臂区后再进 Sort，需要重新核对中区和左臂。

## 1　进场与开窗

- 甲摆块、对中、观察间距。乙读提示、核对图像、点 Check 并记录。先向场务确认允许静态摆姿、调整顶摄、记录数据及停止流程。准备裸桌和 30 mm 红绿块，不用胶带、电路板或量基座。备用稳定的 60 mm 参照和两个标记仅供完整模式。
- 先保证右臂区清楚，尽量同时看全中区，外圈的方块也要留出边缘。若不能兼顾，先做单臂再移动一次跑 Sort。不要照抄仿真中的机位高度。已经固定好就不要为切任务挪动支架。
- 按场务要求托稳机械臂。Release torque 会作用于所有填了串口的手臂。未经允许不要扳动。采集只用 Check，禁止 Reset 和 Run。Stop / Esc 后在途操作可能完成，夹爪和关节可能保持力矩。出现干涉、异常持物或画面丢失按现场规程停止，找场务处理。关窗不保证失力。

把本机完整 ZIP 放到现场的 ~/2026eai_proj。两终端都将 SID 设为本机尾号。下面以 241 为例。day1 已存在就换新目录，round1 已用过也换新名。两端必须一致。

**终端 A** 在现场图形桌面操作。每行确认成功后再继续。

~~~bash
cd ~/2026eai_proj
source .venv/bin/activate
SID=241
mkdir day1 && python -m zipfile -e "field_${SID}_review.zip" day1
cd "day1/field_$SID"
python field.py doctor
~~~

看到“课程入口和 Geometry 可导入”后运行下一行。若课程根目录不同，给 doctor 和 console 都加 `--project 实际课程目录`，其下应有 scripts/robot_console.py。包内含 geometry/joint_units.py。

~~~bash
python field.py console round1
~~~

窗口选 Stack。右串口和 ID so101_rf 必须对应本机，左串口默认留空。检查 Front、Right wrist、Left wrist 三路端口各不相同，画面对应实物。选 Normalized、640×480 原图，关闭 Align views 和 Match lighting。修改后点 Apply ports。首次 Sort 再填左串口，左 ID 默认 so101_lf，以实际保存的 ID 为准。

**终端 B**

~~~bash
cd ~/2026eai_proj
source .venv/bin/activate
SID=241
cd "day1/field_$SID"
python field.py guide round1 --quick
~~~

## 2　右臂只采一次

听 B 报下一项。每次静止点一次 Check，等 B 的“已保存”。采样时 A 出现 sample saved 或 Non-Home pose 伴随 sample saved 属于采集回执，运行按钮保持禁用。

| 编号 | 操作 |
|---|---|
| j1–j4 | 固定指最低点轻触裸桌三次，再触红块顶面一次。改变伸展和俯仰，活动指悬空。 |
| a1–a4 | 空夹轻合两次，再轻贴红块相对两侧两次。每次重新张开。 |
| p1、w1 到 p6、w6 | 红块在右臂区近左、近右、远右、远左、内抓取区、内放置区。每点先 p，固定指轻触顶面中心。再 w，块不动，腕摄看全红块，尽量同时让顶摄看全。前四点腕摄近远交替，尽量拉开约 60 mm。 |
| t、v | 仅按提示补。t 是同一位置撤臂后拍顶图，v1 触桌、v2 触块，换姿态复核。 |

看版本目录 review.png，黄色轮廓和青色投影应贴合同一个红块。确认四角包含预定抓放区，内点顶图差值不超过 3 mm，腕图平面差不超过 4 mm。它们衡量触碰与视觉是否一致。看到 height_only 或 baseline_confirmed_on_contacts 表示沿用关节零位。核对无误在 B 输入 **APPLY**。未输入时可用 `python field.py activate round1` 复核。

## 3　正式运行

**每一局**选任务，按场务要求撤走人员和标定物、恢复设备、固定 Reset、布置任务、Check readiness。比对实物和画面。看到 Stack 的 Geometry ready 或 Lift / Sort 的 Ready 和坐标后，镜头和布局保持不变，由操作员在 120 秒内 Run policy。每次任务切换、Reset、修改端口、标定更新或运行后都要重新 Check。首帧通过不保证后续轨迹成功。

| 任务 | 准备与目标 |
|---|---|
| Stack | 右臂把红块叠到绿块上。检查 sessions/round1/last_check.png 的区域和中心。 |
| Lift | 同一窗口选 Lift，右臂抬红块。 |
| Sort | 按下一节完成左臂采集和批准。右臂红块到右区，左臂绿块到左区。两中心至少相隔 45 mm。 |

## 4　首次 Sort

1. 顶摄没动就用 `python field.py sort round1`。确认镜头动过或需要换机位才用 `python field.py sort round1 --moved`。二选一。选 Sort，核对左右串口和三路图像，Apply ports。左臂静态采集前按场务要求托稳两臂。
2. 每次固定指触红块顶面几何中心，触碰侧夹爪张开，避开字母和两指中点。点 Check 后等 Pose read 或 Lift the touching finger clear，再撤开触碰臂。12 秒内顶摄要看到稳定、完整的红块。等 Saved 后再继续。**同一对左右触碰之间不要动红块。**
3. 四角包围实际中区，左腕俯仰要明显变化。下面是默认双人流程。右臂触碰时同步采左爪开度。左右方位以机械臂基座朝桌内观察为准，按 A 提示操作。

| 红块位置 | 右臂触碰时左爪同步状态 | 左臂触碰 |
|---|---|---|
| 近右 | 1 空夹 | 2 张开，左腕滚转约 −30° |
| 近左 | 3 重新空夹 | 4 左腕反向滚转约 +30° |
| 远左 | 5 轻贴绿块 | 6 放开绿块，滚转同 4 |
| 远右 | 7 重新轻贴绿块 | 8 放开绿块，滚转同 2 |
| 内点 A、B，镜头未动 | 右臂移开 | 9、10 各测一次，换姿态 |
| 内点 A、B，使用 --moved | 9、11 右臂触红块，不再同步测左爪 | 10、12 左臂触红块 |

4. 看 A 打印的 candidate.json 和残差。四角检查通过后也可能合用六点，见 report.holdouts。若显示 Six-point estimate 或 No independent final holdout，内点已经参与最终拟合。检查是否碰动、普遍偏向、遮挡。确认后把 A 打印的整条 **python field.py approve** 命令复制到 B，不沿用旧哈希。撤离人员和参照物，下一次 Sort Reset 或 Check 读取批准。按第 3 节运行。
5. 不能同时支撑双臂和采样时，请场务协助。备用单人流程 `python field.py sort round1 --moved --survey solo` 会停用原顶摄，先单独测左爪 4 次，再左右各 6 次。

## 5　故障速查

| 看到什么 | 下一步 |
|---|---|
| 不清楚进度 | B 执行 `python field.py status round1`。B 暂停右臂引导后，用 `python field.py guide round1` 续采，A 保持打开。 |
| 只有顶摄移动，恢复右臂区 | 选 Stack，用 `python field.py guide round1 --top --auto-photo`。每个 p 轻触后等 Pose read 再撤开，块不动，自动拍照失败时补该点 t。照常看图并 APPLY。 |
| 单臂区点位或腕图失败 | B 按引导输入 p3 等编号重做该组。夹爪用 jaw。触点用 j 编号。需要补全时用 full 补 13 次关节采样，见本机 README.md。 |
| No stable fresh red block | 本次不计，重复同一侧。Red moved or obscured 时该对左右重新做。 |
| top disagreement 或 Cropped rectified view | 核实是否碰动支架，四角能否在矫正后看全。只错一个点就局部补采。怀疑机位变了就停用旧标定，按第 1 表重标。不要直接切回旧版本跑。 |
| Sort Fit failed 或某点碰偏 | 按 A 提示在 B 输入 `python field.py redo round1 sort-xxxxxxxx 5`，替换为实际目录和编号。回 A 点 Check 读取请求，看到 next Check 才开始补。例子 5 重采第三对。前 8 号按对重采。固定机位 9、10 各只补一次。若提示 CHECK_NUMBER，手动填要重测的编号。重新批准新候选。 |
| 量程、签名、端口异常或 No saved calibration | 核对本机安装包、左右 ID、串口、Normalized 和 Apply ports。找场务核对驱动标定，不修改老师的 JSON。 |
| target_not_confirmed、no valid first view 或 scene changed | 查反光遮挡、触边、布局、画面刷新与四角覆盖。按允许的布局重新 Check。 |
| start_limit、initial_clearance、fold_path、fold_tracking_or_clearance、arm_clearance、碰撞或掉块 | 按现场规程停止并请场务确认。核对固定复位、肩部、指尖、桌面、两臂和块的间距。233 尤其要看左爪与肩部。保留失败阶段、偏向、持物和夹爪读数。模型间隙并非实测，不能据此认定碰撞或放松保护。 |

保留 sessions/round1 下的 logs、versions、last_check.png、last_error.json、sort-status.json 和 sort-* 目录，后续操作可能刷新同名文件。只在授权范围内保存或分享。
