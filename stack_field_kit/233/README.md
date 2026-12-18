# 233 右臂 Stack 现场操作卡

**三任务统一入口请先看 [现场清单](LIFT_SORT.md)。** 本页补充右臂标定细节。全程保留同一个窗口，切换任务时会自动切换策略。下文示例从压缩包解压目录的上一级启动，若已进入 field_233，命令中省略 field_233/。

本包配合现场课程控制台使用。仅适配 233 的 so101_rf 右臂标定、640×480 双路原图、30 mm 方块和 Normalized 输入。顶摄固定在能覆盖整个工作区的位置，镜头尽量朝下。允许调高度，不需要胶带、电路板、标定板、测基座 XY 或修改老师的 JSON。

本机使用 9 条历史起姿作为诊断参考。手动测量用普通 30 mm 方块，程序按历史通电差值将持物中心下调 1.823 个百分点。腕摄 514.68 与 1099.28 px 两种先验只用前四点比较，后两点验收。若 Check 提示 <9 mm，请先核对实物间距与布局，Run 展开前还要用新画面重新验证整段路径。

## 先看这里

- 采样依赖工作人员允许静态摆姿。请他们确认支撑和释放力矩的操作范围。机械臂失去支撑会下落，双臂配置下 Release torque 可能同时影响两臂。启动器默认将左臂串口留空，不会自动 Release、Reset 或 Run。手动操作期间只做 Check，避免接入第二个串口控制程序。
- 快速模式准备裸桌和 30 mm 红块，完整模式另备稳定的 60 mm 参照面和两个裸桌小标记。参照不稳定或无法摆姿时不要伪造采样。此时不能启用这套新标定。
- 甲操作机械臂和红块，乙在两终端看提示、点 Check、核对轮廓和执行状态。每次移动后保持静止，等画面稳定和乙确认保存再松手。不要随意调整顶摄、改变端口或开启视图匹配。
- 按课程规定使用控制台急停。Check 只计算首帧目标，正式 Run 仍逐帧检查。不要把通过 Check 当作整条轨迹已经验证。

## 解压与启动

把 field_233_review.zip 放进 233 的 ~/2026eai_proj。用课程已有的 Python 环境。课程路径不同可给 doctor 和 console 指定 --project。全程用同一个会话名，关闭控制台后需换新名字重新采样。首次解压前确认没有同名 field_233 目录。有旧版时解压到新空目录，两个终端都用新路径。

终端 A 在现场图形桌面运行。第一次可先看 doctor 和 rehearse。rehearse 不打开设备。

```bash
cd ~/2026eai_proj
source .venv/bin/activate
unzip -n field_233_review.zip
python field_233/field.py doctor
python field_233/field.py rehearse
python field_233/field.py console round1
```

doctor 检查文件和依赖，端口和设备需要到场核对。旧版控制台有默认端口，新版可能为空。在 GUI 核实右串口、校准 ID so101_rf、Front 为桌面、Right wrist 为右腕。GUI 要求三个相机端口各不相同，Stack 只用顶摄和右腕。修改后点 Apply ports。也可用 --right-port、--front-camera、--right-camera、--left-camera 指定实际端口。选 Stack 和 Normalized，关闭 Align views 和 Match lighting。不要把 live241.py 单独交给原控制台。

如果没有 unzip，可用 python -m zipfile -e field_233_review.zip . 解压到空目录。启动需要 Python 3.10 以上、NumPy、SciPy、OpenCV、课程 GUI 和现场驱动。课程最小 requirements.txt 未单列 SciPy。先运行下面的检查。若只缺 SciPy，可在允许联网安装包时用下方第二条命令装进独立目录，不覆盖课程环境。该办法要求当前 NumPy 与安装的 SciPy 兼容，两个终端都要运行最后一行，重新执行 doctor 和 rehearse。环境完整时跳过后两行。

```bash
python -c "import numpy, scipy, cv2, PIL, tkinter, lerobot; print(numpy.__version__, scipy.__version__)"
python -m pip install --target "$HOME/field233_extra" --no-deps --only-binary=:all: scipy
export PYTHONPATH="$HOME/field233_extra${PYTHONPATH:+:$PYTHONPATH}"
```

终端 B 优先用快速引导。只需裸桌和 30 mm 红块。完整版的第二高度、两处桌面标记可留作备用。

```bash
cd ~/2026eai_proj
source .venv/bin/activate
python field_233/field.py guide round1 --quick
```

## 快速标定，通常 20 至 26 次有效 Check，按提示加测 2 次

1. 跟提示，固定指尖碰三次裸桌和一次 30 mm 红块顶面。保持活动指悬空，明显改变肩肘和手腕俯仰。第三次裸桌只用于验收。
2. 空夹两次、轻贴红块两次。每次重新张开，避免用力挤压。
3. 依次把红块放到工作区外沿四角、内部两点。每个位置先点 p，固定指尖轻触顶面中心。再点 w，腕摄看全红块，尽量也让顶摄看全。第 1、3 次较近，第 2、4 次较远，深度差目标 60 mm。若提示 t，移开手臂再补一次顶图。等终端提示下一位置再动红块。四角包围预计抓放位置，最后两个内部点只用于验收。
4. 合计 4 次触点、4 次夹爪、6 次对中、6 次腕图，另加 0 至 6 次顶图。无效重试和正式复位后 Check 另计。第三次裸桌误差要在 1 mm 内。若姿态区分度不足、触点不符，核对输入后，提示时输入 full 或运行 python field_233/field.py guide round1 --full。补 j5 至 j17 共 13 次，保留已采六组触点及图片。此时需要 60 mm 稳定参照和近远两处标记。
5. 通过后按下方启用步骤操作。正式 Check 只允许用夹指投影解释单个方块的轻微缺角。整块不可见或间隙不足仍需检查现场。记录见 last_check.json 的 partial 字段。

如果提示 v1、v2，换两个不同的距离和俯仰，依次轻触裸桌和单层红块，活动指保持悬空。这两次只验收，不参与拟合。v1、v2 误差需分别在 1、1.5 mm 内，平均要改善，任何一个误差相对原值不得增加超过 0.5 mm。检查没有通过时按提示重测对应点或补全。历史起姿提醒只供诊断，当天按当前 Reset 的实测读数和画面重新判断。

## 完整标定备选

从空会话开始，使用 python field_233/field.py guide round1 共 39 次。附加 --repeat 时 51 次。--levels 30 60 用于指定两个实测高度。完整流程按下表操作，快速流程按上面四组操作。

| 提示 | 现场动作 |
|---|---|
| j1–j9 | 固定指尖轻触裸桌、第一高度、第二高度，每面 3 姿态。近远交替，改变肩肘角和俯仰，活动指悬空。每面第 3 次只验收。 |
| j10–j13 | 固定指尖对准裸桌同一近点，从不同俯仰方向重复触碰。前三次俯仰跨度至少 25°。第 4 次只验收。 |
| j14–j17 | 换到远点重复，相对基座的伸展距离比近点至少大 45 mm。 |
| a1–a4 | 在允许手动调开度的状态下，空夹轻合两次，夹指轻贴方块相对两侧两次。每次都重新打开再测，不能用手指充当参照。 |
| p1–p6 | 逐个摆红块，前四个位置围住整个预计任务区，两处验收点在内部、相距至少 12 mm。固定指最低点轻触顶面中心，活动指悬空。用 --repeat 时每个位置另有 b、c 两个独立触点，移开再对中，红块不能动。 |
| t1–t6 | 移开手臂，顶摄看清红块全轮廓。 |
| w1–w6 | 保持红块不动，腕摄看到完整轮廓，避免夹指挡住边缘。w1 和 w3 较近，w2 和 w4 较远，终端估计的光轴深度尽量拉开约 60 mm。前四点跨度不足 40 mm 时沿用先验焦距。w5 和 w6 换距离和俯仰。每个点按 p → 可选 b、c → t → w 完成，之后才移动红块。 |

每次看到终端 B 的新提示后，在终端 A 的窗口点一次 Check。采集阶段窗口显示 233 sample saved 或 Non-Home pose 是正常提示，以终端 B 显示「已保存」和下一个编号为准。若提示重试，保持当前点再采。采集中禁止 Run 和 Reset。启用后必须重新通过课程起姿检查。

高度参照面至少相差 10 mm，最高面离桌 25–100 mm。平面测错会影响所有后续坐标。近点和远点只须反复碰到各自同一点，程序从固定指尖模型推算 XY。红块一组拍完前不要挪动。第 5、6 点分开放在预计抓放区内，与四角至少相距 8 mm。

## 启用与运行

1. 核对终端显示的机位、夹持开度、桌面高度和误差。打开版本目录下 review.png，黄色为识别轮廓，青色为固定触点模型的投影。四角覆盖两个方块及可能的随机位置，图片物体要对、没有遮挡，验收点 5 和 6 未用于拟合。顶摄要求原图与运行定位各 ≤3 mm，腕摄要求平面差 ≤4 mm，另检查像素拟合。它们是相对触点的一致性，不是绝对真值。
2. 输入 APPLY，程序自动切换到新 profile.json，控制台不用重开。老师的舵机标定和课程代码不被覆盖。
3. 移走高度参照物，手和线缆退出活动空间，按现场人员要求恢复设备。按老师规定的固定 Reset 和布局流程操作。确认实物没有接触或干涉。再点 Check，看到 233 Geometry ready 和版本号才算就绪。
4. 不再移动相机或两块，120 秒内点一次 Run，每轮重新 Check。启动时检查两帧红绿块定位变化、模型限位和间隙，低位复位还要检查抬升路径。位置变化超过 4 mm 请检查原因再点 Check。看到 need_fresh_start、confirm_cube_positions 属于等待观测。unfold 表示在检查后的抬臂阶段。若连续等待、实物干涉、夹持异常或图像丢失，由操作员按现场要求 Stop 和排查。
5. 终端 B 可运行 python field_233/field.py status round1。查看上次 Check 时间、版本、预测间距和展开路径。field_233/sessions/round1/last_check.png 的黄色边界对应方块中心高度的覆盖区，蓝线是检测到的轮廓，青色十字是中心投影。以当次 Check 的版本与时间为准。没有取到图像时可能只有 last_error.json。
6. 保存 field_233/sessions/round1。里面有采样图片、状态、报告、控制台日志。里面可能有现场人员的图像，请留在授权范围内，不提交 Git。

## 补采和回滚

- 采集暂停可在终端 B 按 Ctrl+C，保持终端 A 不动，重跑 guide round1 续采。出现重测提示时直接输入 p3、j4 j5、jaw、arm、top 或 all，也可用下面命令。方块滑动时，t、w、p 的任一编号都会重做该位置全套。关节拟合失败时看 contact_diagnostic.json 和提示的测量编号。height_only 或 baseline_confirmed_on_contacts 表示本轮没有更新肩肘腕零位。
- 只有顶摄变动时，先在窗口选 Stack，终端 B 用 guide round1 --top --auto-photo，确认进入采集模式再调顶摄。保持右臂、基座和腕摄不变，固定后每点一次起，共 6 次起，自动拍照失败按提示补 t。去掉 --auto-photo 是手动拍照的 12 次流程。若只为 Sort 移动，按统一清单使用 sort round1 --moved。移动前的版本不能回滚。初采中移动了镜头用 --redo top 重做六处。
- 若右腕、基座、机器、控制台进程或硬件标定变了，开新会话全量重测。工具不能自动察觉同一端口的物理移动。
- 腕图 1–6 需在采集时完整可见，正式复位时无需腕图看全红块。过近或裁边时提高手腕，让红块居中，确认没有开缩放。若多个点测量超差，检查相机原图和接触位置，不要在同一验收点反复试到通过。
- 如果复测关节或夹爪时之前使用了顶摄快速流程，工具会一并重新采集六组顶图、腕图和触点。

```bash
python field_233/field.py status round1
python field_233/field.py guide round1 --redo p3
python field_233/field.py guide round1 --redo j4 j5
python field_233/field.py guide round1 --redo jaw
python field_233/field.py guide round1 --redo arm --levels 30 60
python field_233/field.py guide round1 --redo top --repeat
python field_233/field.py guide round1 --top --auto-photo
python field_233/field.py activate round1
python field_233/field.py pause round1
python field_233/field.py rollback round1
```

activate 用于当时未输入 APPLY 的候选。pause 只停用后续 Run，紧急情况使用控制台 Stop。rollback 只恢复同机位上个已启用的版本，要求再次输入 APPLY。所有切换都要重新 Check。无现场实测时没有预设的实机版本。

## 现场最常见的三种情况

| 界面或终端提示 | 处理 |
|---|---|
| No fresh frame、640×480、端口或量程异常 | 看实时画面、设备端口和 Apply ports 状态。确认右臂与原图模式，采集中更换设备请新开会话。 |
| 识别不到红绿块、超出范围 | 看本次 last_check.png，检查手指遮挡、反光、裁边与四角覆盖。若顶摄移动，停止操作，按 --top 重采。正式布局按课程要求处理。 |
| Home 预测间隙不足、限位、展开检查未过 | 记录预测的桌、肩、块间距和实际接触情况，按现场流程请工作人员核对复位和干涉。若模型与实物不符，复查接触点、参照高度和相机位置。不要强制发送动作或手动改固定起姿。 |

现场控制台的 45 秒从准备好第一条指令后计时。末段可能要等待数秒计算，观察实际持物与退出状态。Policy run finished 表示控制台计时结束，堆叠结果看实物。
