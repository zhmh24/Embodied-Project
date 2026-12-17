# SO-101 Track 1

## 上机入口

使用课程 Console V2 的 **Normalized** 模式。先确认相机、关节映射、任务选择和现场实测标定。离线测试配置不能用于真机。

| 任务 | 策略文件 | 上机准备 |
|---|---|---|
| Lift · 右臂举起 | [lift_sort_v2_policy.py](lift_sort_v2_policy.py) | [单臂配置](worklog/lift-sort-v2/quickstart.md) |
| Stack · 红叠绿 | [stack_v2_policy.py](stack_v2_policy.py) | [启动与录像](worklog/stack-v2/quickstart.md) · [三种模式](worklog/2026-12-16-stack-modes.md) |
| Sort · 双臂分类 | [lift_sort_v2_policy.py](lift_sort_v2_policy.py) | [双臂配置](worklog/lift-sort-v2/quickstart.md) |

Stack 推荐先用 `stack_mode="geometry"` 和实测标定生成的 robust 配置。最近一轮固定朝向 50/50，综合扰动 44/50，均为仿真。[逐场对照](worklog/robust/stack-modes.csv)

## 自定义任务

- **[三方块中心对称](track1/symmetry/)** 是当前提案，含交互示意、仿真环境、RGB 策略与离线测试，[标准物理仿真 60/60](worklog/2026-12-16-symmetry-physics.md)，尚未上机。
- [双臂 Swap](worklog/2026-12-15-swap-v2.md) 保留为备选任务，三方块策略复用其搬运代码。上机前需确认课程方批准和可用接口。

[实验索引](worklog/README.md) · [课程指南](track1_guide.html) · [仿真入门](#setup) · [中期报告](midterm/README.md)

## 统一部署与数据采集

[四任务相机漂移对照图](workflow/auto-table.png) · [逐轮结果](workflow/auto-table.csv) · [复现命令](worklog/2026-12-17-auto-table.md)

统一 V2 的 Lift、Stack、Sort、Swap 均支持每轮首帧胶带配准。先按[现场手册](workflow/index.html#table)用已保存的原图执行 `v2_lab.py table-check`，核对四条胶带和独立检查点。基准和 Swap 分别在 setup 时选择 --auto-table 或 --no-auto-table。此功能只调整当轮前视外参，默认关闭。

**[最新现场手册 · Lift / Stack 双反馈 / Sort / Swap](workflow/index.html)** · [逐步讲解](workflow/walkthrough.html) · [实测配置模板](workflow/templates/) · [离线验证记录](worklog/2026-12-16-v2-integration.md) · [逐轮结果](workflow/results.csv)

Course files and generated videos stay local. Extract Console V2 to `runs/course-v2/robot_console/`, place the corrected URDF in `runs/ta-v2/` alongside a copy of the original SO101 `assets/` directory, and keep the original course model under `track1_details/`. See the integration record for the URDF checksums and the demo command that produces the video used by `workflow/build_kit.py`.

Use the corrected TA wrist model at `runs/ta-v2/so101.urdf` for the integrated workflow. Run `python workflow/check.py` first. Stack uses `--visual-feedback --placement-feedback --no-cross-view` during setup. Swap uses a separate profile and requires staff approval to use the Sort transport. Keep its results separate. These flags select the feedback backend. For the standalone geometry and fusion modes follow the Stack guide above.

**[现场采集操作卡](field_workflow.html)** · [记录格式和离线核验](worklog/2026-12-15-field-data.md) · [采集入口](field_data.py)

Rehearse without devices using `python field_data.py practice --out runs/field-test` and open `runs/field-test/index.html`. Use a new directory each time. At the lab, `photos` captures static RGB sets including calibration points. With a measured V2 profile, `collect` opens the official GUI for Lift, Stack and Sort. Video is opt-in. Use `review`, `pack`, `audit` and `catalog` for these sessions. See the field guide for permission, calibration and labeling steps.

**[Console V2 · 三任务演示、迁移评测与上机步骤](sim2real_v2.html)** · [复现与标定](worklog/2026-12-15-v2-workflow.md) · [逐轮仿真结果](worklog/2026-12-15-v2-results.csv)

For Normalized Lift, Stack and Sort, use [v2_lab.py](v2_lab.py) with [policy_v2.py](policy_v2.py). Extract the course files as described in the workflow. Use new output directories on each run. These examples run offline.

```powershell
& .\.venv\Scripts\python.exe -B v2_lab.py demo --cross-view --seeds 160 161 --out runs/my-demo
& .\.venv\Scripts\python.exe -B team_demos.py --out runs/my-team
```

**Original degree-based console · Lift, Stack and Sort** · [Policy](dummy_eval.py) · [中文说明](sim2real.html) · [Calibration and offline tests](worklog/2026-12-14-sim2real.md)

Use the original console with `dummy_eval.py` and a measured `TRACK1_RIG_PROFILE`. Its targets use degrees and gripper percentages. For V2 Normalized Stack, use `stack_v2_policy.py` with its own camera configuration. The two entry points have different units and configuration formats.

[December 13 Stack geometry results](worklog/stack-calibration/results.html) · [Reproduction and validation](worklog/stack-calibration/README.md) · [Real demonstration replay](worklog/stack-calibration/real-data.md)

Lift, Stack and Sort are implemented. See the [course guide](track1_guide.html) and the simulation results for [Lift](track1_plan.html), [Stack](stack_progress.html) and [Sort](sort_progress.html).

The [December 5 verification log](worklog/2026-12-05.md) records a rerun of all six baselines and the course data audit.

## Setup

Obtain the Track 1 reference bundle from the course and extract it so the SO-101 model is at `track1_details/track1_reference_scripts/assets/SO101/so101.urdf`. Keep the URDF, SRDF and meshes together. All three evaluators also accept `--urdf` for a model in another location. The course bundle, demonstration data and generated run outputs are local files. The hand-coded simulation controllers require no training data or checkpoint.

From the repository root in PowerShell, using CPython 3.13 and uv:

```powershell
uv venv --python 3.13 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
.venv/Scripts/python.exe -m track1.evaluate_lift --seeds 100 --out runs/lift-smoke
```

## Run Lift

```powershell
.venv/Scripts/python.exe -m track1.evaluate_lift --seeds 100 --render-seeds 100 --out runs/lift-first
```

The evaluator writes `metrics.json`, and for each requested render seed, front and wrist RGB frames and a front-view GIF. Choose a fresh output directory for each run. For the CPU-only scripted batch, omit `--render-seeds`. The RGB baseline always needs offscreen GPU rendering.

```powershell
.venv/Scripts/python.exe -m track1.evaluate_lift --seeds (100..119) --out runs/lift-scripted-repeat
.venv/Scripts/python.exe -m track1.evaluate_lift --front-rgb --seeds (100..119) --out runs/lift-rgb-repeat
```

Use `--cube-xy 0.232 0` for the fixed centre start. Development seeds were 0–4. The initial held-out batch used 100–119.

## Run Stack

With the original reference bundle extracted, run `python -m track1.stack_mount --prepare /path/to/updated/so101.urdf` once to install the Dec 16 wrist model alongside the original. The recorded Stack profile and new Stack V2 setups use the prepared model. Explicit URDF paths and measured wrist extrinsics take priority. Use `python -m track1.stack_mount --camera camera.json` to inspect the active wrist transform before a session.

```powershell
.venv/Scripts/python.exe -m track1.evaluate_stack --seeds (100..119) --render-seeds 100 --out runs/stack-repeat
```

Stack reuses the right-arm scene and joint interface. Both 3 cm cubes start flat and axis-aligned in the right region. The reset samples both centres uniformly from the inset region, conditional on their separation being at least 6.5 cm. Pass paired `--red-xy` and `--green-xy` values in metres to set both positions. Omit `--render-seeds` for CPU-only evaluation.

The scripted collector grasps the red cube, estimates its offset relative to the gripper from simulator poses, and solves a new placement pose above the green cube. It lowers the red cube, opens the jaws and retreats. The evaluator requires red-on-green contact, green-on-table contact and no gripper contact during a stable 0.5-second window. The horizontal centre error must be at most 4 mm, vertical separation must be within 2 mm of 30 mm, and each cube must be within 8° of upright. The speed limits are 15 mm/s and 0.20 rad/s. Each trial reports both initial and final cube positions, centre and height errors, and outcome.

Stack now defaults to a 0.64 N·m gripper torque limit and 700 control steps. The midterm used 0.16 N·m and 420 steps. `track1.evaluate_stack` stops when the stable window first passes. The [geometry benchmark](worklog/stack-calibration/README.md) continues through the remaining commands and scores the final state. See the [December 14 comparison](worklog/results/2026-12-14-stack-audit.csv) for matched runs across three controller revisions.

By default, Stack uses simulator cube poses. Add `--front-rgb` to evaluate the camera controller with front and wrist RGB and joint readings.

To run the improved geometric controller with the rectified camera profile estimated from course footage, use

```powershell
.venv/Scripts/python.exe -m track1.evaluate_stack --front-rgb --front-profile stack --seeds (100..119) --out runs/stack-recorded-view
```

This profile enables wrist tracking, a per-episode cross-view correction and one initial survey if needed. Add `--no-rescan-home` for the passive occlusion fit. Add `--no-occlusion-tracking` as well for the previous no-survey method. The above command uses ordinary resets. The [paired stress tests](worklog/stack-rigid/README.md) add rotation, camera errors, JPEG encoding and arm joint quantization. The simulated survey is disabled on the physical console. The robust geometry configuration can use passive occlusion fitting.

Optional pickup and pre-release feedback, paired disturbance examples and hardware limitations are documented in [Stack visual feedback](worklog/stack-feedback/README.md).

## Run Sort

```powershell
.venv/Scripts/python.exe -m track1.evaluate_sort --seeds (100..119) --render-seeds 100 --out runs/sort-repeat
```

The right base stays at the tabletop-frame origin. The left base is at `(0, 0.358, 0)` m. Both arms face +x. The right, middle and left interiors share x = 0.150–0.314 m and use y = −0.083–0.083 m, 0.101–0.257 m and 0.275–0.441 m, respectively. Both cube centres are sampled from the middle interior inset by 15 mm, conditional on at least 55 mm between them. Either color can start anywhere in that inset. Use paired `--red-xy` and `--green-xy` options for a fixed start.

The environment uses 12 absolute joint targets in radians, six for the left arm followed by six for the right. Each arm uses the same joint order as Lift. Proprioception is `state.arm` in the same order. With `rgb_observations=True`, `image` includes `front`, `left_wrist` and `right_wrist`. Omit `--render-seeds` for a CPU-only evaluation. The scene advances eight physics steps at 240 Hz per 30 Hz control sample, with a 960-step cap.

The scripted controller uses exact simulator cube poses. The right arm moves red to the right, returns home, and then the left arm moves green to the left. During lowering the controller aims for 3 mm of tabletop clearance and checks that the actual lowest corner is within 8 mm before commanding the gripper to open.

Success requires the entire footprint of each cube to be inside its assigned region. Both cubes must touch the tabletop, be free of arm contact, and remain under 15 mm/s linear and 0.20 rad/s angular speed for 15 consecutive samples. The evaluator records both cube positions, target and settling status, pre-opening clearance, and sampled arm-to-arm contact. See the [Sort work log](worklog/2026-11-25.md) for results.

Add `--front-rgb` to run Sort with calibrated front RGB and joint readings. The RGB modes for Stack and Sort both require offscreen rendering. Front and wrist camera models and the robot geometry are fixed calibration inputs. Policy actions use image data and joint angles. Simulator cube poses are used to score and diagnose the rollouts.

## Course data and midterm

The local course release lives at `dataset/eai/{lift,stack,sort}` in LeRobot v3.0 format. To verify the archive, Parquet episode boundaries, and sample video frames, install the optional reader dependencies and run:

~~~powershell
uv pip install --python .venv/Scripts/python.exe -r requirements-data.txt
.venv/Scripts/python.exe -m track1.inspect_course_data --archive dataset.zip --out runs/course-data-audit
~~~

The [camera and data work log](worklog/2026-11-25-midterm.md) records the data schema, runs and results. Confirm recording and runtime joint units before converting or replaying hardware actions. The [midterm source and build instructions](midterm/README.md) use the official NeurIPS 2026 template.

## Scene and interface

- The right arm base is the origin. Positive x points into the table, positive y points to the left from the robot-side edge, and positive z is up. The tabletop lies at z = 0. The table and markings approximate the course diagram, with the base aligned to the nominal right-arm footprint.
- The right region spans x = 0.150–0.314 m and y = −0.083–0.083 m. The 3 cm cube starts flat and axis-aligned. Its centre is sampled uniformly within that rectangle inset by 1.5 cm on each side.
- `LiftEnv.reset(seed=...)` restores the arm and cube, then settles physics. `step(action)` accepts six absolute target positions in radians, in the order shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll and gripper. The drives advance at 240 Hz with eight physics substeps per action, giving 30 control steps per second and a 200-step episode cap.
- The default observation holds right-arm joint positions. `LiftEnv(rgb_observations=True)` adds `image.front` and `image.wrist` as 480 × 640 × 3 RGB uint8 arrays. The wrist camera mounts on the URDF camera link. The front camera uses an approximate fixed pose and a pinhole model. The course runner’s final schema and real camera calibration still need verification.
- The evaluator computes the lowest cube corner from its simulated position and orientation. Success requires at least 5 cm of clearance above the table and contact with both jaws for three consecutive control samples. Reward is 1 on success and 0 otherwise. The initial and final cube positions, peak clearance and outcome are recorded for every seed.

## Controllers

The scripted collector uses the simulated cube position at reset. It solves bounded inverse kinematics for approach, descend and lift poses, and closes the jaw through the simulator drives between descent and lift.

The RGB baseline uses one front image at reset. It detects the red pixels and fits the projection of an axis-aligned 3 cm cube using the fixed simulated camera calibration. The estimated tabletop centre drives the same inverse-kinematics controller. This is a simulation baseline with a static initial view, known geometry, and no real-camera distortion or runtime interface integration. The simulator’s cube pose is used by the evaluator to score success and measure localization error.

See the [dated run log](worklog/2026-11-24.md) for trial results and evidence.
