# SO-101 Track 1

Right-arm Lift and Stack are implemented. See the [course guide](track1_guide.html), [Lift progress](track1_plan.html) and [Stack progress](stack_progress.html).

## Run Lift

Keep the supplied course bundle under `track1_details/`. The evaluator uses its SO-101 URDF, SRDF and meshes in place. Use `--urdf` to point to the model in another location, with its original sibling assets intact. The course demonstration archive is pending. Both current controllers are hand-coded and require no training data or checkpoint.

From the repository root in PowerShell, using CPython 3.13 and uv:

```powershell
uv venv --python 3.13 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
.venv/Scripts/python.exe -m track1.evaluate_lift --seeds 100 --render-seeds 100 --out runs/lift-first
```

The evaluator writes `metrics.json`, and for each requested render seed, front and wrist RGB frames and a front-view GIF. Choose a fresh output directory for each run. For the CPU-only scripted batch, omit `--render-seeds`. The RGB baseline always needs offscreen GPU rendering.

```powershell
.venv/Scripts/python.exe -m track1.evaluate_lift --seeds (100..119) --out runs/lift-scripted-repeat
.venv/Scripts/python.exe -m track1.evaluate_lift --front-rgb --seeds (100..119) --out runs/lift-rgb-repeat
```

Use `--cube-xy 0.232 0` for the fixed centre start. Development seeds were 0–4. The initial held-out batch used 100–119.

## Run Stack

```powershell
.venv/Scripts/python.exe -m track1.evaluate_stack --seeds (100..119) --render-seeds 100 --out runs/stack-repeat
```

Stack reuses the right-arm scene and joint interface. Both 3 cm cubes start flat and axis-aligned in the right region. The reset samples both centres uniformly from the inset region, conditional on their separation being at least 6.5 cm. Pass paired `--red-xy` and `--green-xy` values in metres to set both positions. Omit `--render-seeds` for CPU-only evaluation.

The scripted collector grasps the red cube, estimates its offset relative to the gripper from simulator poses, and solves a new placement pose above the green cube. It lowers the red cube, opens the jaws and retreats. The evaluator requires red-on-green contact, green-on-table contact and no gripper contact during a stable 0.5-second window. The horizontal centre error must be at most 4 mm, vertical separation must be within 2 mm of 30 mm, and each cube must be within 8° of upright. The speed limits are 15 mm/s and 0.20 rad/s. The environment cap is 420 control steps. Each trial reports both initial and final cube positions, centre and height errors, and outcome.

Stack uses simulator cube poses for both pickup and placement. The front-RGB controller currently covers Lift.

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
