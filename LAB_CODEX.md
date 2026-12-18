# Lab Codex handoff for Lift, Stack and Sort

Use branch `feature/stack-console-kit` of `zhmh24/Embodied-Project`. The tested policy revision is `54d6664`. Look here first on the lab desktop. This branch has separate launchers. A teammate's later `feature/stack-dual-stations` has a different shared console workflow. Keep the two deployments separate.

**Goal for the session** — give each task a first attempt using the available estimates. Record what actually moved and the outcome. Diagnose failures before spending the remaining time on calibration. The operator controls Reset, Check, Run and Stop. Codex can prepare files, run offline checks and read logs. Do not initiate hardware operations, modify shared lab software, change motor settings or bypass motion checks.

## 1. How this deployment works

- The Git clone contains our planners, vision, geometry, station priors, logging and build tools. The builder packages one station with the corrected SO-101 model. Edit the source on this branch and build into a new folder if a change is necessary. The GUI runs the extracted copy.
- `bench.py` for Lift and Sort and `field.py console` for Stack load the installed course `scripts/robot_console.py` and select our packaged policy. The launcher obtains the live follower scales from the console. Raw front and wrist images and measured joints feed the policies. The first five joint channels use the arm-specific angular scales, the gripper uses percent. Commands are normalized joint targets, left then right for Sort. No simulator state or training dataset is needed.
- The initial camera estimate uses visible desk markings, partial stripes, a matching Check estimate or saved corners. Station 241 has historical fallback corners. Station 233 needs local corners for that fallback. Warnings about uncertain registration can allow a trial. The scene can still be misregistered. Review the observed targets.
- Lift grasps the red cube with the right arm and lifts it at least 5 cm. Stack places red on green using the right arm. Sort moves red right first, parks the right arm, then moves green left with the left arm. Sort checks the left approach when it reaches that phase. Stack checks the folded start. A passing Check covers startup only.

## 2. Workflow

### A. Prepare on our own laptop before lab access

Bring the station-independent `SO101.zip` privately. It contains the corrected `so101.urdf` and 14 meshes. The repository excludes these course assets. A TA-approved SO101 directory with the matching model and meshes also works. Do not use other groups' folders. Keep the generated station ZIPs or `lab_inputs.zip` as offline backups if available. The latter includes the same model plus the pinned Linux SciPy wheel.

If the lab cannot reach GitHub, a laptop with the branch checked out can run `git archive --format=zip -o ../lab-source.zip HEAD` and transfer that source snapshot. If you have no access yet, stop here until staff allow access.

### B. Early access through SSH, if permitted

Use the assigned host and the team's own folder. Coordinate with staff before running builds or rehearsals while another team is testing. No GUI, camera capture or motor operations are needed for these steps.

On the **lab host**, create the team's directory if necessary and clone once. Use a fresh destination, preserving any existing session.

```bash
mkdir -p ~/2026eai_proj/student_env_files/emb
cd ~/2026eai_proj/student_env_files/emb
git clone --depth 1 --single-branch --branch feature/stack-console-kit https://github.com/zhmh24/Embodied-Project.git lab-kit
cd lab-kit
git log -1 --oneline
```

If using the source snapshot instead, unpack it into an empty `lab-kit` folder. Keep the lab account free of personal Git credentials.

On **our laptop**, from the folder containing the model archive, substitute the staff-confirmed host for HOST. Skip this transfer if using a verified local model directory.

```text
scp SO101.zip eai2026@HOST:~/2026eai_proj/student_env_files/emb/
```

Back on the **lab host**, choose the actual station. Run each block separately and resolve any error before continuing.

```bash
cd ~/2026eai_proj/student_env_files/emb/lab-kit
source ~/2026eai_proj/.venv/bin/activate
S=241  # change to 233 on that station
OUT="runs/lab$S"
KIT="$OUT/field_$S"
python -V
python -c "import cv2, numpy, tkinter, PIL, lerobot; print(numpy.__version__)"
python -c "import scipy; from scipy.spatial import ConvexHull; print(scipy.__version__)"
python -m zipfile -e ../SO101.zip runs/inputs
MODEL=runs/inputs/SO101
```

If using a staff-supplied model, skip extraction and set `MODEL` to the absolute directory containing `so101.urdf` and `assets/`. The build checks every required file by SHA-256. A filename match alone is insufficient.

**If SciPy imports successfully**, build with the installed version. SciPy was reported installed on 241. Verify the active interpreter on either host.

```bash
python stack_field_kit/build.py --lab --station "$S" --model "$MODEL" --output "$OUT"
```

**If SciPy is missing**, use a local wheel on CPython 3.12 Linux x86-64. This route leaves the shared environment untouched. With permission to download, use a working package index such as the mirror below. If pip or network access is unavailable, transfer `lab_inputs.zip` instead, extract it with `python -m zipfile -e ../lab_inputs.zip runs/inputs`, and skip the download. The builder verifies the pinned wheel hash.

```bash
python -m pip download --no-deps --only-binary=:all: --index-url https://pypi.tuna.tsinghua.edu.cn/simple --dest runs/inputs scipy==1.17.0
python stack_field_kit/build.py --lab --station "$S" --model "$MODEL" --scipy-wheel runs/inputs/scipy-1.17.0-*.whl --output "$OUT"
```

**After either build**, extract once and rehearse offline. The builder refuses to replace a ZIP. Use a fresh OUT and update KIT if rebuilding. An existing prebuilt `field_241_lab.zip` or `field_233_lab.zip` for this revision can also be extracted directly, skipping the source build.

```bash
python -m zipfile -e "$OUT/field_${S}_lab.zip" "$OUT"
python "$KIT/field.py" rehearse
python "$KIT/field.py" doctor
```

Rehearsal uses synthetic data in a temporary directory. Doctor imports the installed console and checks compatibility without opening the robot. It can report a missing display over SSH. Run the GUI from the local desktop. Doctor may warn about a missing default right follower file without exiting with an error. Verify the actual saved configuration with staff.

**Lab files to verify** in the assigned account

- `~/2026eai_proj/.venv` with the course runtime, NumPy, OpenCV, Tk, Pillow and LeRobot. Keep the complete installed `scripts/` directory including `robot_console.py`, `policy_adapter.py`, the camera, port and Lift helpers, and `student/policy.py` for limits and clipping. Leave them in place.
- The course driver needs saved LeRobot calibration matching each physical follower. The previous 241 inventory showed `~/.cache/huggingface/lerobot/calibration/robots/so_follower/so101_rf.json` and `so101_lf.json`. Right is required throughout, left also for Sort. Other cache paths are possible. Do not copy these files between stations.
- `~/2026eai_proj/calibration/camera_views.json` may supply device assignments and observed corners. Preserve it. It is optional for the estimate if live registration works. It is neither a joint calibration nor a measured `--camera` profile. The lab build replaces the dependency on `joint_units.py` with its own converter.

### C. At the desktop during our slot

Confirm the assigned station, ports, emergency procedure and operator with staff. In a new desktop terminal restore the environment and variables. Adapt the output directory if changed earlier.

```bash
cd ~/2026eai_proj/student_env_files/emb/lab-kit
source ~/2026eai_proj/.venv/bin/activate
S=241  # or 233
KIT="runs/lab$S/field_$S"
python "$KIT/field.py" doctor
```

Run **one command at a time**. Close the GUI before switching tasks. Use a fresh session name on every launch, e.g. `lift2` for a second Lift launch.

| Order | Launch | Initial layout |
| --- | --- | --- |
| Lift | `python "$KIT/bench.py" lift lift1` | Red in the right region |
| Stack | `python "$KIT/field.py" console round1` | Both in the right region, visible tops, centers over 60 mm apart |
| Sort | `python "$KIT/bench.py" sort sort1` | Both in the middle, parallel arm bases 358 mm apart |

1. Confirm task, selected policy, raw 640×480 views, camera assignment, arm IDs and ports. Normalized ON, Align views OFF, Match lighting OFF. Keep the launcher-selected policy.
2. Follow the staff Reset and placement procedure. Click **Check readiness**. It evaluates the initial observation without commanding motion. Review targets and physical clearance. For Stack inspect `$KIT/sessions/round1/last_check.png` and `check_report.json`.
3. After a pass and operator approval, click **Run policy**. Repeat Check before each Run. Keep the workspace clear. Stop can leave the last target held. The inspected console disables Release torque while busy or stopped. Follow the lab emergency procedure.
4. Record session name, task, whether each expected arm actually moved, outcome, and failure phase. Plan completion alone does not establish a successful grasp. Try all three before spending the remaining time on refinements.

## 3. Diagnose failures

Read the **full** `$KIT/sessions/<name>/events.jsonl` for the affected attempt. Match records by `id` and `op`. Compare `initial_state`, `policy`, `driver_return`, `encoder_change`, `exception` and `end`. If the process failed before logging, capture the terminal traceback, working directory, interpreter and launch command. Keep logs in the team folder.

```bash
LOG="$KIT/sessions/lift1/events.jsonl"  # change to the affected session
tail -n 25 "$LOG"
grep -E 'joint_limit|no_clear_path|placement_hint|camera_quality_warning|exception' "$LOG" | tail -n 12
```

| Symptom | First check |
| --- | --- |
| Missing mesh, asset mismatch or wrong station | Confirm MODEL, model revision and station. Use the matching archive. Preserve the hash checks. |
| Missing SciPy or joint_units | Confirm the active interpreter and extracted lab launcher. Raw repository policies and old V2 entry points have different dependencies. |
| Tk reports no DISPLAY | Use the lab desktop terminal. SSH is useful for prep and logs. |
| No camera, missing calibration, incorrect arm order or signature | Check device assignments and the saved local follower IDs with staff. Sort needs distinct ports. |
| Broken tape or uncertain camera | Inspect raw views and registration source. The kit retries stripes and saved corners. A changed camera or base can invalidate a backup. Confirm block colors, placement and visibility. |
| `joint_limit` | Compare arm, joint, measured or planned source, console and model degrees, limits and excess. Four of 68 archived right-arm starts on 241 failed the shoulder-lift bound. A single reading cannot identify an offset. Resolve on site with staff. |
| `no_clear_path` or `fold_next_segment` | Read the limiting phase and gap. A blocked Check may draw a placement suggestion. Have staff secure the rig before repositioning, then repeat Check. Desk or shoulder discrepancies need pose and model review. |
| Sort stops after red | Check the left pose, green detection and park status. The nominal left home can appear below the desk in this model. There is no measured left joint map bundled for this setup. |
| Consistently misses or closes without a grasp | Compare the image overlay and gripper readings. Consider a survey if time permits. Keep the initial attempt logs. |

### Optional measured calibration

No survey is needed to try Check. Starting collection disables automatic first-attempt motion in that Stack session. Keep the Stack GUI open. Follow the extracted `$KIT/START.txt` with staff, using the same session name and unchanged setup. In a second desktop terminal restore the variables above, then run each stage separately.

```bash
python "$KIT/field.py" collect round1 --station-prior
python "$KIT/field.py" fit round1
# Inspect report.json and review.png before activation.
python "$KIT/field.py" activate round1
```

The station route takes 18 accepted checks plus any extra images. A fresh `--full` survey takes 39. Use a fresh Check after activation. Lift or Sort can reuse the approved front camera with `--stack round1` on the same setup. That option does not calibrate the left arm.

See [first movement decisions](worklog/2026-12-19-first-motion.md) and [clearance tests](worklog/2026-12-19-three-task-clearance.md) for the replay assumptions and known limits.

### Build verification, December 19

An export of `54d6664` alone failed at the missing wrist-camera mesh. With the supplied assets, both Linux CPython 3.12.9 builds matched all 1,503 manifest entries in their respective tested station kits. Both offline rehearsals also passed with SciPy 1.17.0 provided outside the kit. The archived 241 inventory showed both follower files. Verify the live installation and device bindings on the assigned station.

Run `sha256sum ../SO101.zip` or `sha256sum ../lab_inputs.zip` to check our private transfer. These are the hashes of the two prepared archives.

```text
bd3321c933dc003dbad621f6f401f0dd3c3974ba67d7a106f07dd97daf2f668e  SO101.zip
c7727e1f8deb7c78e311181cdb7c1d449f328265d9e90e70293aba63429aca21  lab_inputs.zip
```
