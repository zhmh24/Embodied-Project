# Lift, Sort and Stack desktop diagnostics, 2026-12-18

Base commit `04a6466`, isolated branch `feature/stack-console-kit`. The lab build
includes the standalone Lift and Sort policy from the team checkout. It shares
Stack's SciPy bundle, URDF and normalized unit conversion. No TA files are edited.
Keep archives, course files, camera calibration and session logs local.

## Lab use

Use the matching START file from `runs/three`. Extract once into a fresh directory.
The example for 241 after activating the course environment is below.
Use one GUI at a time and a different session name for each launch.

```bash
python field_241/bench.py lift lift1 --camera lift-camera.json
python field_241/bench.py sort sort1 --camera sort-camera.json
python field_241/field.py console round1
```

The camera paths are examples for measured 640 by 480 raw front images.
The station's view-warp JSON lacks the required right-base projection.
With a reviewed, activated Stack session and an unchanged setup, use
`--stack round1` in place of `--camera FILE` for Lift or Sort after closing Stack.
This shares only the front-camera geometry and feedback options. Check that
the table and base registration still match, particularly the parallel left
base at +358 mm Y for Sort. The front-camera measurement for Stack does
not calibrate that arm, its jaw or the workspace outside the Stack region.

The lab adapter resets before connecting. The launcher delays configuration
until the first policy prediction and supplies the scales already read and
checked by the console in left, right order for Sort and right only for Lift.
It uses the course joint limits. The original console still owns Check, Run,
Reset, Stop, device writes, follower calibration and the time limit.
The standalone policy retains its own planner, joint model and jaw defaults.
With the shared camera the output grid uses field_table.DEFAULT_RECT.
In the synthetic 420 mm overhead fixture, the 520 px Stack grid produced tape
over 21 pixels wide and zero matched stripes. The 330 px grid kept the
measured pose and recovered 56, 56, 28, 28 stripe samples for station 241.

## Reading one session

Copy `field_241/sessions/lift1/events.jsonl` or the matching station and
session path with the command in START. The final `end` event for each
operation includes its id, error, phase and per-arm motion summary for
Lift and Sort. Stack retains its original single-arm summary. Follow the id
for the traceback, active scales, phases, camera age, joint feedback,
limited targets and driver returns. Console records are batched, so sort by
ts when correlating sources. The 0.2 degree comparison excludes the jaw.
A returned command is evidence about the driver. Check post-send readings
separately. A completed plan is not an assessment of the physical result.
Imports before session creation and GUI interactions that never reach
the controller may leave no trace. A killed process may lose buffered lines.

## Reproduction

Use the build command in [Stack desktop](2026-12-18-stack-desktop.md)
with a fresh output directory `runs/three`. Use the same local console and
adapter, WSL Python 3.12.9, bundled SciPy 1.17.0, NumPy 2.2.5 and OpenCV 4.11.
From this worktree with the dependencies available, run

```bash
export OPENBLAS_NUM_THREADS=1 PYTHONPATH=runs/linuxdeps
for s in 241 233
do
    python -m zipfile -e runs/three/field_${s}_lab.zip runs/three
    for t in lift sort stack
    do
        set -- stack_field_kit/check_bench.py "$t"
        if [ "$t" = stack ]; then set -- stack_field_kit/check_lab.py --station-prior; fi
        python -B "$@" --kit runs/three/field_$s --console ../local/robot_console_lab.py \
            --adapter ../local/policy_adapter_lab.py --log runs/three/$t$s.jsonl
    done
done
```

The harness substitutes the GUI, external Lift loop and prompt, camera,
follower, clock for Sort termination, and hardware dependencies.
It uses mock joint tracking and synthetic grip readings with fixed images,
two camera configurations and an in-memory changed port. Temporary test
profiles stay outside the archive. These tests check the interface and logs.
They cannot measure real timing or grasp success.

Both ZIP manifests verified all 1,500 entries each. All six Linux checks
passed. On both stations, both camera cases completed Lift at right_lift
with 210 mock driver returns and Sort at left_park with 923 per arm.
Missing, offline and malformed camera inputs were rejected and logged.
Changing the camera binding invalidated Stack camera reuse. Stack regression
checks covered the 18-sample path, activation, eight startup targets,
expired Check and the 233 frozen-image hold. All six JSONL files parsed
without diagnostic errors. Results live in runs/three/{task}{station}.jsonl.
