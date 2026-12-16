# Recorded-front Stack evaluation

The nominal camera is the rectified 640×480 pinhole approximation in
`track1/front_profiles.json`. Only the **estimator** receives the two signed
translation errors. Intrinsics, rendered images, physics, reset distribution,
joint limits and scoring stay fixed within a pair. The controller sees RGB
and measured joints. Its auxiliary kinematics scene contains no task objects.

From the repository root on a Linux SAPIEN host with the supplied course
assets and an activated project environment, run the corresponding revision
on a new output path. For the first revision use the commit adding this file.

```bash
bash worklog/stack-rigid/run_pairs.sh first runs/rigid-first
PYTHONPATH=. python worklog/stack-rigid/paired.py first
PYTHONPATH=. python worklog/stack-rigid/check.py
```

The runner processes each group sequentially. The second command can read
the small [paired table](first.csv) without a renderer. When given raw
results, the validator also checks the ordering and equality of initial
poses, model hash, estimator extrinsics, versions, solver options when
present, physics configuration and the reported terminal errors.

Each row has one independently seeded scene. Measurements include failures.
`dx_mm,dy_mm` specify a base-plane shift of the assumed camera origin.
`before` keeps the old free orientation fit and the original single retry
when red cannot be located. `after` uses the wrist translation estimate,
ranks green silhouettes and can rescan for a partial first view while the
simulated arm is still at HOME. Both use the same cross-view correction.
Each run applies only one placement policy per seed. No best-of-N selection.

The real robot has different vision, calibration, joint behavior and
geometry. These paired rates do not measure physical success.

## Confirmation and recording replay

Use the revision adding [confirm.csv](confirm.csv) to reproduce the bounded
pitch run. The first 600 pairs were already used for development when
the independent 900 pairs began. The two datasets are kept separate.

```bash
export PYTHONPATH=.
bash worklog/stack-rigid/run_pairs.sh confirm runs/rigid-confirm
python worklog/stack-rigid/paired.py confirm
python worklog/stack-rigid/recorded.py "$CONSOLE" "$STACK_DATA"
python worklog/stack-v2/check.py "$(dirname "$CONSOLE")" "$STACK_DATA"
```

Set CONSOLE to the V2 robot_console directory, STACK_DATA to the extracted
eai/stack directory. The recording audit decodes the course videos locally.
It checks the first action only. The synthetic wrist fixture it writes
under runs/stack-rigid/offline must never be used for a live calibration.

## Compression and encoder suites

Use the revision adding [stress.csv](stress.csv) and [encoder.csv](encoder.csv)
for the following comparison. No camera changes are required in production.
Run the following at the repository root on a Linux SAPIEN machine.

```bash
export PYTHONPATH=.
bash worklog/stack-rigid/run_pairs.sh confirm runs/nominal-recheck
bash worklog/stack-rigid/run_stress.sh stress runs/stress-check
bash worklog/stack-rigid/run_stress.sh encoder runs/encoder-check
```

To inspect the small tables locally without SAPIEN, use the following.

```bash
export PYTHONPATH=.
python worklog/stack-rigid/stress_results.py ablation
python worklog/stack-rigid/stress_results.py stress
python worklog/stack-rigid/paired.py encoder
```

The [dated log](../2026-12-15-stack-robust.md) defines each condition
and the dataset limitations. For the [development table](ablation.csv)
the same starts were run under rotated, wristview, degraded and core.
The core run adds only green fringe suppression to the degraded setup.
Use STACK_CONDITION=rotated, wristview or degraded with stress.py, and
STACK_BIAS_MM=2 or -2. For degraded set STACK_MOUNT_MM to half that
value. The shell script wraps these options and the arm-only tick test.
The CSV files use millimeters and include all failures. Read front_dx_mm
and wrist_dx_mm as estimated x offsets with the opposite sign on y.

The optional --runs flag on each validator checks raw initial poses,
camera transforms, success thresholds and metric consistency. Use
--output FILE for a new table. The original raw normal-view recheck
used confirmbefore and robust as folder prefixes. Its paired.py robust
output matches confirm.csv byte for byte at this revision.

## Videos

Use the same seed and bias for both policies. The side camera is added to
the scene for media only. Its frames and the displayed errors are unavailable
to the controller. Both sides advance at 30 control ticks per second,
displaying every second tick. The last frame is held after each episode.

```bash
export PYTHONPATH=.
for spec in "22009 2" "12130 0"; do
    set -- $spec
    for tag in baseline improved; do
        flag=--no-rigid-tracking
        if [ "$tag" = improved ]; then flag=--rigid-tracking; fi
        STACK_BIAS_MM=$2 python worklog/stack-rigid/frames.py --front-profile stack \
            --front-rgb --cross-view --rescan-home "$flag" --seeds "$1" --render-seeds "$1" \
            --out "runs/${tag}side$1"
    done
    python worklog/stack-rigid/compare.py "runs/baselineside$1" "runs/improvedside$1" \
        "$1" "runs/compare-$1.mp4" --bias "$2"
done
```

The first scene shows a held-out failure at release and the second a
previous development slip. The local video encoder uses PyAV with libx264
and Pillow. On Linux pass --font and --latin paths to installed Chinese
and bold Latin fonts when running compare.py. Generated videos are local,
outside version control.

## Transfer comparison and recorded event timing

Use the revision adding [regression.csv](regression.csv) for the [transfer
comparison](../2026-12-15-stack-transfer.md). Put raw results from each
revision in its own directory. For confirm, stress and encoder, all three
commands may write to the same new directory within one revision.

```bash
export PYTHONPATH=.
bash worklog/stack-rigid/run_pairs.sh confirm runs/transfer
bash worklog/stack-rigid/run_stress.sh stress runs/transfer
bash worklog/stack-rigid/run_stress.sh encoder runs/transfer
bash worklog/stack-rigid/run_stress.sh heldout runs/transfer
python worklog/stack-rigid/regression.py --previous runs/compressed --runs runs/transfer \
    --output runs/transfer/regression.csv
python worklog/stack-rigid/recorded.py "$CONSOLE" "$STACK_DATA" --compare-events
```

The last command reads the course files locally. It never controls hardware.
It generates the aggregate [event report](events.json). Use `regression.py`
and `paired.py heldout` without paths to inspect the checked-in summaries.

## Contact confirmation

At the revision adding [final.csv](final.csv), the following commands
reproduce the [600 independent pairs](../2026-12-15-stack-contact.md).
The benefit is measured against the original controller. The previous
three misses were diagnostic development cases by the time of this run.

```bash
export PYTHONPATH=.
bash worklog/stack-rigid/run_stress.sh final runs/contact-final
python worklog/stack-rigid/paired.py final
python worklog/stack-rigid/check.py
```

Use a new output directory for repeated runs. All raw paired records
include failures. Reusing the same reset seeds in a later regression
does not add independent trials.

## Recorded edge check

At the revision adding [events-edge.json](events-edge.json), run these
commands with the extracted normalized console and Stack recordings.

```bash
export PYTHONPATH=.
python worklog/stack-rigid/edges.py "$STACK_DATA"
python worklog/stack-rigid/recorded.py "$CONSOLE" "$STACK_DATA" --compare-events
```

Use `edges.py` without a dataset for the 63 synthetic cases. See
[the camera notes](../2026-12-15-stack-edge.md) for coverage and limits.

## Withdrawal, randomized calibration and sensor replay

See [the stability log](../2026-12-15-stack-stability.md) for the scope
of each result. Inspect stored summaries without rendering with these commands.

```bash
export PYTHONPATH=.
python worklog/stack-rigid/regression.py --contact
python worklog/stack-rigid/stability.py retreat
python worklog/stack-rigid/stability.py jitter
```

On the SAPIEN host use a fresh output directory for each experiment.
For contact.csv run confirm, stress, encoder and heldout as above at the
transfer and contact revisions, then compare both sets of raw results.

```bash
export PYTHONPATH=.
python worklog/stack-rigid/regression.py --contact --previous runs/transfer --runs runs/contact \
    --output runs/contact/comparison.csv
bash worklog/stack-rigid/run_retreat.sh retreat runs/continued
bash worklog/stack-rigid/run_retreat.sh jitter runs/jitter
bash worklog/stack-rigid/run_tapes.sh runs/diagnostics
python worklog/stack-rigid/replay.py runs/diagnostics/fullrate
python worklog/stack-rigid/v2_replay.py "$CONSOLE" runs/diagnostics/fullrate
```

The tapes contain paired PNGs at measurement calls, joint readings at
every tick, the camera parameters and ordered waypoint targets. The last
two replay commands also work on a second machine without SAPIEN.
The normalized replay assumes an approximate jaw mapping and retains
the recorded input trajectory even if its commands differ. It never
connects to hardware. Use the directory containing the V2 scripts folder
as CONSOLE.

To reproduce the full-withdrawal comparisons locally, use the same
font options as for the earlier videos if needed.

```bash
export PYTHONPATH=.
for spec in "52165 2" "51065 0"; do
    set -- $spec
    for name in reference final; do
        flag=--no-rigid-tracking
        if [ "$name" = final ]; then flag=--rigid-tracking; fi
        STACK_BIAS_MM=$2 STACK_MOUNT_MM=$(( $2 / 2 )) python worklog/stack-rigid/retreat_frames.py \
            --front-profile stack --front-rgb --cross-view --rescan-home "$flag" \
            --seeds "$1" --render-seeds "$1" --out "runs/${name}proof$1"
    done
    python worklog/stack-rigid/compare.py "runs/referenceproof$1" "runs/finalproof$1" "$1" \
        "runs/full-$1.mp4" --bias "$2" --condition "旋转方块   /   JPEG 70   /   关节量化   /   完整撤爪"
done
```

## Passive view

Use the revision adding [occluded.csv](occluded.csv) for [the 600 matched
no-survey scenes](../2026-12-16-stack-occlusion.md). The `recovered`
suite uses the 300 development starts from the earlier jitter test.

```bash
export PYTHONPATH=.
bash worklog/stack-rigid/run_retreat.sh occluded runs/occluded
bash worklog/stack-rigid/run_retreat.sh recovered runs/recovered
python worklog/stack-rigid/stability.py occluded
python worklog/stack-rigid/stability.py recovered
```

Both sides disable the simulated HOME survey. The comparator has rigid
tracking and cross-view correction enabled. The updated method can fit a
partly covered silhouette from its visible edges. This behavior applies
only with the recorded Stack profile, rigid tracking, cross-view and
`--no-rescan-home`. Use `--no-occlusion-tracking` for the comparator.
The real console does not assume this simulated starting geometry.

## Passive refinement

At the revision adding [retry.csv](retry.csv) and [retest.csv](retest.csv)
run these [two regression groups](../2026-12-16-stack-refinement.md).
Both use the exposed-edge fit and score withdrawal plus a stationary second.

```bash
export PYTHONPATH=.
bash worklog/stack-rigid/run_retreat.sh retry runs/updated
bash worklog/stack-rigid/run_retreat.sh retest runs/updated
python worklog/stack-rigid/stability.py retry
python worklog/stack-rigid/stability.py retest
python worklog/stack-rigid/check.py
```
