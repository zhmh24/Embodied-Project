# Stack V2 paired evaluation · 2026-12-16

Integrated b1459e7 with e3125b0. Normalized Console V2 on macOS arm64,
simulator on Linux H20, same dependencies, raw lens, corrected Dec 16
SO-101 URDF and isolated dynamics worker as the
[robustness evaluation](2026-12-16-robust.md). No physical robot, course
episodes or trained checkpoint in the rollout. Inputs are front and wrist
RGB, measured normalized joints and the task prompt. The camera priors and
gripper calibration use the same previously recorded profiles.
The controllers have no access to seeds or simulator ground truth.

## Results

[Per-scene scores and terminal phases](robust/stack-modes.csv).
Each row compares the three modes on the same seed, domain, initial
positions and sampled perturbations. Each column uses 50 trials per domain.
Seeds 170000–170049 are reused across domains. The nominal set has fixed
heading. Mixed also changes heading, optics, camera pose, exposure,
dynamics, encoder bias and delay. Compare controllers within each domain.
Count all refusals and failures, including aborted grasps and unverified
release. Require final success, no stop note and no invalid contact after
retreat and 30 settling steps within the 700-step budget.

| Mode | Fixed heading | Mixed |
|---|---:|---:|
| geometry | 50/50 | 44/50 |
| feedback | 20/50 | 16/50 |
| fusion | 44/50 | 40/50 |

Keep geometry for the first hardware trial after on-site calibration.
Fusion recovered zero geometry failures. Of ten additional failures, nine
stopped at settle and one failed after retreat. The feedback controller
succeeded on two mixed cases missed by geometry (170041 and 170042).
This sample cannot establish a hardware success rate or a general ranking
for target displacement and wrist bias. The fixed-heading result is higher
than the earlier 93/100 on different positions. No tuning on these 50 seeds.

## Selecting a controller

Use stack_v2_policy.py with Normalized enabled. Add stack_mode to a
complete **measured** calibration. Never use the offline test JSON on hardware.

| stack_mode | Setup used in the comparison |
|---|---|
| geometry | rigid_tracking, cross_view, auto_table and visual_feedback true. Uses the bounded front/wrist pickup correction, shallow reach fallback and encoder-aware seating. |
| feedback | visual_feedback and placement_feedback true, cross_view, rigid_tracking, auto_table, outer_contours and async_feedback false. Fits effective offsets from the wrist pair. Uses its own locator and contact checks. |
| fusion | Same settings as geometry. Adds the feedback planner's visual pre-release checks and bounded re-alignment. Retains the geometry support and grip checks. |

Only one pickup correction operates per mode. An explicit mode avoids
ambiguity between historical uses of visual_feedback. Existing robust
geometry and standalone feedback configs still load. In feedback mode
use a calibration with its original front_K and distortion coefficients.
The two controllers rectify internally using their own projection choices.
This compares the integrated policies, including their preprocessing.
It does not isolate the effect of a single joint correction.
Synchronous simulation excludes USB, camera and wall-clock delays.
The separate [feedback experiments](stack-feedback/README.md) inject
specific joint and target shifts absent from this test.

## Reproduction

Use [the same setup](2026-12-16-robust.md) and set WORKER to the simulation
launcher. The course assets and console stay outside Git. Each output
directory must be new.

```sh
for mode in geometry feedback fusion; do
  for start in 170000 170025; do
    python worklog/robust/run.py stack "runs/tri170/$mode-$start" \
      --worker "$WORKER" --seeds $(seq "$start" $((start+24))) \
      --domains nominal mixed --stack-mode "$mode" --raw --auto --feedback
  done
done
python worklog/robust/compare_stack.py runs/tri170 runs/tri170/check.csv
python -m worklog.robust.check_merge
python -m worklog.robust.check_stack_reach
python worklog/robust/check.py
python worklog/stack-feedback/check.py
python worklog/stack-feedback/place_checks.py
```

The harness disables auto-table in feedback mode. The final JSON in each
directory records effective flags. Raw local traces are in runs/tri170/*/results.jsonl.
Set STACK_V2_CONSOLE to the directory containing robot_console to include
the optional normalized adapter test. All 17 feedback tests passed.

## Other tasks

Ran the same V2 harness for Lift and Sort with seeds 150000–150009,
--domains rotated mixed --raw --auto --feedback. Against the previous
runs/paired150 logs, all 40 trials matched in starts, parameters, final
success, last phase and step count. Lift scored 10/10 and 9/10, Sort
10/10 and 7/10. Local outputs are in runs/reg170/{lift,sort}.
Compared the merged pickup function against b1459e7 for Sort and e3125b0
for Swap on 48 inputs each. Identical waypoint targets, phases and lengths.
Checked the two Swap V2 motion streams through close. No full Swap rollout
or physical deployment was performed.
