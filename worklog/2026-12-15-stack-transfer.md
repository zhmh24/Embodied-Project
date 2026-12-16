# Stack transfer path and V2 replay · 2026-12-15

Base 636c096. The tracking module has SHA-256
6f65e5ed0917ef68524c520bf72b4d5b4c1ab23b9d46b6b32a64cf853d9e2b21
on both hosts. The [camera, reset and encoder settings](2026-12-15-stack-robust.md)
and [Stack scoring](2026-12-15-stack-pitch.md) are unchanged. The SAPIEN host
uses the public harness with the same active options. Each policy sees
only RGB and measured joints. Logs for the four sets are under
`runs/stack16/release4`, with `validate.sh` and `frozen4.sha256` in that directory.

## Motion and fitting

Three failures in the previous 900 rotated trials and three in the 300
encoder trials motivated this change. A large wrist rotation during
transfer can reverse a wrist mounting offset. When the roll would exceed
90°, also solve for a shorter rotation with the original limits. The
alternate carry goal is 90 mm above the table. Keep the 115 mm path when
the alternative is infeasible. The final placement height stays unchanged.

When a constrained pitch fit nearly explains the outline (90th percentile
between 2 and 4 px), allow small off-axis rotations up to 0.03 rad. Require
the resulting fit to be within 1 px and its center within 0.8 mm of the
pitch solution. Adjust the predicted release drift by at most 2 mm using
the measured tilt. Enable these changes only in rigid tracking mode.

## Matched evaluation

| Set | Prior successes | New successes | Total | New XY p50 / p95, mm |
| --- | ---: | ---: | ---: | ---: |
| Reused nominal | 900 | 900 | 900 | 0.396 / 0.985 |
| Reused rotated, compressed | 897 | 900 | 900 | 0.536 / 1.499 |
| Reused encoder | 297 | 300 | 300 | 0.597 / 1.595 |
| Independent encoder, original controller as reference | 687 | 897 | 900 | 0.592 / 1.541 |

The [regression table](stack-rigid/regression.csv) compares the update to
636c096. The [new pairs](stack-rigid/heldout.csv) instead compare the original
free-pose controller with this revision, with 211 gains, one regression,
and two shared failures. The new seeds start at 41000, 42000, 43000 with
300 per group. Counts by group were 241, 232, 214 versus 299, 298, 300.
The updated Wilson 95% interval was 99.02–99.89% for these simulated trials.
The three failed stacks retained contact but missed the 4 mm XY requirement.
Seeds 41118, 42219 and 42297 ended at 5.76, 4.03 and 4.58 mm respectively.
The scored attempts include all retries within 700 ticks. The median was
394 ticks. Three initial releases had more than 2 mm of air gap. Two were
among the failures. Check transient observed joint lag before opening.

## Recorded data and operator checks

[Offline aggregates](stack-rigid/events.json) cover 24,883 measurements
in 100 released Stack episodes. The adapter produced a first approach in
97 cases, up from 96. Episodes 22, 49 and 94 lacked a reliable plan.
The test ends before a wrist reading or motion. The nominal grasp proxy
is 48.624 mm away in 3D at the median on 95 recordings. A change of joint
units alone cannot establish camera, tool or base alignment.

On 94 usable episodes, the same five-fold geometry and wrist diagnostic
at four frames before closing and four after release gave median XY
discrepancies of 2.587 and 4.231 mm. The 90th percentiles were 5.866 and
11.204 mm. On the 56-episode subset with multiple stable final front
detections the placement discrepancy was 5.602 mm against the initial green
center and 3.867 mm against the final red estimate at an assumed 45 mm
height. Visibility, demonstrations and the proxy assumptions affect those
values. No fitted offsets were loaded into the controller.

See the [V2 operator card](stack-v2/quickstart.md) for the measured-camera
opt-in. The launcher blocks named or marked offline fixtures and reports
predicted geometry at Check. A synthetic V2 run at 30 Hz recorded 390
state samples and 390 synchronized frame pairs with zero drops. The
overload test retained all numeric samples. No physical robot was used.
