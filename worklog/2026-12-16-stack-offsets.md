# Stack geometry recovery and calibration · 2026-12-16

Fast-forward from dd5b84f to f5ddfc7. The [original branch report](2026-12-16-geometry-recovery.md)
describes the opt-in version. In calibrated geometry with rigid_tracking,
cross_view and encoder_contact (implicit with rigid tracking), absent
geometry_recovery now means all three enabled. An explicit object keeps
its own settings, including {} to disable all three. Feedback, fusion and
non-Stack policies retain their original dispatch. Use Stack lab ready
to inspect settings. Use tracking --robust to enable auto_table.

When active_view and auto_table are enabled, Stack can retry a rejected
table fit using a wider stripe search. It excludes scans touching colored
objects and checks held-out residuals separately on all four lines. A
manual XY correction bypasses this fallback. The original narrow fit
is still tried first. No persistent camera files are overwritten.

For active_view the auto_base_height flag defaults to auto_table. Two
open-jaw wrist observations above 55 mm, separated vertically by over 6 mm,
fit the projected 30 mm cube against RGB edges. A limited yaw refit handles
front-view quantization. Require agreement within 0.65 mm in 3D, a
well-conditioned fit and small edge residuals. Apply only 1.5–5.6 mm
apparent height corrections, then replan and recheck the approach.
A large common apparent error above 6 mm stops the pickup. Other uncertain
fits keep the ordinary checks. Each episode begins with zero offset.
The estimate is relative to the table and includes any systematic wrist,
cube-size or kinematics error. Validate the physical setup before use.
Set auto_base_height to false to disable the estimate. Logs include
base_height_mm. This does not estimate a general tilted base.

## Offline results

[Per-trial CSV](robust/stack-offsets.csv). V2 normalized adapter, raw front
lens warp, recorded Stack profile, revised wrist model and Linux SAPIEN
worker. Simulated RGB and measured joints only. The simulator applies
the perturbations. The policy receives no domain, seed or object pose.
Success requires a valid terminal state after withdrawal and 30 extra
ticks, no stop or invalid contact, within the 700-tick budget.

| Paired trials | f5ddfc7 with all three on | Updated |
|---|---:|---:|
| Nominal | 4/4 | 4/4 |
| Camera X rotation ±2 degrees | 0/8 | 8/8 |
| Root height ±3 mm | 3/8 | 8/8 |
| Root height ±5 mm | 0/8 | 8/8 |
| Six previously failed mixed layouts | 3/6 | 6/6 |

Same initial objects and perturbations. Mixed was selected for failures
under dd5b84f. All other paired conditions reuse four layouts. Additional
seeds 182100–182105 gave 22/24 combined rotation and height, 6/6 nominal
and 5/6 mixed. The additional set informed the color exclusion, so it
is a regression set. All three remaining misses involved 182105 with
insufficient initial red localization before motion despite accepted tape.
These small suites do not reproduce the 1,792-trial campaign.

The original adapter first-action audit on released RGB and joints
gave Lift 50/50, Stack 98/100 and Sort 99/100. No subsequent real
actions were tested. Synthetic support checks now distinguish contact
lasting through settle from a transient that must not authorize release.

## Repeat

Use the environment in [paired tests](2026-12-16-stack-modes.md).
The original run used an isolated worker applying the same root and
rotation changes. Single-host equivalent with SAPIEN and V2 scripts:

```sh
export PYTHONPATH=".:${CONSOLE}/scripts"
python -B -m worklog.robust.check_recovery -v
python worklog/robust/run.py stack runs/offset-axes --raw --auto --feedback --domains nominal cam2 cam-2 z3 z-3 z5 z-5 --seeds 181000 181001 181002 181003
python worklog/robust/run.py stack runs/offset-repeat --raw --auto --feedback --domains mixed --seeds 170007 170027 170040 170041 170042 170047
python worklog/robust/run.py stack runs/offset-combined --raw --auto --feedback --domains nominal mixed cam2z5 cam-2z-5 cam2z-3 cam-2z3 --seeds 182100 182101 182102 182103 182104 182105
```
