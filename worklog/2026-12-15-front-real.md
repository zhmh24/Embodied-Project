# Recorded front views · 2026-12-15

[Field instructions](front-real/README.md) · [Paired trials](front-real/results.csv)

Source data are the released eai videos, episode timestamps, joint samples,
reference undistort.py and measured table widths represented in lift.py.
Coordinate origin is the right base. +X projects down and +Y projects right.
We keep the reference focal lengths, principal point and tangential terms,
fit two radial coefficients and a rigid pose, and set k3 to zero. Black stripe
centers constrain pose on one plane only. Pose, focal length and assumed
table dimensions can compensate for one another. Do not interpret the fitted
translation as a measured height. Front only, wrist calibration not estimated.

Fit on median initial frames 0–9 per task plus 50–59 for late Sort.
The tape recognizer classified Sort 0–48 and 49–99 separately. Median unsigned
line errors in pixels were 0.65 for Lift 40–49, 0.82 for Stack 90–99,
0.97 for Sort 40–49 (mixed views, worst sample 43 px) and 0.61 for
Sort 90–99. These are line residuals, not physical localization errors.
The recording profiles are opt-in. New raw frames must match tape positions.

## Offline tests

From the repository root with course assets and V2 console installed, set
DATA to the extracted eai directory and CONSOLE to robot_console.

```bash
export PYTHONPATH=".:$CONSOLE/scripts:$PYTHONPATH"
python worklog/front-real/frames.py "$DATA"
python worklog/front-real/fit.py
python worklog/front-real/check.py
python worklog/front-real/audit.py
python worklog/front-real/adapter.py "$DATA"
python worklog/lift-sort-v2/check.py
python worklog/stack-v2/check.py "$(dirname "$CONSOLE")" "$DATA/stack"
```

Fit regenerates front_profiles.json. Audit counts color estimates inside
the nominal workspaces, Lift 50/50, Stack 100/100 and Sort 99/100. Sort
episode 98 has red on the tape. The original axis-aligned Sort detector
and fixed exposure tape matching gave 64/100. The replacement fits a
rotated silhouette and uses adaptive brightness for tape detection.
Stack first-action generation improved from 53 to 90 of 100 by filling
letter holes in the dominant red region and testing two contrast masks.
It rejected episodes 3,22,31,44,46,49,70,87,92,94. Lift and Sort generated
50 and 99 approaches respectively. This is an in-sample diagnostic on
observed resets. No new motion was executed. Adapter uses the course virtual
encoder spans and an unused wrist placeholder for the first action. No
claims about subsequent wrist guidance, correctness of grasps or hardware.

## Simulator

Linux H20 SAPIEN, public base 085d588 with the same camera transform set
at runtime, measured against the saved extrinsics. No local source upload.
Only the front camera changes in the simulator. It renders the rectified
pinhole view, using the simulation controllers, not the V2 motor adapter.
Reproduce with the committed CLI from this revision.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for view in lift stack sort sort_late; do
  task=${view%_late}
  python -m track1.evaluate_$task --front-rgb --front-profile "$view" --seeds $(seq 7600 7623) --out runs/view${view}7600
  python -m track1.evaluate_$task --front-rgb --front-profile "$view" --seeds $(seq 7700 7711) --out runs/view${view}7700
  python worklog/front-real/perturb.py "$task" --front-rgb --front-profile "$view" --seeds $(seq 7700 7711) --out runs/biasview${view}7700
done
```

Omit --front-profile for old views. Use --cross-view for the Stack wrist
ablation. Results.py reads batches under runs/front-real/runs and checks
initial poses. Stack 7600–7623 passed 22/24 with either wrist setting.
With a +2,-2 mm camera shift on 7700–7711, Stack fell from 10 to 5 of 12.
Cross-view alone recovered to 8/12. A separate correction using the
rendered red centers at 7600–7603 and residual.py produced a remaining
+0.04057,-0.05974 mm shift. Substituting this in perturb.py yielded
8/12 under the default controller. Contact outcomes still changed despite
small remaining errors. The twelve scenes cannot establish reliability.
