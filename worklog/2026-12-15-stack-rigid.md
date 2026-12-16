# Stack grasp tracking · 2026-12-15

Base 2617a33. [Commands, evaluation and paired CSV](stack-rigid/README.md).
The H20 sandbox used the team's public 085d588 source plus a runtime front
pose, home rescan, green fallback and the changes described here. The tracking
module's SHA-256 was c56dde97351ddbf9c72622740605e31b804a4d9cfa9fae1d490bab203593c09a
in both environments. The scoring module was byte-identical. Public runtime
and local CLI agree on the camera, rescan, wrist compensation, single release
and 28 mm high, 21 mm horizontal grasp reference. Replayed the 72 prior starts
and matched 19,21,21 of 24. No local course data uploaded.

Environment was Linux x86-64, Python 3.13.18, SAPIEN 3.0.3, Gymnasium 1.2.3,
NumPy 2.5.5, SciPy 1.17.0 and Pillow 12.1.1. Course SO-101 URDF SHA-256
5c9544efb6ebb38f65301635e6a96d7e8e1233447d29254be511150b85eb8415.
No learned checkpoint. Full evaluator JSON and diagnostic traces are in
ignored runs/stack16/runs under before and after followed by first seed.

On the development starts 10000–10059, 10100–10159 and 10200–10259 (nominal,
+2/-2 and -2/+2 mm), the old method passed 160/180. With the original
post-close transform held fixed, 178/180 passed. Fitting only wrist
translation also passed 178/180, reducing median XY error from 1.536 mm
(fixed transform) to 0.526 mm. Selecting the clearer support and requesting
one home rescan improved that to 179/180. The last miss had a partly covered
front outline during calibration. A complete initial silhouette now qualifies
as a front reference when both high wrist measurements agree. The usual
grip, descent, support, settling and release checks still apply. Simulator
poses were logged only by the diagnostic harness.

The first paired test used 200 new scenes per condition, each run with both
policies. Success requires support, no jaw contact, at most 4 mm center
error, 2 mm height error, 8° tilt and bounded speeds for 15 consecutive
steps within 700 steps. Scores on starts 12000, 12300 and 12600 were
171/200 → 199/200, 180/200 → 200/200 and 165/200 → 199/200.
Overall 516/600 → 598/600 with 83 gains and one regression. Median XY
error 1.366 → 0.429 mm, p95 6.349 → 0.912 mm. The two remaining misses
were 12130 and 12656, with wrist-relative pitch changes around 11° during
transport. Smooth joint ramps alone did not resolve either one.

The new default applies only to simulated RGB Stack with the recorded front
profile. Use --no-rigid-tracking to repeat older runs on this profile.
No hardware trial.
