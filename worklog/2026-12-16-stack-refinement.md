# Stack calibration and wrist refinement · 2026-12-16

Base 0ada3ca, [the same no-survey camera protocol](2026-12-16-stack-occlusion.md)
and [SAPIEN environment](2026-12-15-stack-rigid.md). The H20 and Apple
Silicon tracking modules have SHA-256
cbac532e37eecdbb7dfe768d32bc41731b004386613befb2e8870c3043c33ccc.
No hardware access, learned weights or privileged observations.

* On 73036 and 73099 the two high wrist measurements agreed to within
  0.21 mm. Their discrepancy with the initial center exceeded 1.5 mm,
  but at this distance projected to 1.346 and 1.490 pixels. Apply the
  1.5 mm test in table coordinates once. Preserve the eight-pixel upper
  limit, agreement between two observations within 0.5 mm, open-hand
  clearance, retry limit and descent checks. On 72197 use the same 0.90
  threshold for requesting the exposed-edge fit as for a clear start.
* On 62067 three wrist measurements were rejected. Small rotations
  shifted the edges in a close-up image. With a sufficiently broad contour
  and a small candidate pitch, permit a tightly bounded nuisance rotation
  to explain the edges. Require a 90th percentile residual of at most one
  pixel and agreement with the pitch model on translation within 0.8 mm.
  For this fallback update translation only. Keep the existing rules for
  genuine large pitch slips and missing visual evidence.

The [300 earlier starts](stack-rigid/retry.csv) improved from 299 to 300,
with median/p95/maximum errors of 0.788/1.936/2.813 mm. The [other 600](stack-rigid/retest.csv)
improved from 597 to 600 with errors of 0.800/1.860/3.187 mm. No lost
successes. All 900 completed withdrawal and one more second, including
three reseats. All 900 were used in development. They are kept separate
from later independent pairs. Four repeated sensor traces on the Mac
matched 162 waypoint phases and durations with a maximum target difference
of 2.15e-8 rad. New [unit checks](stack-rigid/check.py) include low
confidence, small rotation, view disagreement and the shift limit.

[Commands](stack-rigid/README.md). Local raw metrics, frozen code hashes,
and diagnostic measurement tapes are in `runs/stack16/bench8` under
runs/tuned*, fixed8.sha256 and runs/aftertape. The ordinary simulated
survey branch keeps the previous calibrated controller.
