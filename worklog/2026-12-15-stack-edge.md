# Stack printed-cube edge check · 2026-12-15

Based on 0a71c36. No arm or simulator access required. The [source data and
native joint convention](stack-calibration/real-data.md) are unchanged.
See the [commands](stack-rigid/README.md) and [replay aggregates](stack-rigid/events-edge.json).
The controller change applies only at initial localization with both
`recorded_view="stack"` and `rigid_tracking=true` in the V2 camera JSON.
Other tasks and earlier successful branches are unchanged.

When the existing fits fail, try one inward pixel on the printed red
silhouette. Require a second fit with a broader mask, accounting for at
most two edge pixels. Retain the original geometric acceptance tests and
require the centers to agree within 1 mm and the headings within 0.05 rad
modulo 90°. Check the unmodified printed mask against the projected cube
with a minimum intersection over union of 0.80. The initial seed must be
nearby. The guard checks on approach still apply.

On 63 projected poses with a one-pixel color fringe the center errors
had median 0.159 mm and maximum 0.398 mm. The half-covered versions gave
zero accepted poses. This synthetic test has ground truth. The recordings
do not. Episode 94 yielded five estimates over the first five frames,
with peak-to-peak XY ranges of 0.094 and 0.461 mm and heading span
0.0027 rad. The occluded 22 and 49 stayed rejected on all five frames.
These three cases guided development. Consecutive frames are correlated.

On the original 100 recorded starts the V2 adapter returned a first
approach for 96 with original settings, 97 at the transfer revision and
98 here. The test supplies a blank wrist before any wrist measurement
is requested. No closed-loop robot outcome can be derived from it.

The newly accepted recording adds one sample to the contact proxy audit.
Across 96 event pairs the uncorrected median 3D grasp discrepancy is
48.615 mm. Using five folds on 95 episodes with usable wrist observations,
the early and late free-jaw proxy discrepancies are 2.625 and 4.176 mm
in median XY, with 90th percentiles 5.784 and 11.213 mm. The 56-recording
stable subset is unchanged. These quantities combine human grasp choices,
timing and model errors. No learned calibration has been deployed.
