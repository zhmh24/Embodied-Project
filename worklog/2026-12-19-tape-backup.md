# Lift and Sort when tape is unreadable, 2026-12-19

Base 08f556b on feature/stack-console-kit. The earlier desktop rehearsal
used visible stripes for the shared camera. Removing those pixels while
keeping the cubes caused both Lift and Sort to fail Check with zero stripe
samples. The standalone JSON trial did not exercise that alignment path.

## Lab workflow

Use the ZIP and START file for your station from runs/backup. Use a fresh
extraction and follow the Stack survey, review and activation procedure.
Close Stack. For an unchanged setup, launch one GUI at a time with
`python field_241/bench.py lift lift1 --stack round1` or
`python field_241/bench.py sort sort1 --stack round1`.
Substitute the correct station and session. Check readiness before Run.

The four measured red cube locations in the Stack survey establish the
camera projection. Two other locations test it, each within 3 mm.
The tape normally refines that projection. If too few samples are
available, the launcher can keep the approved projection. It records
camera_fallback with the profile version, check errors, tape failure and
offsets for remaining stripes. This is limited to --stack. The independent
--camera route and Stack policy retain their existing behavior.

The fallback requires the same camera and right follower binding, a
verified active raw profile and both check errors within 3 mm. A Run may
use the backup only after a Check on that profile without an applied pose
correction. A failed pose fit or inconsistent shift still propagates.
For an incomplete rectangle the wider stripe search rejects a median
offset above 1.8 px with at least three samples on a stripe. These are
engineering thresholds. No detections cannot establish that the mount is
unchanged. Large offsets outside the search windows can also go unseen.
Repeat calibration if the mount or base has moved. The measured Stack
region does not establish accuracy throughout the Sort workspace.

## Offline regression

Use the [three-task commands](2026-12-18-three-benchmarks.md) with
runs/backup in place of runs/three, the same dependencies and fixtures.
The harness tests real controller and adapter code with synthetic images,
state feedback, temporary profiles and mock devices. It checks normal
alignment, missing tape without a backup, a missing stripe, three stripes
shifted 10 mm, complete tape loss, and a standalone camera. Check the
events by operation id. Compare the arm and target of each command_sent
in the first two runs. Keep device logs and generated ZIPs outside Git.

Both Linux station kits passed all three harnesses and all 1,500 manifest
entries per ZIP verified. With the same scene and unchanged camera, removing
all stripes preserved 210/210 Lift and 1,846/1,846 Sort mock arm and target
pairs exactly on each station. The missing-evidence and 10 mm shifted-stripe
cases were rejected. Stack retained its 18-sample startup checks. No
physical success rate or tolerance to unobserved camera motion is inferred.
