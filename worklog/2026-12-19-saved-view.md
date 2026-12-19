# First attempt with a saved camera view, December 19

Branch feature/stack-console-kit, based on ed62a72. This supersedes the
requirement for visible references in the [previous workflow](2026-12-19-estimate-first.md).
Use the two station ZIPs and matching START files in runs/saved-camera.
Commands are unchanged. Keep the packages and course materials local.

## Camera assumption

On automatic first attempts for Lift, Stack and Sort, try live tape and
separate stripes first. If neither fit works, use front.observed in the
lab project's calibration/camera_views.json with the station lens model.
The four points are assumed to be TL, TR, BL, BR of the central opening.
An unlabelled file is assumed to belong to the installed rig. A file
explicitly labelled for another station is skipped. Only 241 has a bundled
backup, the hz01 corners supplied December 17. The wrist priors are unchanged.

The 3.5 px per-corner limit checks fit to the stored points only. A stale
pose can pass that test and miss a block or send the gripper to the wrong
place. With fewer than three supporting stripes, use saved_corners only
when no measured stripe conflicts. Explicit reference positions still
have to match. A 4 mm Check-to-Run drift limit compares available maps.
It cannot detect physical drift when both reuse the same saved points.
Keep the console Check, operator clearance review and existing motion limits.

Each session's events.jsonl records camera_fallback with origin and
live_verified=false. Stack stores first_run_camera.json for the first
estimated Run that sent commands. The optional fit in that same session
and device binding compares the projection against six measured positions.
Read initial_front_error_mm, initial_front_source and initial_front_run_id
in report.json. Without the snapshot, a preview may be compared instead.
The comparison does not activate a measured profile or validate the wrist.

## Reproduction and results

Follow the [build and harness recipe](2026-12-19-estimate-first.md) with
runs/saved-camera. Both ZIP manifests verified 1,501 files each. Use
check_lab.py --first and check_bench.py TASK --first for first attempts.
Use check_lab.py --station-prior for the 18-sample path and check_lab.py
without either flag for 39 samples. Keep --kit, --console, --adapter and
--log as in the [three-task notes](2026-12-18-three-benchmarks.md).

On Linux Python 3.12, both station kits passed using the lab controller,
synthetic frames, fake devices and feedback, and the substitute Lift loop.
With tape absent and local synthetic corners, both reached Stack approach,
Lift right_lift (210 mock returns) and Sort left_park (1,846 mock returns).
Stack also reached approach using only the bundled 241 view with matching
synthetic pixels. The 233 kit rejected a missing map. Tests covered an
injected 5 mm stripe conflict, reference mismatch, camera shift and loss
of the blocks. Match Run IDs to camera_fallback in firststack*.jsonl.
The last Run is intentionally blocked during survey. The approach tests
stop early by design. These checks measure startup and command flow only.

Windows offline regressions passed for Lift and Sort and both Stack
survey modes on each station. Each Stack fit compared a synthetic first
Run snapshot to six reference positions, all within 3 mm in these fixtures.
See enhanced*.jsonl, fullstack*.jsonl and matching text logs locally.
