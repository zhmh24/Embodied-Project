# First task movement — decision list, December 19

Scope covers Lift, Stack and Sort on the two station kits. A successful
start requires a task-directed change in the arm target and corresponding
encoder feedback. Reset, torque enable, holding the initial pose and a
gripper-only change do not count. Check readiness itself never moves the arm.
The console can enable Run after checking only the first prediction.

## Decisions for the team

The team chose to allow an estimated camera pose on the first attempt and
verify later if needed. See the [saved view tests](2026-12-19-saved-view.md).
For automatic attempts see the [current retry behavior](2026-12-19-startup-retries.md).
The table below records the original failure analysis. Quality problems
should trigger another estimate or plan. Record an unsuccessful attempt
if the underlying task still fails. The measured routes are separate.

| ID | What can prevent the first movement today | What could recover it |
|---|---|---|
| 1 | Neither live markings nor usable saved corners give a camera-to-desk map. | All three first attempts now try the live outline, separate stripes, then the local front corners. Station 241 also has a bundled historical view. If none work, use a measured map or the optional Stack survey. |
| 2 | A map exists but the camera, base, station, profile or raw view differs. Several visible stripes may disagree with the saved map. A correction applied during Check may be unavailable during Run. | Verify fixed landmarks in a fresh view or measure again. The current code cannot tell a physically shifted mount from some changes to the tape. |
| 3 | The policy cannot locate the red cube for Lift or the first Sort pickup, or both cubes for Stack. Examples include glare, an obscured cube or ambiguous colors. | Alternate image processing and more fresh frames. Some contour and oriented-cube retries are present. A completely hidden target needs another observation. Green is needed later in Sort. |
| 4 | A detected center is outside the allowed pickup area or the measured Stack region. | Re-estimate the position and uncertainty with another view. A truly misplaced target needs another layout or a separately verified reach plan. |
| 5 | Stack sees unstable positions. | Automatic Run recomputes the start using current positions. Changes over 4 mm are logged. Folded starts can confirm the current positions using two more matching frames from the last five. |
| 6 | Stack sees invalid, repeated or unsettled images, including a wrist image. The camera can still have a fresh timestamp. | Retry fresh samples and distinguish a stationary scene from a stalled source. A dead camera cannot supply evidence. |
| 7 | The active station, follower signature, gripper range or modeled joint positions fail the policy's own checks, even when the console recognizes the device. | Load a matching measured profile and reconcile the readings. Do not guess joint directions or spans. |
| 8 | Stack starts folded outside the modeled unfolding range, or the two cube centers are less than 45 mm apart for that maneuver. | Automatic Stack tries multiple elbow endpoints. A measured profile retains the 16 degree arc. |
| 9 | Initial or sampled table, shoulder, block or Sort inter-arm clearance fails. Sort needs the green obstacle location before approaching red. The nominal left home can fail at the handoff. | See [three-task clearance](2026-12-19-three-task-clearance.md). Check events.jsonl for the failed arm and phase. A block hint is for a fresh Check after staff placement. Refer home discrepancies to staff. |
| 10 | No feasible first pickup or joint command is found within reach and joint limits. | Try alternative grasp directions and approach poses within the measured limits. |
| 11 | Stack Check is older than 120 seconds, has been consumed or the profile has changed. | Refresh the observation and perform a new Check. Current software requires the operator to recheck. |

## On-site joint diagnosis

The team will review starting joint discrepancies on site. Keep the session's
events.jsonl and search for joint_limit. The arm, phase and source identify
the reading or proposed target. Compare console_deg, model_deg, lower_deg,
upper_deg and excess_deg. Stack jaw fields are in percent. Record the actual
station and starting pose before changing calibration. A limit rejection
does not identify the cause of the discrepancy.

The local kits in runs/joint-log use c24525f plus this diagnostic change.
Repeat the [three-task build](2026-12-19-three-task-clearance.md) with that
output folder. For each unpacked kit run check_bench_clearance.py --kit KIT
and check_lab.py --station-prior --first with the lab fixture arguments.
On 241 the Lift and Sort tests replayed reset indices 9, 10, 13 and 61.
Stack replayed index 9 through the mock console with zero writes on rejection.
The recorded shoulder_lift exceeded the effective lower bound by 3.912
degrees in that example. The bounds and motion decisions are unchanged.

## Other ways to get no motion

These are dependencies or faults to address before the run. They are not
policy choices to override. This is a source audit, not a proof against new bugs.

- The project may not start or load. Examples are a wrong station ZIP,
  missing runtime, missing display, incompatible lab adapter, unwritable
  session directory, existing session name or damaged package. A launch
  failure before session creation may leave no session log.
- The GUI does not dispatch Run if stopped, busy, switching devices,
  waiting for a policy edit to be applied or lacking successful readiness.
  The selected task, submission, normalization, lighting and alignment must
  match the launcher. An unfinished Stack survey leaves motion disabled.
- The console needs the configured serial ports, matching saved follower
  calibrations, working position mode, valid readings and a valid starting
  pose. Sort depends on both arms even though red moves first.
- Every required camera must deliver a fresh frame. The audited lab console
  rejects samples more than 0.4 seconds old. The policy may also reject the
  format or a view that has been cropped or transformed.
- Invalid actions, a timeout, a software exception, a stop request or a
  communication error can interrupt execution before the first change.
  Actuator faults or mechanical obstruction can also prevent motion despite
  accepted commands. Logs distinguish accepted targets and measured changes.

## Tape decision and verification

Base ffede91. The earlier backup handled missing stripes but could still
reject a single crooked edge. In the updated --stack route, if alignment
fails, three well-supported stripes agreeing with the measured camera
allow a fourth damaged edge to be ignored. This uses the saved pose.
For each supporting stripe, at least 21 or 12 samples depending on the
axis must be visible and the 90th percentile offset must be within 1.8 px.
These thresholds are engineering choices. The fallback still accepts
complete tape loss with an unchanged approved setup, as in the earlier kit.
Multiple conflicting edges cannot establish that the setup is unchanged.
The separate --camera option has its own file settings. A recorded view
or automatic alignment in that file may require tape. Stack uses measured
cube placements for its active map. Its tape preview is informational.

Run the [three benchmark checks](2026-12-18-three-benchmarks.md) with
runs/first-motion as output. The Linux test uses the lab controller and
adapter, mock devices, simulated joint tracking and synthetic images.
Compare the first three Run operations by id for normal tape, a crooked
edge and no tape. A fourth Run uses a standalone camera file. These runs
do not test field lighting, latency or actual mechanical reach.

All six Linux trials passed on the two packaged stations. Each manifest
verified 1,500 files. For each station, the simulated target and arm order
matched exactly across normal, crooked and absent tape for 210 Lift commands
and 1,846 Sort commands. Three stripes shifted by 10 mm still produced a
rejection. The Stack trials covered startup and refusal paths, including
the initial lack of an active profile. No numbered decision has been assumed.
