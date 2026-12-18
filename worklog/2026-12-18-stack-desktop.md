# Stack desktop kits, December 18

Base commit `07d2110` on `feature/stack-dual-stations`. Changes and checks are on
`feature/stack-console-kit`. Local deliverables live in `runs/desktop/`.
Keep course model files, lab scripts, wheels and generated ZIPs out of Git.
Use START_241.txt or START_233.txt from the same build as the corresponding archive.

## Build

Use the corrected SO101 directory specified by required_assets.json. From a clean output directory
run these commands in the worktree with Python and pip.

```bash
python -m pip download --no-deps --only-binary=:all: --platform manylinux_2_27_x86_64 --platform manylinux_2_28_x86_64 --python-version 3.12 --implementation cp --abi cp312 --dest runs/wheels scipy==1.17.0
python stack_field_kit/build.py --lab --model ../blocks-final/track1_details/track1_reference_scripts/assets/SO101 --scipy-wheel runs/wheels/scipy-1.17.0-*.whl --output runs/desktop
```

Use an explicit wheel path in PowerShell. The builder checks its SHA-256 and the model
hashes. Lab mode replaces the original joint_units imports in the assembled kit only.
The lab console's normalized_scale multiplies the first five motor spans by
360 / 4095 / 200 and keeps the jaw in percent. The bridge reads the actual scales,
checks the driver signature and passes the scales to geometry. Live limits come from
student.policy. The separate rehearsal uses reference limits and temporary offline profiles.
Bundled SciPy is used only if unavailable on CPython 3.12 Linux x86_64. The course
environment still supplies NumPy, OpenCV, Tk, Pillow and the device software.

## Verification

Run separately for both station numbers in a Linux shell. The local console and
adapter were copied from hz01. Their supporting device modules and student policy
are simulated in the harness. No camera workers, Tk window, bus, holds or physical
command writes are exercised. The emulated joint observation stays fixed for eight
ticks to inspect the targets. This measures startup only.

```bash
export OPENBLAS_NUM_THREADS=1
for station in 241 233
do
    python -m zipfile -e runs/desktop/field_${station}_lab.zip runs/desktop
    python -B runs/desktop/field_$station/field.py rehearse
    python -B stack_field_kit/check_lab.py --kit runs/desktop/field_$station --console ../local/robot_console_lab.py --adapter ../local/policy_adapter_lab.py
done
```

WSL Ubuntu 22.04, Python 3.12.9, NumPy 2.2.5, OpenCV 4.11.0, Pillow 11.2.1,
kit SciPy 1.17.0. The helper modules for OpenCV and Pillow were in runs/linuxdeps
on PYTHONPATH. The full rehearsals passed on both stations including 39 samples,
activation and rollback, 12 replacement samples, first actions and four negative cases.
The quick harness used simulate(400, [.4, -.7, -.4, -1.6]) and exposure noise seed 241.
Both accepted the startup arguments, checked the submission through the lab adapter,
refused premature and repeated Run, and produced eight finite targets with a change
from the starting position. 241 used 22 samples including v1 and v2 and reached approach.
233 used 20 and reached unfold. A separate 233 trial with a frozen front image stayed
in ready pending a fresh image. Local logs are runs/desktop/trial{241,233}.txt and
runs/desktop/rehearse{241,233}.txt. On Windows with TRACK1_TEST_URDF and
TRACK1_CORRECTED_URDF set to the packaged model, unittest discovery for test_stack*.py
passed 13 and skipped 11 requiring original V2 console files.

The observed 241 spans alone cannot verify the full signature. Check doctor, camera
roles and physical clearance on site. Confirm staff can support manual sampling before
using the guide. Keep the launcher open for the whole session. Reopening needs a new survey.
No automatic reset, torque release or run. A successful Check is valid once for 120 seconds.

## Separate collection and enhanced calibration

Follow-up to `05ee8ef`. Use the same build and test commands above with
`runs/enhanced` in place of `runs/desktop`. The new START files use three
commands in terminal B while terminal A keeps the same console open.

```bash
python field_241/field.py collect round1
python field_241/field.py fit round1
# Inspect report.json and review.png before requesting activation.
python field_241/field.py activate round1
```

Substitute field_233 on 233. Collection defaults to quick mode and resumes from
sessions/round1/progress.json and frames/. Fit reads only the accepted samples
and writes a candidate profile, report and overlay under versions/. If more
independent points are needed, run collect again and repeat fit. Activation
requires manual APPLY. The original guide still supports the combined procedure.
Keep the camera, base, ports and session unchanged. A new console session still
requires a new survey. The table alignment routine starts with world_to_camera.
It does not recover the initial camera pose from unregistered tape alone.

Both Linux package rehearsals passed. The lab harness drove the actual collection
and fit functions with a synthetic Check in place of waiting for human input.
Both recovered after interrupting at five accepted samples, rejected an incomplete
fit and blocked Run after collection and again after fitting. 241 requested only
v1 and v2 after its initial 20 samples. 233 accepted 20. Both produced eight
finite targets in the mock controller after activation and a fresh Check.
Logs are in runs/enhanced/trial{241,233}.txt and runs/enhanced/rehearse{241,233}.txt.

## Check before collecting

Follow-up to `a79ce62`. Use the build and test commands above with
`runs/check-first` as the output directory. See the updated START files.
Open the GUI and click Check readiness first. The lab GUI requires a successful
Check before Run. Without a measured profile the existing policy can only
return the current position during Check. The launcher records no survey
sample on this attempt and does not send an action. A fresh session lacks
an approved front camera pose. Existing active sessions use normal preflight.

Terminal A and sessions/round1/check_report.json show the last readiness
attempt. The report lists the four profile sections together because they
are activated together. Camera contours are visibility hints only. The
report cannot select a mode, modify a profile or authorize motion. Read it
again with status. Staff and operator control the actual survey and motion.

When calibration is needed use collect round1 --full in terminal B for
17 contact, 4 gripper, 6 alignment, 6 front and 6 wrist samples. Additional
verification may be requested. New collect sessions default to full. Use
fit and activate as above. Keep the session open and Check again after Reset.

WSL Linux 3.12.9 with the same simulated setup passed both 39-sample
console trials. The harness checked an initial attempt with no samples,
wrong lighting settings, mismatched motor offset, interrupted collection,
an inactive candidate, activation and Check. The mock controller emitted
eight changing targets with the report removed and refused a second Run.
Logs are runs/check-first/trial{241,233}.txt. Windows 3.13.2 passed both
rehearsals and the optional --quick integration trials (22 and 20 samples).
See rehearse{241,233}.txt and quick{241,233}.txt in the same directory.

## First-run estimates and verification

Follow-up to 24761ec. Rebuild as above with output runs/first-run. Both kits
include the existing station joint zeros, table height, lens and wrist mount
priors. Initial gripper width comes from the Dec 16 candidate median for
241 and the powered carry prior for 233. The hardware path still requires
fresh empty/loaded readings. Do not use demo_jaw to populate a survey.

The first Check reads raw RGB and verified right follower settings. It
tries the local camera_views.json front.observed corners and then the
station-specific saved hint, available only for 241. Assume TL TR BL BR
of the inner central tape opening. On 241 the Dec 17 points give a camera
height of 386.64 mm and 2.37 px maximum undistorted reprojection residual.
These are in-sample values. No independent reference confirms the identity
of the corners. A successful current tape fit takes priority. Use the tape
detector's own 330 px focal length for rectification, then the station's
520 px rectified intrinsics for cube localization. The model projects
the nominal tape and estimates block XY and finger clearance when possible.
estimate.json and estimate.png are for inspection only. They cannot authorize
motion. The final report compares any initial pose against the contact points.

The optional collect round1 --station-prior path starts from stored joint
zeros and table height. No new parameters are fit to the height checks.
Require two bare contacts at least 45 mm apart in reach with height error
at most 1 mm, plus six block contacts within 1.5 mm. Keep the four jaw
samples and existing six-position camera fit with two held-out checks.
The same six cube contacts serve both height and camera verification.
The 18-sample count assumes both cameras see each block during the wrist
capture. In the same unchanged session, collect round1 --full adds the
remaining 15 joint samples and retains the paired images. Fresh full
surveys remain the default. Review, activation and readiness are unchanged.

For each extracted kit run check_lab.py as above with --station-prior,
--upgrade, --quick or no flag. Logs are runs/first-run/{prior,upgrade,quick,full}{241,233}.txt.
On Linux Python 3.12 both station-prior trials passed with 18 samples and
eight finite mock Run targets. The matching synthetic trial used zero
injected drift. A separate 3 mm table shift failed verification. In the
synthetic tape scene the live result replaced a deliberately stale file
and both recovered cube centers were within 3 mm. In the no-tape fixture
with a different camera position, 241's saved estimate differed from the
six simulated contacts by 127 to 154 mm. This is a mismatch test, not an
error measurement on hz01. Windows Python 3.13 passed upgrade (33 samples),
fresh full (39 each) and quick (22 for 241 and 20 for 233) console trials.
No motor targets were sent. These tests evaluate initial integration only.

## Estimate-only pickup planning

Based on 092f302. Use the same build command with output runs/planning.
Check readiness now tries the shared Stack pickup planner using the estimated
arm and camera geometry when both cubes are detected. The report records
rejections or minimum modeled finger heights by phase. It never exports
waypoints, authorizes motion or changes the hardware calibration path.
The preview samples the nominal V2 rate-limited joint sequence and midpoints.
It omits payload, tracking error, visual corrections and final placement.

Both packaged stations passed check_lab.py with --station-prior on Linux
Python 3.12 and the full procedure on Windows Python 3.13. Logs are
runs/planning/prior{241,233}.txt and full{241,233}.txt. In the synthetic
live-tape fixture the lowest sampled finger heights were 19.94 mm on 241
during closing and 14.79 mm on 233 during unfolding. These figures describe
the synthetic scene only. Both tests rejected an out-of-range start in the
preview. The existing Check and Run authorization tests remained unchanged.

## Codex session log

Based on 4d4f7e1. Use the same build commands with output runs/feedback.
The session launcher appends UTF-8 JSON Lines to
`field_241/sessions/round1/events.jsonl` or its 233 equivalent. Substitute
the actual session name. START_241.txt and START_233.txt include a PowerShell
copy command. Substitute the lab host for STATION_233_HOST. The file stays
on the lab PC until copied. No console script or original log is changed.

Each operation has an id, start and end event. Read the last end event
for a given op and follow its id. The original console payloads are under
event=console, data. They are batched, so sort by ts for cross-source timing.
The bridge also logs readiness, phase/reason changes, camera repetition,
joint target and encoder changes, gaps and exceptions. An encoder change
means a difference above 0.2 degrees on at least one of the first five
axes. This is a reporting threshold only. Gripper percentages are separate.
Driver returns do not prove movement. Logger errors cannot authorize motion.
A process killed before flushing may lose its last batch. Failures before
session creation and GUI clicks that never reach the controller are outside
the session logger.

For each station run the same check_lab.py test with `--station-prior`
and `--log runs/feedback/mock241.jsonl` (substitute 233). Both packaged
Linux 3.12 trials passed. Windows 3.13 full trials passed with the same
arguments except omitting --station-prior and writing full241.jsonl and
full233.jsonl. Parsed all four simulated logs independently. Observed
no_active_profile, check_required, check_expired, seven returned targets
with unchanged mock encoders, and the extra 233 frozen-image hold test.
The harness interrupts the eighth send deliberately. No physical writes.
