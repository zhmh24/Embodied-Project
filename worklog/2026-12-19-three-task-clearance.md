# Lift, Stack and Sort clearance checks, December 19

Built from 13faa40 plus the changes in this commit on feature/stack-console-kit.
The local kits are in runs/three-task-clearance. Use START_241.txt or
START_233.txt and the matching ZIP. The lab console and adapter stay unchanged.
Use a new session name. Check reads the current state without sending commands.

## Operator notes

For Lift and Sort, look in the session events.jsonl for clearance_model,
clearance_route, clearance_rejected, placement_hint and no_clear_path.
A route lists the side, phase, chosen elbow adjustment, minimum modeled gaps
in mm and reasons for rejecting earlier choices. Zero degrees means direct.
If a blocked right approach has a feasible example layout, last_check.png and
last_check.json mark proposed centers on the rectified front view. The hint
checks an example right approach only. Have staff secure the rig before changing
the layout and repeat Check. See the [decision list](2026-12-19-first-motion.md).

The console mean homes are examples of **blocked** starts. On 241 the mean
Lift and Sort right poses fail the shoulder bound. The mean Sort left pose
fails the desk bound on both stations with the nominal left model. A right
approach can pass and the later left approach can fail. Moving cubes cannot
fix a disagreement about arm geometry. Review the actual readings, joint
map and physical pose with staff. No substitute encoder reading is injected
into the lab policy.

## Implementation

- The shared SO-101 model checks the hand, camera mount and moving jaw against
  the table, shoulder and non-contact cubes. When a single convex hull is
  inconclusive, it tests individual URDF collision parts against each other.
  Every pair has to clear a separating plane. No clearance threshold was
  relaxed. Stack retains its [unfold checks](2026-12-19-stack-segment.md).
  Its later grasp and placement controller has no new per-command guard.
- Lift and Sort try the direct approach and up to nine staged elbow routes.
  Each candidate replays the independent axis speed limits. Sort synchronizes
  the joints on the way back to avoid folding the elbow early. It checks
  per-link bounding boxes against the other arm, assuming parallel bases
  separated by 358 mm. The first approach also needs a green location.
  The model uses the planned delivery center for the released cube at park.
- During Lift and Sort, sample each measured-to-command segment, including
  its midpoint, at up to 0.375 degrees per interval on the first five axes.
  Recheck changed console-limited targets before returning them to the loop.
  Reuse an identical check only for the same phase, observations, commands
  and centers. Minimum gaps are 5 mm desk, 0.8 mm shoulder, 8 mm block and
  8 mm between arms. A failed segment raises before sending the next command.
  The policy does not command a retreat or release torque.
- The lab wrapper uses the same per-arm conversion for measurement, IK bounds,
  geometry and command output. Explicit maps take precedence. Matching right
  follower spans select the station joint and jaw priors unless overridden.
  The left arm defaults to the nominal V2 model and synthetic jaw curve from
  worklog/robust/run.py. The Lift and Sort desk plane remains at base Z zero.
  Matching spans alone cannot verify offsets. The underlying standalone policy
  keeps its original conversion and stepping defaults.
- Sampling cannot guarantee continuous physical clearance. The checks do not
  model the payload sweep, every self-contact, human motion, actuator braking,
  or a released block sliding away. The selected cube is an intentional contact
  object during manipulation. Check covers the initial approach. Later phases
  depend on feedback and may stop.

## Offline evidence

The right-arm replay uses all reset_reference.json readings from each station,
reused for both tasks. Synthetic centers in right-base mm are (230,0) for Lift
and (230,140), (230,218) for Sort. Sort uses a stationary synthetic left arm.
The first two columns count feasible right approaches with the default grasp
axis. Stack counts a high start or a completed mock unfolding on the demo
layout (202,34), (248,-10). No grasp, elapsed deadline or hardware success
is scored here.

| Station | Lift | Sort right | Stack startup |
| --- | --- | --- | --- |
| 241 | 56/68 | 56/68 | 61/68 |
| 233 | 9/9 | 9/9 | 9/9 |

On 241 each Lift and Sort replay found one direct route and 55 staged routes.
Four initial readings failed joint bounds, six shoulder clearance and two
table clearance. Stack had four joint and three shoulder failures. On 233
all nine Lift and Sort approaches used a staged route. These are shared
reset samples and distinct criteria, so do not pool the rates.

All 12 combinations of station, task and controller fixture passed. Linux
first attempts used live tape and degraded saved-view fixtures. Windows
enhanced checks included measured views and Stack's 18-sample route.
Lift and Sort reached plan end with mock encoder changes. Stack reached
approach in first mode and passed the eight-target enhanced test.
The full Lift and Sort fixtures now use the station demo_initial right
reading and its prior held width, plus synthetic left degrees and percent
(-4.34, -92, 80, 69, -2.18, 14.37) within the console tolerance. The
separate static test retains the old exact mean homes. This fixture change
precludes direct comparison with previous full-run pass counts.

The guard tests covered a cube at the lowest hand vertex, a suggested layout,
a sampled midpoint-only obstruction, a latched stop, and overlapping Sort
link boxes. The two ZIP manifests verified 1,503 entries each.

## Repeat

Use the local Windows Python 3.13 environment and OPENBLAS_NUM_THREADS=1.
The lab ZIP includes the Linux CPython 3.12 SciPy 1.17.0 wheel contents.
Keep the course files and generated kits local.

    python stack_field_kit/build.py --lab --model ../blocks-final/track1_details/track1_reference_scripts/assets/SO101 --output runs/three-task-clearance --scipy-wheel PATH_TO_WHEEL
    python -m zipfile -e runs/three-task-clearance/field_241_lab.zip runs/three-task-clearance
    python -B stack_field_kit/check_bench_clearance.py --kit runs/three-task-clearance/field_241 --archive
    python -B stack_field_kit/check_reset_clearance.py --kit runs/three-task-clearance/field_241

Repeat extraction and both checks for 233. For the console tests run
check_bench.py lift, check_bench.py sort and check_lab.py --station-prior
from stack_field_kit with --kit pointing at each unpacked field directory,
--console ../local/robot_console_lab.py, --adapter ../local/policy_adapter_lab.py
and --log pointing at a unique JSONL. Use --first for Linux first attempts
under WSL with PYTHONPATH=runs/linuxdeps. Omit --first for Windows enhanced
checks. Logs are in runs/three-task-clearance under first or enhanced,
then task and station, plus audit and reset text files by station.
