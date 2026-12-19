# Stack startup clearance, December 19

Branch feature/stack-console-kit, base 9c7bdf4. Packages under runs/clearance-review
supersede runs/estimate-and-retry for Stack. Use the matching START file
and the same Check and Run workflow.

The inspected lab console clips joint targets and sends them through the
follower driver. The stop latch can leave a target held. Neither a measured
contact event nor an automatic collision stop was established in this path.
The upstream [follower send action](https://github.com/huggingface/lerobot/blob/main/src/lerobot/robots/so_follower/so_follower.py)
writes position goals and can limit individual joint changes. Installed
firmware and servo protection settings remain unknown.

During preflight a rejected arc now records clearance_warning in events.jsonl
and a WARNING row in check_report.json. Minimum distances in mm are ordered
table, shoulder and cubes. A positive estimate below the required clearance
is below_margin. A nonpositive bound is separation_unconfirmed and does
not prove contact. Neither message is a measurement of force.

The automatic first attempt still tries 16, 14, 12, 18 and 20 degrees in order.
If needed, it also checks 15, 17, 13 and 19 degrees. An alternate can proceed
only after the existing limits, start conditions, rising trajectory and minimum
clearances pass. No elbow path can change the shared starting position.
Measured profiles keep their original 16 degree arc. Tracking checks remain.

## Offline checks

Follow the [first attempt instructions](2026-12-19-startup-retries.md) with
output runs/clearance-review. Use check_lab.py --first on Linux Python 3.12
and check_lab.py --station-prior on Windows with simulated devices and the
copied lab adapter. Stack first attempts stop intentionally at approach.
The measured regression uses 18 survey samples and eight offline targets.
Both ZIP manifests have 1,502 entries. The isolated clearance fixture found
a 15 degree arc where the 14 degree endpoint fell short of the height target
and 16 degrees violated the cube margin. The blocked fixture had no plan.
These are geometric tests only. No impact experiment or contact detection
is part of the workflow.
