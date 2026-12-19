# Stack unfolding from measured joints, December 19

Base 65adf9e, feature/stack-console-kit. Use runs/segment-check, same
launch commands as [the prior kit](2026-12-19-blocked-path.md). The code
changes cover Stack startup. Lift, Sort, the later Stack grasp sequence
and the course GUI are unchanged.

## What is checked

For an automatic attempt, if all nine fixed elbow endpoints fail, also
evaluate the first encoder increment reaching 65 mm tip height within the
20 degree search range. The planner checks that entire candidate with the
same joint, clearance and rising-motion requirements. No need to travel
past the useful part of the arc. The new endpoint is eligible only if it
passes. The measured profile retains its 16 degree planner.

During unfolding, check the segment from the current encoder readings to
the next target before advancing or resending it. Sample joint interpolation
at the midpoint and endpoint at minimum, with at most 0.375 degrees per
subinterval on each of the first five axes. A failure latches fold_next_segment
and records the target index and predicted gaps in the policy event. The
controller requests a hold. No claim is made about actual stopping distance.

Both checks use the estimated block positions at the start of unfolding.
They cannot track someone reaching in, infer the true tabletop from a bad
joint offset, or guarantee between-sample clearance. There is no validated
stop distance or timing bound. Keep the complete arc check. Do not move
objects during execution. For an obstructed layout, use only the staff
placement procedure with the rig secured, then perform a fresh Check.

A failed automatic Check can mark suggested R and G centers in last_check.png
and record placement_hint in last_check.json and events.jsonl. The suggested
layout has to pass the startup model, including unfolding for a low start.
It cannot enable Run. Home table and shoulder discrepancies produce separate
messages. Changing block placement cannot resolve these.

## Reproduction

Follow the [kit build and controller fixtures](2026-12-19-saved-view.md)
with output runs/segment-check. Both ZIP manifests verified 1,502 entries.
Linux first-attempt fixtures reached approach on both stations. Windows
18-sample regressions passed including activation and eight targets. Mock
tests covered a narrow 14.5 to 14.8 degree endpoint window, tracking error
putting an obstruction between two clear endpoints, and an obstructed scene
followed by a passing Check after applying the suggested layout.

Run once per extracted station, replacing 241 with 233 for the second.

    python -B stack_field_kit/check_reset_clearance.py --kit runs/segment-check/field_241

Windows Python 3.13, local project environment, OPENBLAS_NUM_THREADS=1.
The replay uses all station reset_reference.json readings, the packaged
URDF, station priors, synthetic block centers in base mm and the mock lab
joint ranges. No motor or image inputs. Commands are echoed immediately.
A high start counts if the static geometry passes. A folded start counts
only after executing the mock unfolding loop. Cube bounds are conservative
cylinders without live silhouette refinements. No pickup or grasp is scored.

| Station | Starts | Min desk gap | Obstructed | Suggested | Other failures with suggested layout |
|---|---:|---:|---:|---:|---|
| 241 | 68 | 6.619 mm | 1 | 61 | 4 joint, 3 shoulder on arc |
| 233 | 9 | 12.141 mm | 0 | 9 | none |

The obstructed centers were (162,5) and (230,60). The suggestion was
(215,52) and (228,-53). The existing demo layout also passed 70 of 77.
The station sets include repeated readings and do not estimate robot
success rates. The median / p95 duration of one advance call was 1.001 /
1.690 ms on 241 and 1.675 / 2.181 ms on 233, excluding I/O, vision and
actuator response. Local output is audit241.json and audit233.json.

The console's nominal Stack home is a separate calculation. It gives
15.34 mm desk clearance on 241 but a negative shoulder bound of −2.78 mm.
An offline mesh intersection check found a crossing between the modeled
wrist camera mount and shoulder motor holder at that exact pose. On 233
the nominal gripper reading of 22.72% is below the model minimum of 27.84%.
Actual measured reset readings differ from the nominal command. Check them
before attributing lack of motion to a tabletop calibration error.
