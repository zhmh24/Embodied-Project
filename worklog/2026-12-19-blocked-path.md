# Stack diagnostic for rejected paths, December 19

Based on afbea41 on feature/stack-console-kit. Packages in runs/blocked-path
use the same [startup commands and harnesses](2026-12-19-stack-clearance.md).
The code never installs a rejected path. When no arc passes, it ranks only
finite, rising arcs that reach the required height within joint limits.
For each, take the smallest ratio of clearance to required clearance over
table, shoulder and blocks. Prefer the highest ratio, then the shorter arc.
This score measures proximity to passing the model checks. It is not an
estimate of collision probability.

The Check error, check_report.json and the no_clear_path event identify
the limiting object, estimated gap, required gap and rejected angle.
If the starting pose already fails, no alternate endpoint can change it.
There is no ranked candidate in that case. During a fresh planning failure,
the policy event can also include closest_rejected.

Reproduction uses check_lab.py --first with the copied Linux lab console
and simulated sensors, plus the --station-prior measured regression on
Windows. In an isolated synthetic test the best rejected angle was 15 degrees
with 7 mm block clearance against an 8 mm requirement. It generated the
warning without storing an executable trajectory. The tie fixture originally
put an endpoint exactly at 65 mm and rounded just below it. The fixture now
places that endpoint 0.2 mm above the limit. The real threshold is unchanged.
Both package manifests verified 1,502 entries.

In the copied lab robot_console.py, Console.refresh and Console.start disable
Release torque when busy or stopped. Running the refresh method with mock
widgets for all four busy and stop combinations enabled release only when
both flags were false. CommandGate.call can finish an admitted transaction.
Controller.execute_operation disconnects with disable_torque=False. This
software behavior does not establish a physical emergency procedure.
