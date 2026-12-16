# Release stability and console parity · 2026-12-15

Based on 4514cf9. Same [H20 SAPIEN setup and scoring](2026-12-15-stack-rigid.md)
and [contact controller](2026-12-15-stack-contact.md), without a checkpoint.
New diagnostic scripts only. See [commands](stack-rigid/README.md).
Only front and wrist RGB and measured joint state reach the controller.

## Earlier scenes

The [contact comparison](stack-rigid/contact.csv) stores just the 21 rows with
a changed score, four-decimal XY error or duration relative to the prior
[transfer](stack-rigid/regression.csv) and [holdout](stack-rigid/heldout.csv)
tables. All 3,000 earlier starts were rerun. Nominal, compressed, encoder
and earlier holdout gave 900/900, 900/900, 300/300 and 900/900, respectively.
The last group gained 41118, 42219 and 42297 with no lost successes.
These are regression tests on reused scenes.

## Withdrawal

[All 600 starts](stack-rigid/retreat.csv) from the contact test continued
through withdrawal plus 30 stationary ticks. Evaluate the same 15-step
criterion after each step, retaining the original 700-step limit. All 600
passed at the end and none temporarily lost success. Median duration was
479 ticks, maximum 693. These correspond to 15.97 and 23.10 simulated
seconds. Median XY error was 0.565 mm and maximum 2.940 mm. Compared
with the earlier order, one error at first success differed at four decimals.
124 starts needed a simulator-only survey and two needed a reseat within
the episode. The additional ticks do not add independent trials.

[Another 300 starts](stack-rigid/jitter.csv) used 61000–61099, 62000–62099
and 63000–63099, RGB JPEG quality 70, random yaw and arm tick quantization.
Each scene uses independent uniform estimated front XY offsets within
±2 mm, wrist XY within ±1 mm and wrist rotation-vector components within
±0.3°, via NumPy default_rng([9461, seed]). Rendered cameras remain fixed.
With survey the result was 300/300 including 63 surveys. Disabling survey
gave 271/300, with 26 stops before planning, two during pickup clearance
and one off-center stack. These 300 cases subsequently informed the
occlusion work. Neither protocol measures a robot success rate.

## Sensor replay

[23 diagnostic episodes](stack-rigid/replay.csv) include difficult starts
and reseats. A second installation on Apple Silicon read the 631 sensor
calls with the course URDF and reproduced all 938 waypoint phases and
durations. Maximum joint target difference was 3.38e-7 rad.
The separate offline adapter check used the V2 normalized conversion,
measured joints every tick and the most recent observed RGB. Simulated
jaw angles 0, 0.22 and 0.60 rad were mapped to recorded close, width and
approach percentages with linear interpolation. The new commands were
never executed. This is a phase check with an approximate jaw model.

17 of 23 matched through retreat. All five simulated surveys diverged
on the first tick, including four rejected plans and one immediate
approach. One other replay stopped after carry with a synthetic opening
of 29.44%, below the measured band. The hardware driver keeps its checks
and has no simulated survey pose. The [recorded start audit](2026-12-15-stack-edge.md)
is a separate test on real images.

Raw reports and PNG tapes stay outside Git in `runs/stack16/release5/runs`
under long*, single*, clear*, sensors* and fullrate. Local comparison
films in `runs/stack16` are full-52165.mp4 and full-51065.mp4.
