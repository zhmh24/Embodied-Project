# Stack contact confirmation · 2026-12-15

Base da0bb44. Same [SAPIEN setup, project assets and 700-tick score](2026-12-15-stack-rigid.md).
The controller sees front RGB, wrist RGB and measured arm state. There is
no checkpoint. The tracking module has SHA-256
34b759dee9f6a9202f9567ee03f6e9e9480720a385f0b1a5c169ab15845413aa on both
machines. The public evaluation harness used matching active parameters.
The [reproduction guide](stack-rigid/README.md) gives the local CLI.

## Three previous failures

Two stacks opened 2.28 and 3.45 mm above the support in the diagnostic
replays. Discretized readings could briefly exceed the 0.7 mm resistance
threshold. For a positive approach offset, recheck the vertical error
after the existing stationary hold. Continue the same bounded descent
only if the settled lag and the initial lag relative to the median of
the free samples both fail to corroborate support. Stop on loss of grip.
The release still requires a resistance signal. Neither the force limit
nor the maximum descent changed.

In the third case the wrist turned about 159°. The camera origin bias
then acted in opposite directions at pickup and release. When the tool
axis reverses and both blocks are measurable in the final wrist view,
compare green to the earlier goal. Require nearby agreement within 4 mm,
a broad outline, a good edge fit and two independently constrained axes.
Use one third of the correction. Preserve the original goal if the
adjusted target cannot be reached. The correction is inactive for a
missing wrist observation, uncertain green or disabled cross-view mode.

## Independent encoder pairs

[All 600 start pairs](stack-rigid/final.csv) used the same rotated reset,
compressed images, alternate wrist camera and quantized arm model as the
[encoder test](2026-12-15-stack-robust.md). Seeds 51000–51199, 52000–52199
and 53000–53199 were unused during development. The comparator is the
original free-pose method with the same camera errors, cross-view support
and opportunity for an initial HOME rescan. All attempts count.

| Estimated x offset, front / wrist | Comparator | Updated | Updated p50 / p95, mm |
| --- | ---: | ---: | ---: |
| 0 / 0 mm | 165/200 | 200/200 | 0.465 / 0.963 |
| +2 / +1 mm | 167/200 | 200/200 | 0.634 / 1.463 |
| −2 / −1 mm | 156/200 | 200/200 | 0.710 / 1.683 |
| Total | 488/600 | 600/600 | 0.565 / 1.461 |

The y error has opposite sign. All 112 baseline misses became successes,
with zero regressions. Baseline failures comprised 72 off center, 20
without a grasp, 18 without final support contact and two unsettled.
Median error was initially 2.033 mm. The new maximum was 2.940 mm at
53094. The updated 95% Wilson interval is 99.36–100% under this simulation
protocol. The median time to first stable success was 395/30 s. Two
attempts needed an internal regrasp (51065 and 53176). They count once.
The evaluator stops at the first stable 15-tick window. Retreat and
post-release hold are audited separately.

Changing episode order on 42219 produced 3.40 and 0.66 mm on two
successful replays. The first differing recorded observation was after
lift, including jaw opening and one tick of wrist flex. Cube starts,
high-view correction and pre-lift commands agreed. No physical cause has
been established. The 42297 replays both gave 1.51 mm. The table preserves
the fixed order in each batch, with no best-of-run selection.

Raw diagnostics are kept under `runs/stack16/release5`, including
`frozen5.sha256`, `validate.sh` and `runs/{final,reference}5*/metrics.json`.
Local comparison films include `runs/stack16/final-22009.mp4` and
`runs/stack16/final-42297.mp4`. These simulation results cannot determine
physical robot performance.
