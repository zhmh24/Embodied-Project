# Bounded wrist pitch and V2 checks · 2026-12-15

Based on 624b463. [Paired table](stack-rigid/confirm.csv) and
[reproduction](stack-rigid/README.md). Same Linux H20, assets, dependencies
and Stack evaluator as [the first round](2026-12-15-stack-rigid.md). Local
and remote tracking module SHA-256 db274bde82edb0b999c62168dc97091d7a3f2b6850792a2648bac5b6b8c2059c.
Remote public harness used the same settings as the first comparison, without
the extra per-waypoint state logger. Raw reports under local ignored
runs/stack16/runs/confirm{before,after}{21000,22000,23000}/metrics.json.

If a translation fit fails, try changing only the pitch about the tip Y
axis. Require at least 100 edge samples spanning 80 pixels on each axis,
a 90th percentile edge residual no larger than two pixels, displacement
no larger than 4.75 mm and absolute angle strictly between 0.04 and 0.30 rad.
A rejected fit retains the kinematic estimate. With this change the two
development regressions on 12130 and 12656 passed at 0.41 and 1.95 mm.
No threshold changes to scoring.

A fresh 900-pair confirmation, including all failures, gave 777/900 to
900/900. Each of the three 300-scene groups passed 300. The old scores
were 262, 251 and 264. All 123 gains were verified on matched initial XYZ
and there were no regressions. Median / p95 / max XY error in mm was
1.328 / 6.319 / 139.583 before, 0.418 / 0.920 / 2.345 after. Median 396
ticks (13.2 s nominal) and max 438 ticks (14.6 s nominal). The score covers
the reset distribution and the specified cameras only. It does not establish
a 100% underlying rate.

For V2 the calibrated tracking path is explicit and rejects an unspecified
wrist mount. The recorded camera path fills printed face holes and permits
a lower contrast mask only through a whole-silhouette validation. No
simulated survey motion is enabled on hardware. The V2 adapter tests passed
on the original profile and the new option, including simulated no-grip
and no-support aborts, joint conversion, command slew and calibration guards.

Offline observations were from the same [course release](stack-calibration/real-data.md).
All 24,883 states match the supplied single right follower encoder spans
to within 0.001 tick. First-action generation on the 100 starts went from
96 to 97 (22, 49, 94 rejected). The test uses synthetic wrist parameters
only until the first approach, when no wrist pixel has been consumed.
Of 98 jaw-derived event windows, 97 had red masks at all three wrist
samples. At carry the median upper-band midpoint, top and width were
363, 261 and 308 pixels. Across close, carry and seat the median per-episode
range was 3.5, 9.0 and 7.64 pixels. The 95 recorded grasps with both events
and an accepted initial pose gave a 48.6 mm median 3D discrepancy between
the nominal policy grasp point transformed using recorded joint readings
and a front-derived tabletop center. This combines possible arm zero,
mounting, hand grasp style, object motion and camera errors. No fixed
position correction or motor offset was deployed from this comparison.
No hardware success rate is available.
