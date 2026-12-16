# Stack release study · 2026-12-15

Use [height pairs](front-real/height-pairs.csv) and [release pairs](front-real/release-pairs.csv)
separately. No hardware was operated. H20 SAPIEN used the public 085d588
controller with the same recorded Stack camera transform and runtime
overrides. Local changes provide equivalent experiment switches and
pre/post-opening XY logging. The new log fields describe the first release
and are not used by the policy. The original V2 opening schedule stays intact.

## Diagnosis

At the end of free-space alignment the 7707 and 7918 red cubes were
already displaced by 8.5 and 8.4 mm along Y. Seed 7920 moved from
(-1.0,-0.5) mm to (4.1,-1.5) mm during opening. Seed 7921 went from
(-1.5,-0.3) to (5.0,2.4) mm and still missed after reseating.
A second alignment when vision differed from kinematics and estimated
2.5–10 mm residual gave the same 22/24, 8/12, 20/24 on 7600, 7700,
7900. Halving the drift model gave 21/24 on 7900, including one regression.

## Matched checks

On development groups 7700 and 7900, 27 mm passed 28/36, 28 mm 28/36
and 29 mm 31/36. On 72 fresh matched scenes 28 mm passed 64 and 29 mm
passed 65. Six gained, five lost. Median final XY errors across all trials
were 1.397 and 1.338 mm. Both heights generated 96/100 first actions on
the same real recordings. Keep the 28 mm default.

On 15 selected placement failures, staged opening recovered three,
and changing contact lag threshold from 0.7 to 1.3 mm recovered one.
Only staged opening advanced to a new comparison. The arm holds still
for 24 additional control steps (0.8 s at 30 Hz) while opening gradually.
This is a simulator-only test in radians. On 48 fresh scenes, 37/48
versus 38/48, one gain at 8500, no losses. Median errors including
failures were 1.380 and 1.439 mm. No reliable overall improvement.
Video 7908 is a selected development case. Gradual release followed by
reseating succeeded with a 0.995 mm final error. The baseline failed
with a 36.30 mm final error. Its last frame is held for comparison.

## Reproduction

Run with PYTHONPATH=. and the course assets. For each height use 24 seeds
beginning 8000 (unperturbed), 8100 (forward), 8200 (reverse). For each release
use 16 seeds beginning 8300, 8400, 8500 in that order. Example commands follow.

```bash
export PYTHONPATH=.
python -m track1.evaluate_stack --front-rgb --front-profile stack --cross-view --pickup-mm 29 --seeds $(seq 8000 8023) --out runs/evalz298000
BIAS_DIRECTION=reverse python worklog/front-real/perturb.py stack --front-rgb --front-profile stack --cross-view --gradual-release --seeds $(seq 8500 8515) --out runs/gradual8500
```

Omit --gradual-release for regular opening. The comparison scripts in
front-real read runs/front-real/runs with evalz{height}{start},
regular{start} and gradual{start} folders. They check matching initial
positions and regenerate the CSV files.

## Post-release inspection

Delaying the three samples to 32, 37 and 42 ticks recovered two of
23 selected failed placements. Ten were unable to recover green in
the initial image. Keep the original timing. If that original reference
is missing, seed the fit from the goal observed after pickup. The
controller still needs three stable estimates of both cubes, a confirmed
release and the original height, tilt and displacement checks. No goal
estimate by itself authorizes a second pickup.

This recovered 4/23 selected failures. A fresh matched comparison on
8600–8615, 8700–8715 and 8800–8815 (same three bias settings) produced
36/48 versus 37/48, one recovery at 8606 and no regressions. Use the prior
base for oldref and this change for greenref, ordinary release, 28 mm.
See inspection-pairs.csv. Seed 8409 is a selected demonstration, outside
these 48 trials. Rechecking and reseating reduced error from 6.14 to
0.52 mm. The failed replay holds its last frame. The different experiments
do not estimate the success rate of a combined policy. Hardware testing
remains outstanding.
