# Stack front recovery and wrist ablation · 2026-12-15

Base 7e65393. [Setup](front-real/README.md). [Matched simulation rows](front-real/stack-pairs.csv).

Only the recorded Stack front view uses the new fallback. If both initial
edge fits fail, compare 32 silhouette supports against projected cube
corners, then check full mask overlap, region and seed distance. The
wrist, descent, grip and release checks are unchanged. No real commands.

Repeat the prior adapter.py test on the same 100 Stack resets. First
actions rose from 90 to 96. Episodes 3,31,44,70,87,92 recovered. Episodes
22,46,49,94 still rejected. These are in-sample diagnostics. The fallback
alone on the first five frames of recovered episodes accepted 26/30,
with at most 0.64 mm per-axis spread within an episode. This measures
repeatability only. Run python worklog/front-real/stack_silhouette.py "$DATA"
with the prior PYTHONPATH. Across 63 known synthetic projections,
median and maximum center errors were 0.243 and 0.522 mm. Blank and
solid red images rejected. Zooming the rectified image to 530 px focal
length reduced first-step acceptance to 71/100, so it was discarded.

The existing cross-view correction is now the default only for simulated
Stack with the recorded camera profile. Historical baseline commands in
the previous report need --no-cross-view. For real use enable explicitly
after measuring the wrist. Run paired comparisons from the repo root.

```bash
export PYTHONPATH=.
for flag in --no-cross-view --cross-view; do
  BIAS_DIRECTION=forward python worklog/front-real/perturb.py stack --front-profile stack --front-rgb "$flag" --seeds $(seq 7800 7823) --out runs/x7800$flag
  BIAS_DIRECTION=reverse python worklog/front-real/perturb.py stack --front-profile stack --front-rgb "$flag" --seeds $(seq 7900 7923) --out runs/x7900$flag
done
```

H20 used public base 085d588 with the recording view applied at runtime.
Shifted only estimator extrinsics. Front XY bias (+2,-2) mm yielded
15 to 24 of 24 successes. Reverse bias yielded 7 to 20 of 24. Across
both groups 22 gains and zero losses. Without bias, prior seeds 7600–7623
gave 22/24 either way. A world translation alternative gave 7/12 on
7700–7711 and 20/24 on 7800–7823, so keep principal point compensation.
These simulation runs isolate wrist compensation, not the V2 mask change.
Seed 7711 comparison holds the failed side's final frame after termination.
The successful side ended at 0.70 mm. Same +2,-2 mm bias on both.
