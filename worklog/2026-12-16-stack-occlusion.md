# Passive Stack occlusion · 2026-12-16

Base 4d5957c. [Environment and score](2026-12-15-stack-rigid.md),
[withdrawal protocol](2026-12-15-stack-stability.md) and
[commands](stack-rigid/README.md). Tests straddled local midnight.
Stack tracking module SHA-256
295f1f69b069508d341da80482cbb0c8a3a4ca9543a09a8b69b3aa172bf66337
on both installations. The remote harness set the same active flags on
the public base. Only front and wrist RGB and measured joints reach the
policy. Reference settings, robot, score and 700-step limit are unchanged.

## Method

Disable the HOME survey for both methods. The new fit uses the projected
wrist origin to estimate the direction of occlusion. Project a 30 mm
cube resting on the tabletop. Search orientations modulo 90° using arcs
of the visible silhouette. Penalize unexplained colored pixels and missing
edges away from the arm, and downweight missing edges near it. Require
coverage, support along two independent directions, a nearby estimate
and a high wrist. Reprojection after cross-view correction preserves
a vetted support when a later view is worse. Recheck the red center
during descent. No additional motion is introduced.

The approach-only second look tried earlier recovered just 6 of 29
failures. In 12 cases approaching made the view of green worse. Without
the directional constraint an approximately symmetric silhouette can give
two solutions on opposite sides. The wrist projection assumes the
simulated high start and is disabled on the physical console. An unknown
wrist direction or too little evidence rejects this fallback. In 28 simple
overhead projections with 5 or 9 hidden columns, two colors and seven
headings, all recovered positions were within 0.5 mm. See check.py.

## Full withdrawal results

The original 300 scenes with independent calibration jitter are development
data. On [this replay](stack-rigid/recovered.csv) 271/300 increased to 299/300
with 28 gains. Seed 62067 finished 4.755 mm off center. There was no
temporary loss of success.

After freezing the model, the [new pairs](stack-rigid/occluded.csv) used
71000–71199, 72000–72199 and 73000–73199 with fresh layouts and
independent camera perturbations. Counts were 184 → 200, 174 → 199 and
186 → 198 per 200. The total rose from 544/600 to 597/600, with 53 gains
and zero regressions. The baseline had 47 rejected plans, seven stops
at pickup clearance and two late offsets. In the update all 597 successful
withdrawals held an extra second. One used a reseat. Overall median and
p95 center errors including failures were 0.917 and 2.174 mm. All three
misses stopped at pickup clearance, before closing. No survey commands.
The three failures and 62067 were then used for the next iteration.
Their four sensor-only replays on Apple Silicon verified all 53 targets
and phase lengths within 1.25e-8 rad.

Local raw data under `runs/stack16/release7` include frozen7.sha256, verify.sh
and runs/{prior,improved,recovered}*/metrics.json. Diagnostic tapes under
`runs/stack16/bench8/runs` are beforetape and lasttape.
No physical trials were run.
