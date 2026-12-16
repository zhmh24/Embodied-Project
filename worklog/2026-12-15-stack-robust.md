# Stack under rotation, compression and encoder quantization · 2026-12-15

Based on 9e66ac1, with the same SAPIEN assets, seven-hundred tick budget
and scoring as [the pitch test](2026-12-15-stack-pitch.md). See the
[commands and table definitions](stack-rigid/README.md). The new tracking
module has SHA-256 cd34f8ff4f02dd7dd9c89b820b3e1dc98407d74f2747e69d06f649356bb9c7a8
on both the evaluation host and this commit. As before, the host used
the public harness with equivalent options. The tests do not establish
full V2 equivalence.

## Development

Both cubes start at independent headings sampled from ±45 degrees. A
22 mm margin leaves room for the 21.21 mm half diagonal. Sample both
centers uniformly in x = 172–292 mm and y = −61–61 mm, keeping the
original minimum separation of 65 mm. This differs from the default resets.
A second synthetic wrist view rotates the camera by 12.6 and −5.2 degrees
in extrinsic y, x order at the same origin, with a focal length of 612 px.
This approximately matches the median apparent upper edge of the held cube
in course images (midpoint, top, width about 363, 261, 308 px). It does not
estimate the actual wrist mounting transform.

On the [same 200 starts](stack-rigid/ablation.csv), the pitch revision
scored 198 with the original wrist, 197 with the second wrist, and 134
with the second wrist, JPEG quality 70 on both RGB streams and a signed
1 mm per-axis error on the assumed wrist origin. The assumed front
origin was shifted by ±2 mm in x and the opposite in y throughout. A
weak green fringe from compression made the support outline unreliable.
Suppressing the fringe alone recovered the total to 196. This is a
development comparison. Do not count the four conditions as 800 starts.

## Frozen revision

When the first silhouette agreement falls below 0.93, try suppressing
green pixels below half the component's median chroma separation. Accept
only a better fit within 6 mm of a valid previous estimate. If updating
the front principal point loses a previously clear (≥0.90) support,
reproject that same center through the two calibrations. At pickup,
retry a rejected wrist fit only for a broad red outline, allowing a
bounded heading error. The existing two-view agreement, jaw checks,
clearances and score are unchanged.

| Suite | Previous | Updated | XY p50 / p95 / max, mm |
| --- | ---: | ---: | ---: |
| [Recheck of the original 900](stack-rigid/confirm.csv) | 777/900 | 900/900 | 0.418 / 0.920 / 2.345 |
| [New stress starts](stack-rigid/stress.csv) | unpaired | 897/900 | 0.547 / 1.566 / 33.274 |
| [New encoder pairs](stack-rigid/encoder.csv) | 226/300 | 297/300 | 0.584 / 1.697 / 5.068 |

The first line is a rerun of the pitch comparison. The resulting paired
CSV is byte-identical (SHA-256 362c10841b35dc4322adbc965a00882c94327230d530c177e23653f31b7e2c13).
It contributes no additional independent scenes. The stress suite used
three 300-scene groups with front / wrist biases of 0 / 0, +2 / +1,
−2 / −1 mm along x and the opposite along y. They passed 300, 297, 300.
29089 and 29115 ended 4.55 and 4.01 mm off center. 29128 lost contact in
a regrasp. The last three failures all involved more than 140 degrees of
wrist roll between lift and alignment, which reversed the direction of
the wrist mounting error relative to the initial view.

The encoder comparison uses 100 new scenes per group. Both sides switch
to the URDF forward model from ConsoleStack, use a 4095-tick turn for the
five arm axes, round observations to nearest ticks and floor targets.
There is a half tick offset on wrist roll. The jaw, arm dynamics, starting
pose, control-rate limit, masks and simulated rescan remain those of the
simulator. The reference is the previous free pose controller under these
same perturbations. There were 74 gains and 3 regressions (33039, 33060
and 33086). Time, joint dynamics and camera latency on a device are unknown.

A separate six-start pilot substituting the console's five initial angles
directly into the URDF with a 0.60 rad simulated jaw passed 3/6. This is an
invalid substitute for a calibrated reset. At the specified angles the tip
frame is 6.49 mm below the modeled table. In two orders of that pilot the
same cube already had different positions at step zero. The pilot is kept
in runs/stack16/runs/encoderpilot and samplepilot, and is excluded from
all scored suites. A physical session needs an independent check of joint
zeros, the table and the base frame before using a model for motion.

## Recording audit

The V2 recording audit also performs five folds split by episode ID modulo
five. Training uses a robust loss and physical regularizers. Episode
anchors are the initial red center and the green center plus 30 mm at
close+6 and release−6. The grasp and release times come from jaw events.
The original centers are estimates from RGB and the demonstration may
move the objects. All errors below are consistency with those proxies.

| Model on 94 usable episodes | Pickup XY median, mm | Placement XY median, mm |
| --- | ---: | ---: |
| Nominal | 36.997 | 23.863 |
| Constant base translation | 13.085 | 8.132 |
| Joint zeros, base and tip offsets | 5.684 | 5.303 |
| Above plus wrist silhouette features | 4.878 | 4.774 |

The last model's 90th percentiles were 13.019 and 10.535 mm. These
recordings have been examined before. The estimates are diagnostics, with
no exported calibration, policy training labels or corrections sent to a
robot. The audit uses the official V2 adapter for first-action generation.
97/100 accepted starts do not imply a physical success rate.

Local raw evaluations and shell manifests are in ignored runs/stack16,
including robust.sha256, robust.sh, quantized.sh, quantized.sha256 and
runs/{robust,extra,original,tracked}*/metrics.json. No course video or
hardware calibration is included in Git.
