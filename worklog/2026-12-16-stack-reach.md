# Stack reach regression · 2026-12-16

Base 2d470c4 vs the shallow tilt change in this commit. Same environment,
corrected wrist, V2 normalized RGB and joint inputs, worker, fixed demo
jaw profile and success checks as [robust](2026-12-16-robust.md).
No hardware or training. All refusals count. Stack cap 700 steps.
Only score after the episode with final success, no stop note or invalid contact.
No object poses or seeds supplied to the controller.

On the fixed-heading 145000–145099 set, all 16 close stops were at
289–300 mm radial reach (rounded). The simulator reported grasp at stop,
but measured jaw width was slightly below the 30.098% lower bound.
Try 5 and 8 degrees outward after vertical fails, before the original
fallback. Keep the original six-tick width gate, approach, lift and seat
checks. A 40-case development subset passed 38 (starts 145000, 145017,
145040, 145075, ten each). Exclude repeats from totals.

| seeds | domain | base | changed | recovered | lost |
|---|---|---:|---:|---:|---:|
| 145000–145099 | nominal | 76/100 | 93/100 | 17 | 0 |
| 145000–145099 | rotated | 84/100 | untested | — | — |
| 150000–150099 | mixed | 88/100 | 88/100 | 0 | 0 |
| 160000–160049 | nominal held out | 42/50 | 48/50 | 6 | 0 |

First nominal group still has six pre-motion refusals and one carry stop.
Mixed includes changed headings, optics, lighting, dynamics and delay.
Compare versions within rows only. The old rotated control isolates heading
on the first seed range. A fixed vs mixed comparison across rows is confounded.

Use the setup and worker from the linked log. For each revision and range run
in separate output directories, splitting into batches of 25 if desired.

```sh
python worklog/robust/run.py stack "$out" --worker runs/robust/h20.sh \
  --seeds $(seq "$first" "$last") --domains "$domain" --raw --auto --feedback
python -m worklog.robust.check_stack_reach
python worklog/robust/check.py
```

Local artifacts in runs/stack-tilt.csv and runs/{extend145,yaw145,fix145,
paired150,fix150,old160,fix160}/*/results.jsonl. Check far reach on
hardware against actual encoder widths before inferring transfer.
