# Stack horizontal grasp offset

Baseline df9ccda. Keep vertical tip height at 28 mm, cross-view enabled,
regular opening, recorded Stack camera and the same 4 mm scoring tolerance.
Subtract the offset along the selected horizontal face axis from the red
cube center. This is a fingertip-frame offset, not the gripper aperture.

Development seeds 8600–8615 had previously scored 10/16 at 21 mm.
Offsets 17, 19, 20, 22, 23 and 25 mm scored 12, 13, 14, 13, 11 and 14
respectively. Choose 20 mm before validation on the basis of smaller
median final error than 25 mm (0.956 versus 1.218 mm). At 20 mm the V2
recording reset check yielded 96/100 first actions. Episodes 22, 46, 49
and 94 were rejected, as at 21 mm. No real movement was tested.

H20 used the public 085d588 controller with runtime overrides for camera,
green reference recovery, cross-view and offset. To reproduce with local
sources on a SAPIEN machine, use the commands below. Scripts expect new
output directories. The paired audit checks equality of initial positions.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for tag in standard candidate; do
  offset=21
  if [ "$tag" = candidate ]; then offset=20; fi
  opts=(--front-rgb --front-profile stack --cross-view --offset-mm "$offset")
  d=runs/front-real/runs/$tag
  python -m track1.evaluate_stack "${opts[@]}" --seeds $(seq 9000 9023) --out "${d}9000"
  BIAS_DIRECTION=forward python worklog/front-real/perturb.py stack "${opts[@]}" --seeds $(seq 9100 9123) --out "${d}9100"
  BIAS_DIRECTION=reverse python worklog/front-real/perturb.py stack "${opts[@]}" --seeds $(seq 9200 9223) --out "${d}9200"
done
python worklog/front-real/offset_pairs.py
```

The 20 mm candidate passed 59/72 against 57/72, gaining nine and losing
seven. Median error increased from 1.192 to 1.421 mm. Keep the 21 mm
default. Use --no-rescan-home to reproduce these original comparisons
after the following change.

## Occluded home pose

Four starts with no pickup plan had red Y between -68 and -62 mm.
Changing the horizontal offset did not resolve them. Moving the empty
simulated arm aside and running localization once more recovered all
four (9018, 9117, 9119, 9202). A separate exploratory reduction of the
inspection guard to 4.2 mm produced a lost stack on 9111. Keep the
original 5 mm guard. No tolerance or scoring changes.

The new option applies only to the recorded-camera Stack simulator. It
does not change V2. The local implementation also checks for the expected
simulated HOME joints before moving. That guard was verified in a replay
of 9018. It was not present in the paired runtime override. No physical
robot test. Use --rescan-home versus --no-rescan-home, offset 21, and
the three commands above with first seeds 9300, 9400 and 9500. Name
directories fixed{start} and rescan{start}. Run rescan_pairs.py and
check_rescan.py from worklog/front-real with PYTHONPATH=.

Independent comparison 60/72 to 61/72, one recovery at 9500 with no
regressions. Median final XY error remained 1.294 mm. Ten failures were
off center and one lacked final stack contact. No evidence for a stable
90% completion rate.
