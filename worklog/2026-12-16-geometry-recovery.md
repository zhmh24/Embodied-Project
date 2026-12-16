# Stack geometry recovery · 2026-12-16

Base commit dd5b84f. Offline simulation only. The three options use the existing Stack V2 geometry path. No checkpoint, real-world commands, simulator object poses or disturbance labels are used by the policy. Calibration values in the offline harness are not hardware measurements.

## Selecting the extensions

Use [stack_v2_policy.py](../stack_v2_policy.py) with Normalized enabled. Merge the following settings into the complete geometry camera JSON for an offline trial. The original modes and existing files without geometry_recovery retain their earlier behavior.

```json
{
  "stack_mode": "geometry",
  "rigid_tracking": true,
  "cross_view": true,
  "auto_table": true,
  "visual_feedback": true,
  "placement_feedback": false,
  "geometry_recovery": {
    "active_view": true,
    "grip_evidence": true,
    "seat_confirmation": true
  }
}
```

The optional object is accepted only by geometry, with cross-view rigid tracking and encoder contact. Each option defaults to false. Support confirmation needs settle_steps of at least 6. Reset between episodes. The existing feedback and fusion planners are separate modes. These changes do not call either planner.

## Where the policy can change

- [RecoveryStack](../track1/stack_recovery.py) runs the original guarded pickup first. After a failed attempt and its normal retry, recovery starts only from a high, open-jaw clearance. Keep the ordinary workspace and IK checks, sample nearby high viewpoints, and require two wrist measurements within 0.5 mm. Reuse the existing local correction bounds without accumulating camera shifts. A limited depth and rotation fit can explain a missing wrist estimate. Its fitted Z never commands a descent. The additional approach changes the intermediate observation heights. Stop on a contradictory observation or an unverified descent. There is only one additional approach.
- The original six-read jaw test has priority. A borderline width needs a stable six-sample history, resistance relative to the closing command, and visual evidence from the wrist. On recovery immediately after closing, check the first 10 mm of the planned lift before continuing. A pose change exceeding 3 mm, loss of the wrist fit, or an unstable opening stops the trial lift. The alternate width is local to the episode. No relaxation applies during a reseat.
- The [seat loop](../track1/front_policy.py) retains the original 0.7 mm transient trigger, grip checks, hold and descent bounds. The extra check compares stationary samples for identical encoded targets, using the median free tracking error and the last six hold samples. A sustained difference is required. A transient signal can only continue the original bounded descent, never directly trigger release. The added checks reduce sensitivity to command delay but do not identify a physical force or an exact sensor delay.
- Recovery events are available in policy.controller.recovery_log. The controller resets all history, aperture and correction estimates every episode. The response to a missing preflight calibration remains unchanged.

## Verification

With the same local course assets, corrected URDF, V2 scripts on PYTHONPATH and dependencies as [the paired Stack tests](2026-12-16-stack-modes.md), run the following from the repository root.

```sh
python -B -m worklog.robust.check_recovery -v
python -B -m worklog.robust.check_merge
python -B -m worklog.robust.check_stack_reach
python -B -m worklog.robust.check
python -B worklog/stack-rigid/check.py
python -B worklog/stack-feedback/check.py
python -B worklog/stack-feedback/place_checks.py
```

The calibration comparison uses the local project harness under runs/stack_recovery_dd5b84f, the archived baseline runs/stack_p0_dd5b84f, and 32 layouts 181000–181031 per condition. Point STACK_RECOVERY_SRC at this checkout. The local harness reads the original plan per shard, validates calibration, starts and perturbations, and compares each attempt with the saved first baseline. Success requires a stable terminal state after withdrawal plus 30 ticks, without a stop reason or invalid contact, under the original 700-tick cap. Keep the raw results outside Git along with private course assets.

```sh
python -B -u experiment.py rerun --flags vgs --workers 12 --groups deploy core front aux axes
python -B compare.py rerun --out checked
python -B figure.py checked
```

Use --flags off to run the original geometry controller. The letters v, g, s independently enable the new view, grip and support checks. A paired seed comparison measures the combined update. Counts of logged interventions alone are not a causal ablation study. Deployment needs independent calibration, timing, visual and clearance checks on the actual station.

## Paired results

The first full simulation run passed 1,459 of 1,792 cases versus 1,177 before the change. Of 615 failures, 283 passed with recovery. One prior success failed in the new rollout. Scores improved in 35 conditions and tied in 21. These 56 conditions share 32 layouts, including development cases. Do not treat the aggregate as a deployment estimate.

| Condition | Baseline | All three enabled |
|---|---:|---:|
| Nominal | 31/32 | 32/32 |
| Rotated cubes | 32/32 | 32/32 |
| Mixed | 29/32 | 32/32 |
| Five joint offsets up to 1 degree | 17/32 | 26/32 |
| Wrist translation of 3 mm | 18/32 | 26/32 |
| Aperture offset of 1.5 percentage points | 0/32 | 32/32 |
| Four ticks of action delay | 6/32 | 32/32 |
| Base height offset of 5 mm | 0/32 | 0/32 |

Disabling one option at a time with the other two enabled yielded 18/32 without active view under 3 mm wrist translation, 0/32 without grip evidence under a 1.5 point jaw offset, and 7/32 without support confirmation under four ticks of delay. All 96 controls used matching recorded reset states.

The 1,761 pairs with identical reset records retained all 1,157 original successes. The 31 different reset records were all starting pose probes. Only start_2 on seed 181029 went from success to failure. During reset the jaws touched red, whose center differed by 0.699 mm before the first action. Replaying the successful archived history reproduced its original state and trajectory. The updated policy matched all 446 calls on that stream. On eight repeats matching the failed start, both policies refused the same initial observation. Keep the raw regression recorded. The local audit exits nonzero for any lost success, including this one.

The comparison, feature controls and replay evidence are in the local project directory runs/stack_recovery_dd5b84f. See its REPORT.md and REPRODUCE.md. No extra training or configuration changes are required for the original mode. The recovery configuration remains opt-in.
