# Stack pickup and placement feedback

Both loops are optional additions to CameraStack. They consume calibrated RGB and measured joints. They use no trained checkpoint. Simulator cube poses are used only by the evaluation fixture and scorer.

## Pickup loop

At two open-jaw approach poses, sample wrist silhouettes and the corresponding joint readings. Fit five effective joint offsets and a world-frame translation with bounded, regularized, robust Gauss-Newton. Update the episode-local FK model, replan the grasp and capture a fresh image after moving. Continue only if that image verifies the correction. Reject missing, repeated or inconsistent observations, excessive corrections and unreachable targets. A later conflict permits one fresh observation pair within the existing retry budget.

The eight fitted values are effective corrections. Two nearby views cannot establish a unique physical calibration. The model resets after each episode. See [stack_feedback.py](../../track1/stack_feedback.py) and CameraStack._guarded_pickup in [front_policy.py](../../track1/front_policy.py).

## Placement loop

Fit front-view red and green silhouettes with known cube size and height/support constraints. Estimate relative XY error after subtracting the existing release-drift model. Check alignment above the goal and during descent. Confirm large discrepancies on another control interval. Keep the jaws closed, lift before translating, apply a bounded correction and recheck before release. The shared _seat routine retains the existing joint-lag support test. Missing support, lost grip, failed lift and inconsistent observations stop the operation. Final visual inspection and the existing post-release recovery remain in place.

See [stack_place.py](../../track1/stack_place.py). Small residuals can skip correction. Limited recent descent evidence can authorize release when support occludes the final silhouette, as documented in place().

## Setup and simulation

Run from the repository root with the dependencies in requirements.txt. Obtain the course URDF and meshes separately. Set the path to your own course bundle.

```powershell
$env:STACK_V2_URDF = (Resolve-Path '../track1_details/track1_reference_scripts/assets/SO101/so101.urdf').Path
python -B worklog/stack-feedback/check.py
python -B worklog/stack-feedback/place_checks.py
python -B -m track1.evaluate_feedback_stack --front-rgb --visual-feedback --placement-feedback --seeds 11507 16763 --urdf "$env:STACK_V2_URDF" --out runs/stack-feedback-smoke
python -B worklog/stack-feedback/paired.py --urdf "$env:STACK_V2_URDF" --out runs/stack-feedback-pairs.json
```

Choose unused output paths. Omit both feedback flags for the original RGB path. --visual-feedback and --cross-view are mutually exclusive. --placement-feedback is independent. All require --front-rgb.

check.py runs nine tests, including a real silhouette fit, rejection paths, episode cleanup and optional V2 adapter tests. place_checks.py runs eight tests covering silhouette ambiguity, partial occlusion, lift-before-translation, grip loss and release guards. Tests requiring the external course V2 or URDF are skipped when absent. Set STACK_V2_CONSOLE to the directory containing robot_console if needed.

paired.py runs four complete rollouts using the original collector, including retreat and post-release recovery. The wrist fixture injects a -1 degree fourth-joint readout/command offset from control step 30. The slide fixture moves green 6 mm toward the table centre at the first seat waypoint, without notifying the controller. Simulator access for these disturbances stays in the evaluation script.

## Verification on 2026-12-15

Tested against upstream 085d588 with this change applied, using Windows, CPython 3.13.12 and the project's simulation dependencies. Nine pickup checks and eight placement checks passed, including V2 checks with the local course bundle. Existing controller, pose and calibration checks passed.

| Test | Control | Feedback enabled |
| --- | --- | --- |
| Fourth joint -1 degree, seed 15970 | Failed at pickup_clear | Success, 3.667 mm after retreat |
| Green moves 6 mm, seed 16763 | Failed, 4.083 mm after recovery | Success, 1.091 mm after retreat |

The placement comparison enables pickup feedback in both conditions. The separate ordinary evaluator smoke test passed 2/2 seeds, 11507 and 16763, with both loops enabled. These small examples verify behavior and are not aggregate success-rate estimates. The ordinary evaluator stops at first stable success, whereas paired.py finishes retreat before final scoring.

## Console V2

Use the existing Stack Normalized entry point stack_v2_policy.py and a measured camera JSON selected by STACK_V2_CALIBRATION. Add these fields to that JSON to enable the loops.

```json
{
  "stack_mode": "feedback",
  "visual_feedback": true,
  "placement_feedback": true,
  "async_feedback": false,
  "outer_contours": false
}
```

Merge these fields into a complete calibration containing front_K, front_from_base and wrist_K. Provide wrist_from_tip to override the course nominal mount. wrist_dist can be omitted for a pinhole camera. All four switches default to false. cross_view cannot be combined with visual_feedback.

outer_contours is optional cleanup for printed cubes, using connected components and hole filling. async_feedback is an optional single-worker pickup planner. It holds the preceding command while one snapshot is processed, rejecting results older than 400 ms or with joint change above 0.025 rad. Placement stays synchronous. This does not guarantee a 30 Hz visual loop.

## Hardware limits and follow-up

The course staff confirmed that the released simulation wrist mount differs from the demonstration and evaluation hardware, and that the real wrist camera can be approximated as pinhole. The numerical corrected hand-eye transform is still pending. This PR preserves the existing simulation geometry so the reported simulation results remain reproducible. Supply independently verified wrist_from_tip and check image orientation before hardware deployment.

No hardware session or corrected-mount benchmark was performed. The camera intrinsics, front extrinsics, normalized-to-URDF mapping, support-lag threshold, grip thresholds and simulation-fitted release drift still require physical validation. A stopped attempt counts as failure. No course dataset, URDF, mesh or recorded image is distributed with this change.
