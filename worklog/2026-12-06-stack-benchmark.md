# Frozen camera Stack benchmark

This revision evaluates guarded visual descent, supported release, vertical withdrawal and one optional visual reseat. Both policies use calibrated front and wrist RGB and joint positions. The reference policy comes from commit `2bcbc5842aafa352a617bbfb5792184d9453f93d`.

The paired run used seeds 900–939, identical initial cube positions, the same course SO-101 URDF, a gripper torque limit of 0.48 N·m and a budget of 700 control steps. Set `StackConfig(gripper_torque_limit_nm=0.48, max_steps=700)` to match the comparison. The Stack environment default is 0.64 N·m. The runner recorded the success predicate at completion of the entire policy or at the step limit, continuing through retreat even when success was reported earlier.

| Metric | Repository reference | Frozen camera policy |
|---|---:|---:|
| Successful first placement | 17/40 | 33/40 |
| Final successes | 17/40 | 35/40 |
| Median final horizontal center error | 4.36 mm | 2.35 mm |
| Median control steps | 363 | 398 |

The updated policy gained 19 paired seeds and lost seed 915. Three episodes triggered a second grasp, of which 918 and 920 recovered. These are simulation results.
