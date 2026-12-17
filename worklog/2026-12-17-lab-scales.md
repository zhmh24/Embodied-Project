# 17 December · Follower calibration for the lab console

Use the standalone team entries `lift_sort_v2_policy.py` and `stack_v2_policy.py` from branch `feature/lab-follower-scales` based on `d4434c8`. Keep the project directory together. The change does not cover the separate unified `policy_v2.py` launcher or custom tasks. The TA's console and calibration files stay unchanged.

## On the lab desktop

Match each follower JSON to the actual arm and the calibration ID selected in the GUI. Confirm with the TA which files the running console reads. The standalone policy receives no live ID and cannot detect a valid but swapped file. Never substitute a demonstration or simulated calibration. The console's camera_views.json contains image alignment settings and cannot supply motor ranges.

In the terminal that launches the GUI, set the paths for the task being run. Replace every example path with the verified absolute path on the host. These exports supplement the measured camera and URDF settings in the [Lift and Sort](lift-sort-v2/quickstart.md) and [Stack](stack-v2/quickstart.md) guides.

| Task | Follower environment variable | File |
|---|---|---|
| Lift | LIFT_V2_FOLLOWER | Right follower |
| Stack | STACK_V2_FOLLOWER | Right follower |
| Sort | SORT_V2_LEFT_FOLLOWER | Left follower |
| Sort | SORT_V2_RIGHT_FOLLOWER | Right follower |

```bash
# Example for Sort only
cd ~/2026eai_proj
source .venv/bin/activate
export SORT_V2_LEFT_FOLLOWER=/path/to/left-follower.json
export SORT_V2_RIGHT_FOLLOWER=/path/to/right-follower.json
export SORT_V2_CALIBRATION=/path/to/measured-sort-camera.json
export TRACK1_V2_URDF=/path/to/so101.urdf
python scripts/robot_console.py
```

Choose the task and the absolute path to the team policy in the GUI. Leave Normalized enabled. Match the camera switches to the calibration used. A running GUI cannot inherit subsequent shell exports. Restart it after changing the paths. Stack launcher users should export STACK_V2_FOLLOWER before setup, ready and start. Check readiness only validates the first prediction.

## How the fallback works

The lab adapter calls enable_normalized at reset and then get_action. The lab console computes scales for itself but never supplies them through the adapter. Stack and Sort now wait until the first prediction and only read the followers if no scales were supplied. Lift still reads its file on enable. A reset discards initialized controllers and forces fresh initialization. The Stack launcher accepts the lab adapter and checks its file during preflight.

The policy reads shoulder_pan, shoulder_lift, elbow_flex, wrist_flex and wrist_roll by name. Degrees per normalized unit are (range_max − range_min) × 360 / 4095 / 200. The gripper stays in percent. Missing and invalid ranges stop initialization. Sort rejects the same file for both arms. If joint_units is missing, the policy takes SINGLE_LIMITS_DEG from student.policy as the lab console does and implements the scale conversion locally.

## Offline verification

Run from the branch root with the downloaded lab adapter and the corrected 16 December SO-101 URDF. Both are local course files excluded from Git.

```bash
python -B worklog/lab-scales/check.py /path/to/policy_adapter_lab.py /path/to/so101.urdf
```

Windows, Python 3.13.2, NumPy 2.5.5, SciPy 1.17.0, PyAV 19.0.2, OpenCV 5.1.0. The downloaded adapter SHA-256 is `8097e2d4cddff4f7a05f9f4c9f820cf97416c165ef1723452d24b123abc7e322`. The script uses the actual adapter with synthetic limits standing in for the unavailable student.policy module, synthetic camera frames, follower ranges and start states. No device, simulator episode or trained checkpoint is required.

Stack and Sort produced equal first and second action arrays with direct scale injection and file loading. Lift produced a six-element first action from its file. Sort returned twelve elements in left then right order. Missing paths, invalid spans, duplicate paths, disabled normalization and missing calibration after reset were rejected. The launcher rejected a synthetic camera fixture, then completed its loading check with the fixture guard mocked only inside the test. The local environment lacks LeRobot and serial. A separate calculation compared all four reference follower JSONs to the downloaded console's normalized_scale function. All four arrays matched exactly. The active lab paths and physical arm identities remain to be confirmed.
