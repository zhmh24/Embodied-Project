# Stack desktop kits, December 18

Base commit `07d2110` on `feature/stack-dual-stations`. Changes and checks are on
`feature/stack-console-kit`. Local deliverables live in `runs/desktop/`.
Keep course model files, lab scripts, wheels and generated ZIPs out of Git.
Use START_241.txt or START_233.txt from the same build as the corresponding archive.

## Build

Use the corrected SO101 directory specified by required_assets.json. From a clean output directory
run these commands in the worktree with Python and pip.

```bash
python -m pip download --no-deps --only-binary=:all: --platform manylinux_2_27_x86_64 --platform manylinux_2_28_x86_64 --python-version 3.12 --implementation cp --abi cp312 --dest runs/wheels scipy==1.17.0
python stack_field_kit/build.py --lab --model ../blocks-final/track1_details/track1_reference_scripts/assets/SO101 --scipy-wheel runs/wheels/scipy-1.17.0-*.whl --output runs/desktop
```

Use an explicit wheel path in PowerShell. The builder checks its SHA-256 and the model
hashes. Lab mode replaces the original joint_units imports in the assembled kit only.
The lab console's normalized_scale multiplies the first five motor spans by
360 / 4095 / 200 and keeps the jaw in percent. The bridge reads the actual scales,
checks the driver signature and passes the scales to geometry. Live limits come from
student.policy. The separate rehearsal uses reference limits and temporary offline profiles.
Bundled SciPy is used only if unavailable on CPython 3.12 Linux x86_64. The course
environment still supplies NumPy, OpenCV, Tk, Pillow and the device software.

## Verification

Run separately for both station numbers in a Linux shell. The local console and
adapter were copied from hz01. Their supporting device modules and student policy
are simulated in the harness. No camera workers, Tk window, bus, holds or physical
command writes are exercised. The emulated joint observation stays fixed for eight
ticks to inspect the targets. This measures startup only.

```bash
export OPENBLAS_NUM_THREADS=1
for station in 241 233
do
    python -m zipfile -e runs/desktop/field_${station}_lab.zip runs/desktop
    python -B runs/desktop/field_$station/field.py rehearse
    python -B stack_field_kit/check_lab.py --kit runs/desktop/field_$station --console ../local/robot_console_lab.py --adapter ../local/policy_adapter_lab.py
done
```

WSL Ubuntu 22.04, Python 3.12.9, NumPy 2.2.5, OpenCV 4.11.0, Pillow 11.2.1,
kit SciPy 1.17.0. The helper modules for OpenCV and Pillow were in runs/linuxdeps
on PYTHONPATH. The full rehearsals passed on both stations including 39 samples,
activation and rollback, 12 replacement samples, first actions and four negative cases.
The quick harness used simulate(400, [.4, -.7, -.4, -1.6]) and exposure noise seed 241.
Both accepted the startup arguments, checked the submission through the lab adapter,
refused premature and repeated Run, and produced eight finite targets with a change
from the starting position. 241 used 22 samples including v1 and v2 and reached approach.
233 used 20 and reached unfold. A separate 233 trial with a frozen front image stayed
in ready pending a fresh image. Local logs are runs/desktop/trial{241,233}.txt and
runs/desktop/rehearse{241,233}.txt. On Windows with TRACK1_TEST_URDF and
TRACK1_CORRECTED_URDF set to the packaged model, unittest discovery for test_stack*.py
passed 13 and skipped 11 requiring original V2 console files.

The observed 241 spans alone cannot verify the full signature. Check doctor, camera
roles and physical clearance on site. Confirm staff can support manual sampling before
using the guide. Keep the launcher open for the whole session. Reopening needs a new survey.
No automatic reset, torque release or run. A successful Check is valid once for 120 seconds.
