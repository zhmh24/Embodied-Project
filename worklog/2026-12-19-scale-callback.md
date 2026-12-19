# Lift and Sort readiness on station 233

Base 90f0f54, feature/stack-console-kit. During Check the operator saw
`DummyPolicy` missing `cfg`. The archived desktop adapter only enables
normalized units. Reproducing a scale callback before the first camera frame
on the previous 233 kit raises the reported exception at arm construction.
The installed adapter traceback has not yet been inspected.

The lab wrapper now caches the optional callback and compares its values
with the live scales when the camera model is ready. The original live
scale validation still runs, including when the callback is absent. Reset
clears pending scales. A repeated matching callback preserves the arm objects.
No site files, calibration data, motion limits or controller targets change.

Repeat the [lab build](../LAB_CODEX.md) into a new folder. On Windows
Python 3.13, the no-wheel builds under runs/cfg-init passed
`check_bench_clearance.py --kit KIT` for both stations. Coverage includes
early, repeated, conflicting and absent callbacks. The 233 mock Lift test
used `check_bench.py lift --first --kit KIT --console ../local/robot_console_lab.py --adapter ../local/policy_adapter_lab.py`
and reached right_lift in both image scenarios. No devices were connected.
