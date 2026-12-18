# First attempt before enhanced calibration, December 19

Local branch feature/stack-console-kit, base 399ac4f. The packaged launchers
in runs/estimate-first replace the older startup workflow for this experiment.
Keep generated ZIPs, recordings and course assets local. See START_241.txt
and START_233.txt for lab use. Each launcher starts the GUI only.

## Change in behavior

A fresh session can pass Check and begin a task using a current front image,
the station lens model and the known course layout. Check and Run estimate
the projection separately. If the opening is broken, a second fit uses
stripe centers without needing a closed rectangle. A saved view can be
checked against live stripes or two independently measured placement
references supplied with --blocks-mm. A saved view alone is insufficient.
The camera fit depends on correct tape-to-base placement. Additional samples
on the same tape cannot detect a displaced table relative to the arm.

Stack uses the matching driver signature, stored joint and height offsets,
jaw estimates and wrist mounting prior. The new in-memory live_estimate
input has its own evidence and cannot be loaded from a profile file. It
uses the course pickup area instead of a manually surveyed polygon.
These estimates may be inaccurate. The measured route is still available
through --survey-only or manual collection. Collection disables automatic
startup in that session. No estimated file is promoted to a measured one.
Lift and Sort can now use the front estimate directly. They retain the
existing --camera and --stack modes and their own jaw and joint defaults.

## Offline verification

Build both lab kits with the wheel and model specified in the
[desktop notes](2026-12-18-stack-desktop.md). Follow the
[three-task commands](2026-12-18-three-benchmarks.md) with output
runs/estimate-first. For first attempts add --first to each harness,
including check_lab.py, and prefix output logs with first. For the
regression cases omit --first and prefix logs with enhanced.

Linux Python 3.12 first attempts used the copied lab controller and adapter
with mock devices, synthetic desk images, joint feedback and a substitute
Lift loop. Stack used the two station demo starts, a 420 mm overhead
camera and cubes at (202, 34) and (248, -10) mm. Both stations reached
approach with zero manual samples. Station 233 unfolded first. The harness
deliberately interrupts after detecting approach and at least 14 mock sends.
The EndTrial event in this test is expected. This is a startup test only.
Both passed the broken-corner Check and rejected a changed camera, missing
blocks, an unsupported map, repeat Run and Run during survey. Lift finished
the synthetic plan in 210 mock driver returns and Sort in 1,846 across both
arms on each station. Logs include live_registration and per-operation events.
Timing and grasp outcomes cannot be inferred from mock joint tracking.

## Remaining decisions

Item 1 of the [decision list](2026-12-19-first-motion.md) now means
no usable live registration, confirmed reference or approved measured
map after fallback. A blank session alone is no longer a stop. Items
2 through 11 remain open. The first-attempt path does not override console
readiness, driver, home, image, reach, joint or startup clearance checks.
