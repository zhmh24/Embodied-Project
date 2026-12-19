# Rescue policy

Branch base 4a9c76b. The field kit and the offline experiment have separate controls.

## Field kit

Rebuild the station package from this branch following LAB_CODEX.md.
In the same shell as the normal launcher, set `export TRACK1_RESCUE=1`.
Use the existing Check and Run flow. Unset the variable and restart to turn it off.
This enables an additional dim-color estimate on Stack front frames and in
the Lift/Sort startup refit. Two gain masks must agree on the same frame.
This is not independent camera evidence. Existing device, collision, joint,
workspace and stop checks remain in place. No physical runs have been made.

## Offline simulation

From the project root, with the V2 scripts and repository in PYTHONPATH and
the SAPIEN worker available, use new output directories for every run.

```sh
python worklog/robust/run.py stack runs/rescue-stack --auto --feedback --raw --field-sim --rescue --stack-demos "$EAI/stack" --domains blind nominal --seeds 186000 186017 186024
python worklog/robust/run.py lift runs/rescue-lift --auto --feedback --raw --rescue --domains nominal mixed --seeds 186000 186017
python worklog/robust/run.py sort runs/rescue-sort --auto --feedback --raw --rescue --domains nominal mixed --seeds 186000 186017
```

For Stack control omit both --rescue and --stack-demos. The blind domain
zeros wrist pixels. Field simulation uses FieldStack with synthetic frame
timing, not the physical station startup sequence. Rescue can try another
pickup after rescan and changes the virtual viewpoint on an early exit,
without resetting the scene or clock. It stops retrying near timeout and
does not replay right-arm Sort after entering the left-arm phase. Contact
still counts as a failure. The offline recovery moves do not check physical
clearance and must stay in the simulation runner.

The optional index uses closing joints to retrieve five neighboring grasps
and adds up to ten ticks of median close-to-lift delay on retry only. It
does not replay trajectories. 84 usable demonstrations were indexed.
The targeted Stack pairs scored 1/3 vs 3/3 blind and 3/3 vs 3/3 nominal.
The retry alone had already passed these cases in a previous experiment.
Lift and Sort passed two nominal and two mixed simulations each. These
small checks do not estimate hardware performance.

## Red grasp first

Use a fresh extraction of the matching lab package and follow its START file,
including doctor, Reset and Check. In the extracted directory run one of these
commands with a fresh session name. This is an optional Stack mode only.

```sh
TRACK1_GRASP_FIRST=1 python field_241/field.py console red1
TRACK1_GRASP_FIRST=1 python field_233/field.py console red1
```

Keep both cubes visible for startup clearance. The arm verifies its grasp,
raises the red block, then attempts a short transfer if the green target is
reliable and the elevated path is reachable. It holds closed and does not
lower or release the block. Follow the operator's procedure to end the trial
and recover the block. A hold command is not a success detector. Omitting
the variable restores normal Stack behavior. Live camera freshness, workspace,
grasp, device and folded-start checks remain active. An invalid wrist feed
can still prevent startup. No live run has been performed.

Use the Stack simulation command above with --grasp-first. Omit --rescue and
--stack-demos to evaluate the regular simulated grasp logic. The red_held
diagnostic requires a hold phase spanning at least 30 ticks, a rise of 50 mm
at the sampled endpoints during the hold and no reported arm contact. The
toward diagnostic also requires a final horizontal distance reduction of at
least 10 mm relative to the initial green center. These are engineering
proxies, not grading criteria. The stable field retains full Stack semantics.

## Intent mode for all three tasks

Use a fresh lab build. Follow the START file for doctor, station selection,
placement, Reset, Check readiness and operator approval. In the same shell
enable the option before starting the GUI. For station 233 change S to 233.

```sh
export TRACK1_INTENT=1
S=241
python field_$S/bench.py lift lift01
# Close the GUI before launching a different task. Use new session names.
python field_$S/field.py console stack01
python field_$S/bench.py sort sort01
```

Lift waits for jaw feedback before raising red. Stack uses grasp-first and
tries extra inward lift poses at long reach. Sort still needs a verified red
release and parked right arm to start the left. The left arm holds green
at the elevated destination. If a lower plan is unavailable, the right
arm may remain holding red. The operator must arrange safe recovery with
staff before changing tasks. Never reach into an active arm's workspace.
Unset TRACK1_INTENT and relaunch to restore normal mode. The separate
TRACK1_RESCUE and TRACK1_GRASP_FIRST flags are not needed.

Offline evaluation adds --intent --dim to the normal simulator runner with
--auto --feedback --raw. Stack also needs --field-sim and supports --wrist-crop.
The dim test multiplies RGB by 0.38 and crop blacks out the left 240 wrist
columns. These are synthetic stressors. intent_met requires a 50 mm lift
and no reported arm contact. Lift must finish elevated. Stack requires
the held and toward conditions above. Sort also needs 50 mm movement
in each color's intended direction and green ending at least 50 mm up.
The normal stable score is unchanged. No grading guarantee is implied.

## Top-only Stack

Build a fresh lab kit and follow its START file for doctor, device binding,
Reset, Check and Run. Use the matching station and a new session name.

```sh
export TRACK1_INTENT=1
export TRACK1_TOP_ONLY=1
S=241  # or 233
python field_$S/field.py console top01
```

Keep the wrist device connected and configured. The course console and
session recorder still require both streams. The Stack controller uses
only fresh overhead RGB, joint feedback and the calibrated gripper band.
A folded startup still needs both cubes for path clearance. Check the
estimated red and green centers against the actual layout. Stop and
recheck if the camera or base moves. A closed hold requires staff-assisted
recovery. Unset TRACK1_TOP_ONLY to restore wrist verification.

Lift and Sort already use overhead RGB. Launch them with the intent commands
above. Top-only affects the field Stack controller, not other tasks.

For simulation use --field-sim --top-only --dim --auto --feedback --raw
with --domains offset offsetblind mixedblind and seeds 190001 through 190008.
The offset test shifts camera XY by (+12,-9) mm and pitches it by 2 degrees.
On these eight layouts 7/8 held red and moved closer to green under each
condition. Offset and offsetblind had identical paired histories and final
diagnostics. The simulator uses the tape registration routine without the
physical station's device checks, fresh-frame timing or low-start unfolding.
The real station uses its own registration and clearance checks. No physical
run or real success rate is claimed.

Optional Stack wrist hint for the overhead launch above
-------------------------------------------------------
Also export `TRACK1_WRIST_HINT=1` before opening the console. This keeps
the overhead checks mandatory. Only an accepted full overhead detection
can receive a 15% wrist adjustment (at most 0.225 mm). Missing, blank,
repeated or inconsistent estimates leave the overhead estimate unchanged.
Unset TRACK1_WRIST_HINT for strict overhead-only operation.
