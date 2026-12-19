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
