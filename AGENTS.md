# Track 1 project handoff

## Current state

- Team track: Embodied Artificial Intelligence 2026, Track 1, LeRobot SO-101. The course specifies four-person teams. The [midterm report](midterm/report.tex) records the project title and four team members. Task owners still need to be recorded.
- 2026-11-23: Reviewed the project announcement, real-world supplement, and reference evaluation script. Created the beginner-facing [Track 1 guide](track1_guide.html).
- 2026-11-24: Implemented Lift and Stack in SAPIEN/Gymnasium. The Lift scripted and front-RGB baselines each passed 20/20 seeded starts. The scripted Stack baseline passed 20/20 held-out starts and 48/50 additional starts. See the [Lift and Stack work log](worklog/2026-11-24.md).
- 2026-11-25: Implemented dual-arm Sort. The sequential scripted baseline passed 20/20 held-out starts and 50/50 additional starts. Green finishes left and red right. See the [Sort work log](worklog/2026-11-25.md) and [replay](docs/history/sort_progress.html).
- 2026-11-25: Evaluated camera baselines for all three tasks. On seeds 100–119, Lift passed 20/20, Stack 15/20, and Sort 20/20. Audited the released 250 demonstrations and drafted the [midterm report](midterm/README.md). Dataset training and hardware evaluation are pending. See the [camera and data work log](worklog/2026-11-25-midterm.md).
- The team uses HTML for human-facing project explanations and Git for its code and working records. As implementation begins, maintain detailed developer documentation and dated logs that another teammate can use to repeat or continue the work.

## Project communication

- Write long-form project feedback in HTML.
- While the user is exploring design preferences, try a distinct visual direction with each new project HTML deliverable and use their feedback to guide the next version.
- Vary the reading order, section grouping, and placement of examples when experimenting with HTML layouts. Organize the text around what the reader needs to understand first.

## Course sources

| Local source | What it establishes |
| --- | --- |
| [Project announcement](project_announcement.pdf) | Milestones and scoring on p. 1, report and presentation requirements in §§1–3, Track 1 in §4 (pp. 2–4), final submission in §6. |
| [Track 1 real-world details](track1_details/track1_realworld_details.pdf) | Tabletop measurements and start regions (Figures 2, 4–6), cameras, target joint control, test session, and course demonstration counts. |
| [Reference package README](track1_details/track1_reference_scripts/README.md) and [dummy evaluator](track1_details/track1_reference_scripts/scripts/dummy_eval.py) | Illustrative camera and policy integration. The bundle includes a SO-101 URDF, meshes, and camera and calibration examples. Confirm the test runner contract with course staff. |

These relative course links resolve when the supplied course bundle is present alongside the repository. The lecture slides are available on the user's machine at `D:\文件\2026秋\具身` and can be consulted for background.

## Milestones and evidence

| Date | Submission | Evidence |
| --- | --- | --- |
| Dec 2, 2026 | Midterm written report (5 points) | About one page, two pages maximum. State the topic and team members, detailed remaining timeline, actual technical progress and implemented methods, and preliminary visual or quantitative results. The official NeurIPS 2026 LaTeX template is recommended. |
| Dec 30, 2026 | In-class presentation (10 points) | Motivation, related work, setup, methodology, experimental results, robot or simulation video, strengths and limitations, and team contributions. |
| Jan 6, 2027 | Final written report (20 points) | Complete workflow, training and evaluation details, figures or tables, failure cases, limitations, and lessons learned. Upload one ZIP with source, report, checkpoints, configs, run instructions, and required custom-task assets through Web Learning. |

The announcement lists a written report for the midterm. A separate repository hand-in is unverified. The supplement describes one on-site robot session of about 30 minutes, tentatively in Week 14, with logistics due after the midterm deadline. Teams using their own machine for the test need to contact the TAs in advance.

Suggested first milestone for the team: a seeded Lift attempt with a rendered frame or clip, plus a short explanation of what worked and what failed. The course asks for preliminary results at midterm. A finished Lift baseline and a seeded batch would strengthen the report if available. Identify any report numbers that come from a scripted collector.

## Track 1 technical requirements

- Use the SO-101 as the primary platform. The rubric awards one simulation point per Gym-style task. Use the course diagrams for the tabletop layout, object sizes, and initial and target regions. Approximate physical geometry and basic visuals are acceptable per the supplement.
- **Lift:** Right arm, one 3 cm red cube in the right region, grasp and lift at least 5 cm above the tabletop. Record the height reference used by the evaluator.
- **Stack:** Right arm, red and green 3 cm cubes in the right region, red centered on top of green and stable. Define placement and settling tolerances in the evaluation configuration.
- **Sort:** Both arms, two 3 cm cubes initially in the middle region. For project implementation and evaluation, follow the completed example in Figure 6: green finishes in the left outer region and red in the right outer region, both stable. Apply this mapping in the Sort configuration and record it with run results.
- Provide a repeatable reset, a step interface, a task-specific success predicate, and multiple seeded evaluation attempts. Document scene coordinates and frames, reset distributions, action interface, episode limits, and evaluation seeds. Report per-task success counts and rates with representative success and failure evidence.
- Keep simulator scoring and scripted demonstration generation distinct from deployable-policy evaluation. Simulator-only code may use privileged object poses. Deployable policy inputs are restricted to RGB, the task prompt, and robot proprioception. Hardware accepts target joint positions.
- The course dummy script uses front plus `wrist` for single arm and front plus `left_wrist` and `right_wrist` for dual arm. It samples RGB arrays of shape `(480, 640, 3)` and dtype `uint8`. The executed observation schema in the example uses `state.left_arm` and `state.right_arm` for single arm and `state.arm` for dual arm. The example inserts `prompt`, calls `get_action(observation)`, and consumes `float32` action chunks of shape `(horizon, 6)` or `(horizon, 12)`. Dual-arm actions concatenate left then right. The prose handout describes a “get actions” function and optional reset. Treat the dummy shapes and names as reference behavior. Verify final state keys, function signature, joint order, units, calibration, update rate, and chunk semantics when the official runner is available.
- Two wrist cameras and one front camera are available on the course rig. The real front camera exhibits noticeable lens distortion. The planned course host has an RTX 4070 with 8 GB VRAM, 32 GB system RAM, and an Intel Core i9-13900H.

### Grading reference

| Item | Points |
| --- | --- |
| Gym-style environments for all three benchmark tasks | 3, one per task |
| Collect trajectories above 50% success | 3, one per qualifying task |
| Deployable policy in simulation | 3 total. Per task: below 20% earns 0, 20–50% earns 0.5, above 50% earns 1. |
| Deployable policy on real robot, subject to access | 3 total. Per task: below 10% earns 0, 10–30% earns 0.5, above 30% earns 1. |
| Relevant literature review | 2 |
| Self-defined task and method | 6. Task complexity up to 3, method contribution up to 2, success up to 0.5, analysis up to 0.5. The success tiers are below 20%, 20–50%, and above 50%, corresponding to 0, 0.25, and 0.5. |
| Approved and feasible hardware deployment of the self-defined task | Up to 2 bonus |

Section 4.1 permits a new method on a benchmark. Confirm scoring for a method-only extension if the group wants to pursue the six-point self-defined item that way.

## Dataset work

The supplied archive `dataset.zip` and extracted `dataset/eai/` are local and ignored by Git. The audited LeRobot v3.0 release contains 50 Lift, 100 Stack, and 100 Sort episodes. See the [dataset audit notes](worklog/2026-11-25-midterm.md#course-demonstrations) for the archive checksum, camera and joint schemas, and outstanding calibration questions.

When preparing the course data for training:

1. Record access source, dataset ID or checksum and revision, actual episode and frame counts per task, and any course access or sharing terms. Preserve the original input separately from derived data.
2. Inspect a small sample per task. Record episode boundaries, available camera views, image shape and color convention, timestamps and cadence, prompt or task fields, state and action shapes, per-joint order and units, arm order, and whether recorded actions are commanded joint positions. Document which fields are verified and which are inferred.
3. For any conversion, document the input-to-output mapping, temporal alignment, required normalization, missing values, and frame or episode drops. Preserve episode IDs so results can be traced to sources. Check a sample visually and verify that observation and action records align before committing to a large conversion.
4. Split at the episode level and record split membership or a recipe with its seed. Keep the evaluation split independent of training. When mixing simulation and course data, preserve each trajectory's provenance and report domain-specific counts.
5. For team collection, record each attempted episode and its outcome before selecting successful demonstrations. Report accepted or rejected counts, the rejection criteria, and success over all attempts. Track simulator collector, deployable simulation, and hardware metrics separately.

## Developer records

As code is added, give teammates a runnable repository entry point with setup, configuration, data access, training and evaluation commands, and the conventions for camera, joint, and tabletop coordinates. Keep short progress entries in a dated work log, with links to longer run notes when needed. For each significant run, record:

- Task, date, purpose, Git commit, and any uncommitted changes.
- Launch command, environment and dependency versions, runtime or hardware if relevant, config path or snapshot, and seeds.
- Dataset revision or collection manifest, split, policy or collector name, observed inputs, and checkpoint.
- Successful episodes and attempts, success rule and episode limit, and notable failures. Link logs, metrics, figures, and videos from the run entry.
- Decisions, open questions, and the next action a teammate can pick up.

Commit original source, configs, reproducibility notes, and small summaries. Store large demonstrations, checkpoints, and generated media outside regular Git and add stable references to them in the relevant run notes. Verify what course materials can be shared before distributing the final bundle or publishing a repository.

## Open project coordination

- Confirm task owners and check the course platform for any midterm hand-in instructions beyond the announcement.
- Confirm recording units, calibration and the official runner interface. Log the answers in the dated project records.
