# First attempts under uncertainty, December 19

Base b377cd8 on feature/stack-console-kit. Use runs/estimate-and-retry and
its station-specific START files. The automatic first attempt assumes a
stable installation. A usable estimate can still miss the block. Preserve
the error in events.jsonl and count the actual outcome. Operator Check,
Run and Stop remain unchanged. No configuration changes to the lab console.

## Review of the [eleven startup cases](2026-12-19-first-motion.md)

| Case | What the automatic path now does | What can still block motion |
|---|---|---|
| 1–2. Camera | Try live outline and individual stripes. On Run reuse the matching live Check projection if both disappear. Otherwise try the station corners. Log stripe errors over 3 mm and map changes over 4 mm as camera_quality_warning. | No usable projection, invalid raw image or changed device binding. Only 241 has bundled historical corners. |
| 3–4. Target | Retry dim or unclear frames. Refit a rotated silhouette when the first center falls outside the region. A relative color mask can recover a dim cube. Lift and Sort log pickup_refit. | No distinct target or no fit in the task region. A fully occluded block cannot be inferred reliably. |
| 5. Change across frames | Stack rechecks current positions, bounds and startup path on Run. A shift above 4 mm logs pickup_replanned. During unfolding preparation, two matching observations among the prior four can corroborate the latest pair within 3 mm. | Continuing disagreement without a consistent target, or infeasible motion for current positions. |
| 6. Image availability | Up to three extra attempts 35 ms apart at the initial poll and at first observation. The read uses the course API, logs image_retry and checks Stop. | Persistent missing or frozen views, invalid shape or feed loss during execution. |
| 7. Device mapping | Keep the station-specific follower binding and original joint limits. | Unknown joint mapping, bad readings or wrong station. |
| 8–9. Folded start | Try the original 16 degree elbow arc first, then 14, 12, 18 and 20 if necessary. Retain angular sampling density, full clearance, final height, joint and tracking checks. | Unmodeled start, insufficient block separation, or no passing arc. |
| 10. Reach | If Lift or Sort has no first waypoint with the measured face direction, try the original default grasp direction and log pickup_axis_retry. Never restart a partially executed path. | Still unreachable or no feasible joint command. |
| 11. Readiness | No automated Run, Reset, token renewal or operator approval. | Consumed, changed or expired Stack Check. |

The 3 and 4 mm thresholds here are diagnostic choices. They do not
establish hardware accuracy. The optional explicit block references and
measured profiles retain their validation rules. A stale saved view can
produce consistent but wrong estimates. Physical clearance still needs
operator review. The two extra placement checks and contact survey remain
distinct from an automatic first attempt.

## Reproduction and evidence

Follow the [saved-view harness instructions](2026-12-19-saved-view.md)
with output runs/estimate-and-retry. Use first, enhanced and full prefixes
for local logs. Each station ZIP verified 1,502 manifest entries.

* Linux Python 3.12, copied lab controller and adapter, mock devices,
  substitute Lift loop and synthetic RGB. Each task recovered from a
  missing first camera poll on each station. With tape absent, dim blocks
  and an injected 5 mm stripe error, Lift completed its mock plan in 210
  driver returns and Sort in 1,846. Stack reached approach with a measured
  change in the fake encoders before deliberate EndTrial interruption.
* Stack observed 12.5 mm map drift in a moved-camera fixture. A separate
  8.4 mm map shift moved the estimated centers 7.0 and 7.3 mm. Both trials
  reached approach on both stations. Missing blocks and missing maps on
  233 were rejected. Check-map reuse was exercised separately.
* Isolated tests used synthetic clearance functions for short and long
  arcs and a blocked path, interleaved jitter for the confirmation window,
  and a stubbed first plan for grasp direction retry. These are branch
  coverage tests. They do not measure success or validate geometry.
* Windows offline regressions passed for the measured Lift and Sort paths
  and both 18- and 39-sample Stack surveys on both stations. Survey tests
  include activation, eight offline targets and rejection of stale Run.

Generated archives and logs stay local. The optional fallback
hook in the Lift and Sort sequence has no effect on standalone callers
without a retry_center method.
