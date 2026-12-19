"""Station-bound V2 Stack geometry. No stored overhead pose or tape fallback."""
import os

import cv2
import numpy as np

from track1.console_policy import ArmMap
from track1.stack_field import FieldStack, jaw_profile
from track1.stack_startup import FoldedStart

SPANS = [2574, 2376, 2217, 2256, 4095]
JAW = [1799, 3529, -396]


def attach_station(camera, top, *, empty, loaded, closing, opening, table_z_mm,
                   session, verified=False, low_start=False):
    """Combine a checked mount and independent per-device measurements for V2 setup.

    Camera and arm calibration must be obtained separately. The mount check alone
    never validates the arm. This function does not read or control a robot.
    """
    if (not session or top.get("session") != session or top.get("state") != "checks_passed"
            or top.get("station") != "241" or top.get("view") != "raw"
            or camera.get("station") != "241"):
        raise ValueError("Expected the current 241 raw-view mount check")
    if camera.get("front_K") != top["front_K"] or camera.get("front_dist") != top["front_dist"]:
        raise ValueError("Top calibration does not match the camera")
    if verified and (camera.get("domain") != "measured" or camera.get("offline_only")
                     or camera.get("valid_for_hardware") is False):
        raise ValueError("Offline estimates cannot become a measured camera")
    cfg = dict(camera)
    cfg.update(domain="measured" if verified else "offline", offline_only=not verified,
               front_from_base=top["front_from_base"], stack_mode="geometry",
               visual_feedback=True, cross_view=True, auto_table=True, rigid_tracking=True,
               geometry_recovery=dict(active_view=True, grip_evidence=True, seat_confirmation=True),
               geometry_calibration=dict(front=False, multi_view=True, table_height=True),
               jaw_profile=jaw_profile(empty, loaded, closing, opening),
               stack_field=dict(color=True, fresh_frames=True, jaw_key=JAW.copy()),
               stack_station=dict(station="241", session=session, view="raw", verified=verified,
                                  table_z_mm=table_z_mm, region_mm=top["region_mm"],
                                  check_mm=list(top["error_mm"].values()), low_start=low_start))
    return cfg


class StationStack(FieldStack):
    def __init__(self, urdf, calibration, scale, limits):
        c = calibration
        opts = c["stack_station"]
        self.station_z = -float(opts["table_z_mm"])*.001
        super().__init__(urdf, c, scale, limits)
        self.estimated = c.get("domain") == "live_estimate"
        self.live = self.estimated or c.get("domain") == "measured"
        self.sim_survey = opts.get("sim_survey", False)
        if type(self.sim_survey) is not bool or (self.live and self.sim_survey):
            raise ValueError("Yaw survey is for offline simulation only")
        self.reason = ""
        self.start_checked = False
        self.session = opts["session"]
        if (not isinstance(self.session, str) or not self.session.strip()
                or opts["station"] != "241" or opts["view"] != "raw"
                or list(self._arm_spans) != SPANS or c["stack_field"].get("jaw_key") != JAW
                or not abs(self.station_z) <= .02 or type(opts["low_start"]) is not bool
                or self.high_rescan or self.high_support_check or self.front_fit
                or not (self.grip_evidence and self.seat_confirmation and self.refined_tracking)
                or c.get("async_feedback") or c.get("placement_feedback")):
            raise ValueError("Check station, spans, wrist and Stack geometry settings")
        if self.live and (c.get("tasks") != ["stack"]
                          or c["calibration_ids"]["right_arm"] != "so101_rf"
                          or os.environ.get("STACK_241_SESSION") != self.session):
            raise ValueError("Confirm this 241 calibration and raw camera session at launch")
        self.arm = ArmMap(c["arms"]["right"])
        self.region = np.asarray(opts["region_mm"], dtype=np.float32)
        saved = self.estimated and opts.get("source") == "saved_corners"
        if self.estimated:
            if (opts.get("source") not in ("live_tape", "live_stripes", "known_blocks", "saved_corners", "check_view")
                    or opts.get("verified") is not False or not opts["low_start"]):
                raise ValueError("Expected a first-attempt camera estimate")
            if saved:
                view = c["saved_view"]
                residual = np.asarray(view["residual_px"], float)
                if (view["station"] != opts["station"] or not view["origin"]
                        or residual.shape != (4,) or not np.all((residual >= 0) & (residual <= 3.5))):
                    raise ValueError("Invalid station camera corners")
            errors = np.asarray(opts["projection_errors_mm"], float)
        else:
            if self.live and opts.get("verified") is not True:
                raise ValueError("Unverified measured profile")
            errors = np.asarray(opts["check_mm"], float)
        if (self.region.ndim != 2 or self.region.shape[1] != 2 or len(self.region) < 4
                or not np.isfinite(self.region).all() or errors.ndim != 1
                or not np.isfinite(errors).all() or np.any(errors < 0)):
            raise ValueError("Invalid work region or projection errors")
        if (not self.estimated or opts["source"] == "known_blocks") and (len(errors) < 2 or np.any(errors > 3)):
            raise ValueError("Reference checks missing or outside 3 mm")
        self.region = cv2.convexHull(self.region)
        if cv2.contourArea(self.region) < 2000:
            raise ValueError("Insufficient surveyed area")
        self.fold = FoldedStart(self, urdf, self.arm) if opts["low_start"] else None
        self.consecutive = 0
        self.last_xy = None
        self.recent_centers = []
        self.next_arc_check = 0
        self.reobserve_fold = False
        self.view_retries = 0

    def _tip_transform(self, angles):
        pose = super()._tip_transform(angles)
        pose[2, 3] += self.station_z
        return pose

    def align_front(self, cfg, rgb, task):
        if self.estimated:
            return dict(source=cfg["stack_station"]["source"], session=self.session)
        # A mount change requires new references, never a saved tape homography.
        return dict(source="checked_cubes", session=self.session)

    def status(self, reason):
        if self.reason != reason:
            self.reason = reason
            if reason:
                self._log(reason)
                print("Stack 241", self.session, reason, flush=True)

    def inside(self, xy):
        return (xy is not None and np.isfinite(xy).all()
                and cv2.pointPolygonTest(self.region, tuple(np.asarray(xy, float)*1000), False) >= 0)

    def _stack_phases(self, observe):
        from track1.scripted_lift import Waypoint
        for attempt in range(2):
            started = False
            for waypoint in super()._stack_phases(observe):
                support_ok = self.inside(self.goal_xy) or (self.grasp_first and self.goal_xy is None)
                if not started and not (self.inside(self.pickup_xy) and support_ok):
                    self.status("outside_checked_region")
                    return
                started = True
                yield waypoint
            if (not self.sim_survey or started or attempt or self.phase != "ready"
                    or self.pickup_xy is not None or not self.frame_gate or not self.fold):
                return
            # Simulator experiment only. Use the existing high, open-jaw yaw
            # survey, then acquire the scene again without invoking align_table.
            reading = observe()
            target = self._pan_target(reading)
            if target is None:
                return
            state = reading["state"]["right_arm"]
            if not self.fold.valid(state):
                return
            # All parts of both fingers must clear even the top face of a cube.
            for q in np.linspace(state[:5], target, 20):
                if self.fold.floor_height(np.r_[q, state[5]]) < .065:
                    return
            self._log("station_survey")
            yield Waypoint("field_survey", np.r_[target, .60], 28)
            state = observe()["state"]["right_arm"]
            if np.max(abs(state[:5]-target)) > .04 or state[5] < self.release_minimum:
                return

    def record_width(self, percent):
        # The 241 archive has no verified grasp labels. Require the existing
        # six samples and a checked trial lift. Top-only uses projected red
        # contours for the trial, default mode uses wrist evidence.
        self.held_ticks = 0

    def request_clear_view(self, q):
        """Only before the first waypoint. Retry from a checked rising arc once."""
        self.view_retries += 1
        if (self.fold is None or self.fold.start is not None or self.reobserve_fold
                or self.frame_gate is None
                or self.view_retries < 2
                or self.pickup_xy is not None or self.phase != "ready"
                or self.reason == "outside_checked_region" or not self.fold.valid(q)
                or self._tip_transform(q[:5])[2, 3] >= .065):
            return
        self.reobserve_fold = True
        self.start_checked = False
        self.last_xy = None
        self._log("request_clear_view")

    def start_centers(self, image):
        rgb = self.rectify["front"](image)
        items = []
        for color in ("red", "green"):
            xy = self.locator.locate(rgb, color, max_residual_px=5)
            if not self.inside(xy):
                xy = self.locator.locate_oriented(rgb, color, max_residual_px=3)
            if not self.inside(xy):
                return None
            items.append(xy)
        return np.asarray(items)

    def startup(self, q, image, fk):
        """Return a hold/arc command until the original start gate has passed."""
        from policy_v2 import check_start
        fold = self.fold
        if fold and fold.start is not None:
            target = fold.advance(q)
            if target is not None:
                self.status(fold.blocked or "unfold")
                return target
            if self.reobserve_fold and self.frame_gate:
                gate = self.frame_gate
                if gate.settled < 2 or gate.age["front"] > 0 or gate.invalid:
                    self.status("settling_after_unfold")
                    return q
        elif self.reobserve_fold or fk.transform(q[:5])[2, 3] <= .030:
            if not fold or not fold.valid(q):
                self.status("unverified_fold")
                return q
            if self.clock < self.next_arc_check:
                return q
            gate = self.frame_gate
            if gate and (gate.settled < 2 or gate.age["front"] > 0 or gate.invalid):
                if not self.reason:
                    self.status("need_fresh_start")
                return q
            xy = self.start_centers(image)
            if xy is None:
                self.last_xy = None
                self.reobserve_fold = False
                self.status("need_visible_cubes")
                return q
            if self.last_xy is None:
                self.recent_centers.clear()
            if self.last_xy is None or np.max(np.linalg.norm(xy-self.last_xy, axis=1)) > .003:
                self.consecutive = 1
            else:
                self.consecutive += 1
            self.last_xy = xy
            # A single noisy observation need not restart confirmation. Keep
            # the latest centers for collision checks, never a stale average.
            if self.estimated and self.consecutive < 3:
                self.recent_centers = (self.recent_centers + [xy.copy()])[-5:]
                if len(self.recent_centers) >= 3:
                    dist = np.linalg.norm(np.asarray(self.recent_centers)-xy, axis=2)
                    if np.count_nonzero(dist.max(axis=1) <= .003) >= 3:
                        self.consecutive = 3
                        self._log("startup_consensus",samples=len(self.recent_centers))
            else:
                self.recent_centers.clear()
            if self.consecutive < 3:
                self.status("confirm_cube_positions")
                return q
            if not fold.plan(q, xy):
                self.reobserve_fold = False
                if self.reason != "unverified_swept_clearance" and np.isfinite(fold.minimum).all():
                    self._log("fold_margin", minimum_mm=(fold.minimum*1000).tolist())
                self.status("unverified_swept_clearance")
                self.next_arc_check = self.clock + 9
                return q
            self._log("fold_checked", minimum_mm=(fold.minimum*1000).tolist(),degrees=fold.arc_degrees)
            self.status("unfold")
            return fold.advance(q)
        try:
            check_start(fk, q)
        except ValueError:
            self.status("check_start_pose")
            return q
        self.start_checked = True
        self.status("")
        return None
