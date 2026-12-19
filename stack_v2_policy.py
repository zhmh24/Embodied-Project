"""Select this file in Track 1 Console V2, Stack, Normalized."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from joint_units import SINGLE_LIMITS_DEG, normalized_to_degrees, degrees_to_normalized

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from track1.arm_spec import TARGET_DELTA_LIMIT
from track1.stack_mount import stack_urdf
from track1.stack_v2 import ConsoleStack, matrix


@dataclass
class DummyPolicyConfig:
    policy_type: str = "single_arm"


class DummyPolicy:
    def __init__(self, config):
        if config.policy_type != "single_arm":
            raise ValueError("This policy is for right-arm Stack only")
        self.reset()

    def reset(self):
        if getattr(self, "worker", None) is not None:
            self.worker.shutdown(wait=True, cancel_futures=True)
        self.worker = self.pending = None
        if getattr(self, "plan", None) is not None:
            self.plan.close()
        self.normalized = False
        self.scale = self.plan = self.command = self.controller = None
        self.table_fit = self.stack_mode = None
        self.phase = "ready"
        self.remaining = 0
        self.finished = False
        self.hold = None
        self.station_fk = None
        self.camera_hold = None
        self.wait_native = None
        self.recheck_after = 0

    def enable_normalized(self):
        self.normalized = True

    def set_normalized_scales(self, scales, *, calibration=None, urdf=None, via_v2=False):
        if not self.normalized or self.plan is not None:
            raise RuntimeError("Reset in Normalized mode before configuring Stack")
        scale = matrix(scales["right_arm"], (6,)).copy()
        spans = scale[:5] * (4095 * 200 / 360)
        if (scale[5] != 1 or np.any(spans < 1) or np.any(spans > 4095.001)
                or not np.allclose(spans, np.rint(spans), atol=.001)):
            raise ValueError("Invalid V2 right arm encoder calibration")
        path = os.environ.get("STACK_V2_CALIBRATION")
        if calibration is None and not path:
            raise RuntimeError("Set STACK_V2_CALIBRATION to the measured camera JSON")
        cfg = dict(calibration) if calibration is not None else json.loads(Path(path).read_text())
        profile = json.loads((ROOT/"track1/stack_v2_profile.json").read_text())
        if "jaw_profile" in cfg:
            profile = cfg["jaw_profile"]
        lo, hi = profile["band"]
        if not (0 <= profile["close"] < lo < profile["width"] < hi <
                min(profile["approach"], profile["release"]) <=
                max(profile["approach"], profile["release"]) <= 100
                and type(profile["settle_steps"]) is int and 1 <= profile["settle_steps"] <= 30):
            raise ValueError("Invalid jaw calibration")
        # Both historical configs use visual_feedback with different semantics.
        # Robust geometry also specifies rigid_tracking or auto_table.
        for key in ("visual_feedback", "placement_feedback", "async_feedback", "outer_contours",
                    "cross_view", "rigid_tracking", "auto_table", "auto_base_height"):
            if type(cfg.get(key, False)) is not bool:
                raise ValueError(f"{key} must be a boolean")
        legacy = any(cfg.get(k) for k in ("placement_feedback", "async_feedback", "outer_contours"))
        legacy |= bool(cfg.get("visual_feedback") and not (cfg.get("rigid_tracking") or cfg.get("auto_table")))
        mode = cfg.get("stack_mode", "feedback" if legacy else "geometry")
        if mode not in ("geometry", "feedback", "fusion"):
            raise ValueError("Unknown stack_mode")
        # Only the calibrated cross-view geometry path supports recovery.
        if (mode == "geometry" and cfg.get("rigid_tracking") and cfg.get("cross_view")
                and cfg.get("encoder_contact", True) and "geometry_recovery" not in cfg):
            cfg["geometry_recovery"] = dict(active_view=True, grip_evidence=True,
                                            seat_confirmation=True)
        backend = ConsoleStack
        if "geometry_recovery" in cfg:
            if mode != "geometry":
                raise ValueError("geometry_recovery is available only with stack_mode=geometry")
            from track1.stack_recovery import RecoveryStack
            backend = RecoveryStack
            # Robust tracking uses one height estimator. The original two-view
            # estimator remains available via explicit auto_base_height=true.
            if (cfg.get("auto_table") and not cfg.get("auto_base_height")
                    and isinstance(cfg["geometry_recovery"], dict)
                    and cfg["geometry_recovery"].get("active_view")):
                cfg.setdefault("geometry_calibration",
                               dict(front=True, multi_view=True, table_height=True))
        if "geometry_calibration" in cfg:
            if mode != "geometry" or "geometry_recovery" not in cfg:
                raise ValueError("Self-calibration requires calibrated Stack geometry")
            if cfg["geometry_calibration"] != {}:
                from track1.stack_selfcal import SelfCalStack
                backend = SelfCalStack
        if "stack_station" in cfg and "stack_field" not in cfg:
            raise ValueError("A station requires stack_field")
        if "stack_field" in cfg:
            if calibration is None and os.environ.get("TRACK1_V2_OFFLINE") != "1":
                raise ValueError("Use the unified policy_v2 entry for a field station")
            if cfg.get("domain") in ("measured", "live_estimate"):
                if not via_v2 or cfg.get("offline_only"):
                    raise ValueError("A measured field station requires unified V2 preflight")
            elif not (cfg.get("domain") == "offline" or cfg.get("offline_only") is True):
                raise ValueError("Choose measured V2 or an explicit offline fixture")
            if mode != "geometry" or not cfg.get("geometry_calibration"):
                raise ValueError("stack_field needs robust Stack geometry")
            from track1.stack_field import FieldStack
            backend = FieldStack
            if "stack_station" in cfg:
                from track1.stack_station import StationStack
                from track1.kinematics import UrdfKinematics
                backend = StationStack
                urdf = urdf or os.getenv("STACK_V2_URDF") or stack_urdf()
                self.station_fk = UrdfKinematics(urdf)
        if mode == "feedback":
            from track1.feedback_v2 import ConsoleStack as backend
            if cfg.get("auto_table") or cfg.get("rigid_tracking"):
                raise ValueError("Disable auto_table and rigid_tracking for feedback mode")
            if "stack_mode" in cfg:
                cfg.setdefault("visual_feedback", True)
                cfg.setdefault("placement_feedback", True)
        elif cfg.get("async_feedback") or cfg.get("outer_contours"):
            raise ValueError("async_feedback and outer_contours require feedback mode")
        elif mode == "geometry" and cfg.get("placement_feedback"):
            raise ValueError("Select fusion for geometry with placement feedback")
        self.controller = backend(urdf or os.getenv("STACK_V2_URDF") or stack_urdf(),
                                  cfg, scale, SINGLE_LIMITS_DEG)
        self.controller.placement_feedback = mode == "fusion" or (
            mode == "feedback" and cfg.get("placement_feedback") is True)
        self.stack_mode = mode
        if cfg.get("async_feedback") is True:
            if not self.controller.visual_feedback:
                raise ValueError("async_feedback requires visual_feedback")
            self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stack-rgb")
        self.controller.profile = profile
        self.controller.release_minimum = (hi + profile["release"]) / 2
        self.controller.settle_steps = profile["settle_steps"]
        if getattr(self.controller, "seat_confirmation", False) and profile["settle_steps"] < 6:
            raise ValueError("Seat confirmation requires a stationary hold of at least six ticks")
        self.calibration = cfg
        self.scale = scale

    def _observe(self):
        if self.reading is None:
            images = {view: rectify(self.images[view]).copy()
                      for view, rectify in self.controller.rectify.items()
                      if view == "front" or not getattr(self.controller, "top_only", False)}
            if os.getenv("TRACK1_INTENT") == "1":
                from track1.front_cube import recover_dim_rgb
                images["front"] = recover_dim_rgb(images["front"])
            if getattr(self.controller, "wrist_hint", False):
                frame = self.images.get("wrist")
                rectify_wrist = self.controller.rectify.get("wrist")
                if (rectify_wrist is not None and isinstance(frame, np.ndarray)
                        and frame.dtype == np.uint8 and frame.shape == (480, 640, 3)):
                    images["wrist"] = rectify_wrist(frame).copy()
            self.reading = {"state": {"right_arm": self.joints}, "image": images}
        return self.reading

    def get_action(self, inputs):
        monitor = getattr(sys.modules.get("track1.stack_record"), "ACTIVE", None)
        episode = monitor.current if monitor else None
        if episode is None:
            # The lab launcher keeps Check separate from scored runs. Give
            # the operator model coordinates to compare with the static arm.
            checking = monitor is not None and self.plan is None
            target = self._predict(inputs)
            if checking:
                self._show_start_geometry()
            return target
        stamp, start = time.time(), time.perf_counter()
        target = None
        try:
            target = self._predict(inputs)
            return target
        finally:
            try:
                episode.capture(self, inputs, target, stamp, (time.perf_counter()-start)*1000)
            except Exception as exc:
                print("Stack diagnostic sample skipped:", exc, flush=True)

    def _show_start_geometry(self):
        p = self.controller
        tip = p._tip_transform(self.joints[:5])[:3, 3] * 1000
        print("Stack geometry, right base, mm. Predicted tip XYZ", np.round(tip, 1),
              "red XY", None if p.pickup_xy is None else np.round(np.asarray(p.pickup_xy) * 1000, 1),
              "green XY", None if p.goal_xy is None else np.round(np.asarray(p.goal_xy) * 1000, 1),
              flush=True)
        if tip[2] < 0:
            print("Check calibration before running. Predicted gripper frame is below the modeled table.",
                  flush=True)

    def _advance(self, q):
        # Initial readiness and post-grasp logic stay synchronous. During
        # open-jaw feedback, allow exactly one pending waypoint and keep
        # sending the last command until the measurement has been consumed.
        if self.worker is None or self.phase not in (
                "approach", "descend", "visual_correct", "pickup_clear", "visual_reacquire"):
            return next(self.plan, None)
        if self.pending is None:
            self.started = time.monotonic()
            self.images = {v: self.images[v].copy() for v in ("front", "wrist")
                           if isinstance(self.images.get(v), np.ndarray)}
            self.pending = self.worker.submit(next, self.plan, None)
        if not self.pending.done():
            return None
        waypoint = self.pending.result()
        self.pending = None
        # Do not apply a late result or a correction based on a moved arm.
        if time.monotonic() - self.started > .4 or np.max(abs(self.joints[:5] - q[:5])) > .025:
            self.controller.feedback_log.append(dict(status="stale_plan"))
            self.plan.close()
            return None
        return waypoint

    def _encode_command(self):
        degrees = np.r_[np.rad2deg(self.command[:5])*self.controller.sign+self.controller.zero, self.command[5]]
        native = degrees_to_normalized(degrees, self.scale)
        if self.stack_mode != "feedback":
            self.controller.record_command(native)
        return native

    def _predict(self, inputs):
        if self.scale is None:
            raise RuntimeError("Select Stack with Normalized enabled and supply V2 scales")
        if inputs["prompt"].strip().lower() != "stack the red cube on the green cube":
            raise ValueError("Unsupported task, select Stack")
        native = matrix(inputs["state"]["right_arm"], (6,))
        if np.any(abs(native[:5]) > 100) or not 0 <= native[5] <= 100:
            raise ValueError("Invalid normalized observation")
        station = self.station_fk is not None
        images = inputs.get("images") or {}
        views = ("front",) if getattr(self.controller, "top_only", False) else ("front", "wrist")
        for view in views:
            frame = images.get(view)
            if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.shape != (480, 640, 3):
                if station:
                    return self._wait_camera(native, "missing_" + view)
                raise ValueError("Expected 640x480 RGB uint8 for both cameras")
        q = normalized_to_degrees(native, self.scale).astype(float)
        q[:5] = np.deg2rad((q[:5]-self.controller.zero)*self.controller.sign)
        if self.pending is None:
            self.joints, self.images, self.reading = q, images, None
        self.controller.record_width(q[5])
        if "geometry_recovery" in self.calibration:
            self.controller.record_state(q, self.phase)
        gate = getattr(self.controller, "frame_gate", None)
        if gate is not None:
            gate.update(images, q)
            if station and (gate.invalid or max(gate.age.values()) > 9):
                return self._wait_camera(native, "invalid_or_frozen_view")
            if self.plan is None and gate.invalid:
                raise ValueError("No usable image at startup")
        if station:
            if self.wait_native is None:
                self.wait_native = native.astype(np.float32).copy()
            if self.camera_hold is not None:
                if gate and (gate.settled < 2 or max(gate.age.values()) >= min(4, gate.settled)):
                    return self.camera_hold.copy()
                if (self.plan is not None and self.command is not None and
                        np.max(abs(self.command[:5]-q[:5])) > .05):
                    self.controller.status("tracking_error_after_frame_loss")
                    return self.camera_hold.copy()
                self.camera_hold = None
                self.controller.status("")
            if not self.controller.start_checked:
                target = self.controller.startup(q, images["front"], self.station_fk)
                if target is not None:
                    if self.controller.reason != "unfold":
                        if self.controller.fold and self.controller.fold.blocked:
                            return self._wait_camera(native, self.controller.fold.blocked)
                        return self.wait_native.copy()
                    self.command = target.copy()
                    self.wait_native = None
                    return self._encode_command()
            if self.plan is None and self.controller.clock < self.recheck_after:
                return self.wait_native.copy()
        if self.plan is None:
            self.table_fit = None
            if self.stack_mode != "feedback":
                front = images["front"]
                if os.getenv("TRACK1_INTENT") == "1":
                    from track1.front_cube import recover_dim_rgb
                    front = recover_dim_rgb(front)
                self.table_fit = self.controller.align_front(self.calibration, front, "stack")
            self.command = q.copy()
            self.plan = self.controller.phases(self._observe)
        limit = np.r_[TARGET_DELTA_LIMIT[:5], 1.5]
        if self.remaining == 0 and not self.finished:
            if gate is not None:
                decision = gate.gate(self.phase)
                if decision == "wait":
                    return self._encode_command()
                if decision == "stop":
                    if station:
                        return self._wait_camera(native, "waiting_for_settled_view")
                    self.controller._log("stale_or_moving", age=dict(gate.age))
                    self.plan.close()
            waypoint = self._advance(q)
            if self.pending is not None:
                return self._encode_command()
            if waypoint is None:
                if station and self.phase == "ready":
                    self.plan = None
                    self.recheck_after = self.controller.clock + 6
                    if self.controller.reason != "outside_checked_region":
                        self.controller.status("reacquire_targets")
                        self.controller.request_clear_view(q)
                    return self.wait_native.copy()
                self.finished = True
                if self.phase == "ready":
                    raise RuntimeError("No Stack pickup plan. Check RGB and calibration")
                if self.phase not in ("retreat", "reseat_retreat"):
                    # Stop driving toward an unachieved seat or grasp. Latch
                    # the arm pose once and keep the jaw command unchanged.
                    self.hold = np.r_[q[:5], self.command[5]]
            else:
                if station:
                    self.controller.status("")
                    self.wait_native = None
                self.phase = waypoint.phase
                self.remaining = waypoint.steps
                self.target = matrix(waypoint.target, (6,)).copy()
                grip = self.target[5]
                # The planner only emits discrete close, approach and release setpoints.
                key = {0.: "close", .60: "approach", .65: "release"}.get(grip)
                if key is None:
                    raise ValueError("Unexpected Stack jaw target")
                self.target[5] = self.controller.profile[key]
        if not self.finished:
            # V2 sends absolute commands. Reproduce the simulator's arm slew
            # limit from the last command, never from a deflected measurement.
            self.command += np.clip(self.target-self.command, -limit, limit)
            self.remaining -= 1
        elif self.hold is not None:
            self.command += np.clip(self.hold-self.command, -limit, limit)
        return self._encode_command()

    def _wait_camera(self, native, reason):
        """Latch once. Never restart a partially executed plan or release a held cube."""
        self.controller.status(reason)
        if self.camera_hold is None:
            self.camera_hold = native.astype(np.float32).copy()
            if self.command is not None and self.plan is not None and not self.finished:
                # The measured arm can lag by a waypoint. Keep exactly the
                # last issued target while pausing the generator. Recapturing
                # the lagging encoder pose would prevent tracking recovery.
                self.camera_hold = self._encode_command().copy()
            elif self.command is not None:
                self.camera_hold[5] = self.command[5]
            if self.controller.frame_gate:
                self.controller.frame_gate.settled = 0
                self.controller.frame_gate.waits = 0
            self.controller.samples.clear()
            self.controller.last_xy = None
        self.controller.record_command(self.camera_hold)
        return self.camera_hold.copy()
