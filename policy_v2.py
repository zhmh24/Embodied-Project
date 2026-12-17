"""Normalized SO-101 V2 entry point. Loaded by the course PolicyFileAdapter."""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from joint_units import SINGLE_LIMITS_DEG, degrees_to_normalized, normalized_to_degrees

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from swap_v2_policy import DummyPolicy as SwapPolicy
from stack_v2_policy import DummyPolicy as StackPolicy
from track1.console_policy import DummyPolicy as GeometryPolicy, DummyPolicyConfig, TASKS
from track1.stack_v2 import matrix, intrinsics, extrinsics
from track1.kinematics import UrdfKinematics
from track1.stack_record import SWAP_PROMPT


def check_start(fk, model):
    angles = model[:5]
    tip = fk.transform(angles)[:3, 3]
    if (np.any(angles < fk.limits[:5,0]) or np.any(angles > fk.limits[:5,1])
            or tip[2] <= .03):
        raise ValueError("Check calibrated joint direction, zeros and start height before moving")
    return tip


def scale_from_spans(values):
    spans = matrix(values, (5,))
    if (np.any(spans < 1) or np.any(spans > 4095) or not np.array_equal(spans, spans.round())):
        raise ValueError("Expected five integer encoder spans in [1,4095]")
    return np.r_[spans * (360.0 / 4095 / 200), 1.0]


def validate_scale(value):
    s = matrix(value, (6,))
    expected = scale_from_spans(np.rint(s[:5] * (4095 * 200 / 360)))
    if not np.allclose(s, expected, atol=1e-7, rtol=0):
        raise ValueError("Invalid degrees per normalized unit or jaw scale")
    return expected


def geometry_profile(cfg, scales):
    # Keep the old controller's degree/radian boundary inside the wrapper.
    front = dict(image_size=[640, 480], intrinsics=intrinsics(cfg["front_K"]),
                 world_to_camera=extrinsics(cfg["front_from_base"]),
                 distortion=cfg.get("front_dist", [0.]*5))
    if "rectified_intrinsics" in cfg:
        front["rectified_intrinsics"] = intrinsics(cfg["rectified_intrinsics"])
    if (-front["world_to_camera"][:, :3].T @ front["world_to_camera"][:, 3])[2] <= 0:
        raise ValueError("Expected a front camera above the table")
    arms = {}
    for key, scale in scales.items():
        side = key.removesuffix("_arm")
        arms[side] = dict(cfg["arms"][side], native_limits_deg=100*scale[:5])
    return dict(front=front, arms=arms, sort=cfg.get("sort"))


class DummyPolicy:
    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        if getattr(self, "backend", None) is not None:
            self.backend.reset()
        self.normalized = False
        self.backend = self.task = None
        self.scales = {}
        self.phase, self.reason, self.finished = "ready", "", False
        self.steps = 0
        self.fk = None
        self.table_fit = None

    def enable_normalized(self):
        self.normalized = True

    def set_normalized_scales(self, scales):
        if not self.normalized or self.backend is not None:
            raise RuntimeError("Reset in Normalized mode before supplying calibration")
        self.scales = {key: validate_scale(value) for key, value in scales.items()}

    def configure(self, task):
        if not self.normalized:
            raise RuntimeError("policy_v2.py requires Normalized mode")
        path = os.environ.get("TRACK1_V2_PROFILE")
        if not path:
            raise RuntimeError("Set TRACK1_V2_PROFILE to the V2 rig JSON")
        cfg = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        offline = os.getenv("TRACK1_V2_OFFLINE") == "1"
        if cfg.get("domain") != ("offline" if offline else "measured"):
            raise ValueError("Profile domain does not match selected runtime")
        monitor = getattr(sys.modules.get("track1.stack_record"), "ACTIVE", None)
        if offline and monitor is not None and (monitor.operation or {}).get("simulated") is False:
            raise ValueError("Offline profiles cannot be used in live operation")
        if task == "swap" and (cfg["tasks"] != ["swap"] or os.getenv("TRACK1_V2_SWAP") != "1"):
            raise ValueError("Use the dedicated Swap session")
        if task not in cfg["tasks"]:
            raise ValueError(f"{task} is not enabled for this rig")
        urdf = (Path(path).parent / cfg["urdf"]).resolve(strict=True)
        if not offline:
            self.fk = UrdfKinematics(urdf)
        self.sides = ("left_arm", "right_arm") if task in ("sort","swap") else ("right_arm",)
        if self.config.policy_type != ("dual_arm" if task in ("sort","swap") else "single_arm"):
            raise ValueError("Arm mode and task do not match")
        # The Dec 14 runner skips set_normalized_scales on Lift (even in check).
        if task == "lift" and not self.scales:
            if "right" not in cfg.get("encoder_spans", {}):
                raise ValueError("Lift needs right encoder_spans from the selected follower calibration")
            self.scales["right_arm"] = scale_from_spans(cfg["encoder_spans"]["right"])
        if set(self.scales) != set(self.sides):
            raise ValueError("Missing or unexpected V2 arm scales")
        for key in self.sides:
            if not offline and monitor is not None:
                operation = monitor.operation or {}
                live_id = operation.get("arms",{}).get(key,{}).get("calibration_id")
                if live_id != cfg["calibration_ids"][key] or operation.get("task") != ("sort" if task=="swap" else task):
                    raise ValueError(f"Console task or {key} calibration ID differs from setup")
            saved = cfg.get("encoder_spans", {}).get(key.removesuffix("_arm"))
            if saved is not None and not np.allclose(scale_from_spans(saved), self.scales[key], atol=1e-7):
                raise ValueError(f"{key} live encoder spans differ from the rig profile")
        if type(cfg.get("auto_table", False)) is not bool:
            raise ValueError("auto_table must be a JSON boolean")
        self.calibration = cfg
        self.urdf = urdf
        self._load_backend(task, cfg)

    def _load_backend(self, task, cfg):
        urdf = self.urdf
        if task == "swap":
            policy = SwapPolicy(self.config)
            policy.enable_normalized()
            policy.set_normalized_scales(self.scales)
            swap = dict(cfg["swap"], arms=cfg["arms"], front_K=cfg["front_K"],
                        front_from_table=cfg["front_from_base"], front_dist=cfg.get("front_dist"),
                        allow_sort_transport=False)
            policy._configure(calibration=swap, urdf=urdf)
        elif task == "stack":
            policy = StackPolicy(self.config)
            policy.enable_normalized()
            if cfg.get("rigid_tracking") and "wrist_from_tip" not in cfg:
                # V2 allows a verified corrected mount or an explicit measurement.
                # Keep the persisted profile unchanged when deriving this matrix.
                from track1.v2_rig import inspect_mount
                mount = inspect_mount(urdf)
                if not mount["corrected"]:
                    raise ValueError("Stack geometry requires a corrected URDF or measured wrist_from_tip")
                cfg = dict(cfg, wrist_from_tip=mount["wrist_from_tip"], wrist_source="urdf")
            # Rigid Stack owns its guarded wide search and multi-view calibration.
            # Other modes share the unified first-frame check, including feedback.
            native = cfg.get("rigid_tracking", False)
            policy.set_normalized_scales(self.scales, calibration=cfg if native else dict(cfg, auto_table=False),
                                         urdf=urdf)
            if native:
                self.calibration = policy.calibration
        else:
            profile = geometry_profile(cfg, self.scales)
            policy = GeometryPolicy(self.config, profile=profile, urdf=urdf)
            policy._configure(task)
        self.backend = policy
        self.controller = policy.controller
        self.task = task

    def _align_once(self, rgb):
        from track1.table_alignment import align_rig
        if self.table_fit is not None:
            if "rejected" in self.table_fit:
                raise RuntimeError(self.table_fit["rejected"])
            return
        try:
            ex, report = align_rig(self.calibration, rgb)
            if report["applied"]:
                # Rebuild from one common transform, including Swap's two arm frames.
                self.backend.reset()
                self._load_backend(self.task, dict(self.calibration, front_from_base=ex.tolist()))
            self.table_fit = report
        except (ValueError, RuntimeError) as exc:
            self.reason = "Table registration rejected: " + str(exc)
            self.table_fit = dict(applied=False, rejected=self.reason)
            raise RuntimeError(self.reason) from exc

    def _predict(self, inputs):
        task = TASKS[inputs["prompt"].strip().lower()]
        if task == "sort" and os.getenv("TRACK1_V2_SWAP") == "1":
            task = "swap"
        if self.backend is None:
            self.configure(task)
        if task != self.task:
            raise ValueError("Reset between tasks")
        state = {}
        for side in self.sides:
            q = matrix(inputs["state"][side], (6,))
            if np.any(abs(q[:5]) > 100) or not 0 <= q[5] <= 100:
                raise ValueError("Out-of-range normalized feedback")
            state[side] = normalized_to_degrees(q, self.scales[side])
            if self.fk and self.steps == 0:
                from track1.console_policy import ArmMap
                arm = ArmMap(self.calibration["arms"][side.removesuffix("_arm")])
                check_start(self.fk, arm.to_model(state[side]))
        native_stack = task == "stack" and self.calibration.get("rigid_tracking")
        if self.calibration.get("auto_table") and not self.steps and not native_stack:
            self._align_once(inputs["images"]["front"])
        p = self.backend
        if task == "swap":
            target = p.get_action(dict(inputs, prompt=SWAP_PROMPT))
            self.phase, self.finished, self.reason = p.phase, p.finished, p.controller.status
        elif task == "stack":
            # Use the teammate's native percent jaw logic and record only once.
            try:
                target = p._predict(inputs)
            finally:
                if native_stack:
                    self.table_fit = p.table_fit
            self.phase, self.finished = p.phase, p.finished
            if p.finished:
                self.reason = ("stopped after " if p.hold is not None else "completed ") + p.phase
        else:
            angles = p.get_action(dict(inputs, state=state)).reshape(-1, 6)
            raw = []
            for side, row in zip(self.sides, angles, strict=True):
                scale = self.scales[side]
                if np.any(abs(row[:5]) > 100 * scale[:5] + 1e-4):
                    raise ValueError("IK target exceeds calibrated encoder span")
                raw.append(degrees_to_normalized(row, scale))
            target = np.concatenate(raw)
            self.phase, self.reason, self.finished = p.phase, p.reason, p.phase == "hold"
            if not self.steps and (self.finished or (task == "sort" and p.phase != "right_approach")):
                raise RuntimeError(p.reason or "No initial right pickup. Check front image and calibration")
        for side, row in zip(self.sides, target.reshape(-1, 6), strict=True):
            deg = row*self.scales[side]
            lo, hi = SINGLE_LIMITS_DEG.T
            if (not np.isfinite(row).all() or np.any(abs(row[:5]) > 100)
                    or not 0 <= row[5] <= 100 or np.any(deg < lo-1e-4) or np.any(deg > hi+1e-4)):
                raise ValueError(f"Invalid V2 command for {side}")
        self.steps += 1
        return target.astype(np.float32)

    def get_action(self, inputs):
        monitor = getattr(sys.modules.get("track1.stack_record"), "ACTIVE", None)
        episode = monitor.current if monitor else None
        stamp, start = time.time(), time.perf_counter()
        target = None
        try:
            target = self._predict(inputs)
            return target
        finally:
            if episode is not None and self.backend is not None:
                try:
                    episode.capture(self, inputs, target, stamp, (time.perf_counter()-start)*1000)
                except Exception as exc:
                    print("V2 diagnostic sample skipped:", exc, flush=True)
