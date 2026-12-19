"""Simulation-only recovery. No console entry point or robot drivers."""
from dataclasses import replace

import numpy as np

from joint_units import degrees_to_normalized


class GraspBank:
    """Retrieve close-to-lift timing using the five normalized closing joints."""

    def __init__(self, root):
        from track1.stack_demos import episodes, stages
        rows = []
        for index, _, state, action in episodes(root):
            event = stages(state, action)
            if not event or event["lift_delay"] is None:
                continue
            close = event["close"]
            rows.append((index, state[close, :5], event["lift_delay"]))
        if not rows:
            raise ValueError("No Stack demonstration has a measurable grasp and lift")
        self.ids, self.poses, self.delays = map(np.asarray, zip(*rows))

    def retrieve(self, joints):
        distances = np.linalg.norm(self.poses - joints, axis=1)
        near = np.argsort(distances)[:5]
        delay = int(np.clip(np.median(self.delays[near]), 0, 10))
        return self.ids[near].tolist(), delay


class Rescue:
    """Keep a single scene and clock across independent policy attempts."""

    def __init__(self, initial, bank=None):
        self.initial = initial.copy()
        self.bank = bank
        self.events = []
        self.attempts = 0

    def recover_view(self, q, remaining, phase, step, reason):
        # Do not replay the right half of a partially completed Sort.
        if remaining < 90 or phase.startswith("left_"):
            return None
        self.attempts += 1
        target = self.initial.copy()
        sign = 1 if self.attempts % 2 else -1
        target[-1, 0] = np.clip(target[-1, 0] + sign*min(24, 7*self.attempts), -100, 100)
        n = max(32, int(np.ceil(np.max(abs(target-q))/1.5)))
        if n >= remaining:
            return None
        self.events.append([step, "new_view", phase, reason])
        return np.linspace(q, target, n+1)[1:]

    def bind_stack(self, policy, clock):
        from track1.stack_selfcal import SelfCalStack
        ctrl = policy.controller
        if not isinstance(ctrl, SelfCalStack) or policy.calibration.get("offline_only") is not True:
            raise ValueError("Rescue requires an offline simulator fixture")
        original = ctrl._guarded_pickup

        def persistent_pick(observe, red, yaw=0.):
            result = yield from original(observe, red, yaw)
            if result is not None or ctrl.phase not in ("pickup_clear", "rescan", "rescan_descend"):
                return result
            image = observe()["image"]["front"]
            loc = ctrl.locator
            xy = loc.tabletop_red_center(image, loc.intrinsics, loc.world_to_camera, red, yaw)
            target = red if xy is None or np.linalg.norm(xy-red) > .007 else xy
            path, lift = ctrl._plan_pickup(target, yaw)
            if not path:
                return
            self.events.append([clock(), "retry_pick", ctrl.phase])
            for wp in path:
                if self.bank is not None and wp.phase == "close":
                    deg = np.rad2deg(wp.target[:5])*ctrl.sign + ctrl.zero
                    native = degrees_to_normalized(np.r_[deg, 0.], policy.scale)
                    ids, delay = self.bank.retrieve(native[:5])
                    self.events.append([clock(), "demo_dwell", ids, delay])
                    wp = replace(wp, steps=wp.steps + delay)
                yield wp
            return target, lift
        ctrl._guarded_pickup = persistent_pick
