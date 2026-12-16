"""Protect the two V2 Stack config conventions and the Sort/Swap pickup API."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from policy_adapter import PolicyFileAdapter

from track1.arm_spec import COURSE_URDF
from track1.real_front import profile
from track1.scripted_sort import plan_sort_pickup
from track1.stack_mount import nominal_wrist, stack_urdf
from track1.swap_v2 import LocalMotion
from worklog.robust.run import Encoders, ROOT


def modes():
    adapter = PolicyFileAdapter(ROOT/"stack_v2_policy.py")
    scales = Encoders("stack").scales
    base = profile("stack").copy()
    base.update(wrist_from_tip=nominal_wrist(stack_urdf()).tolist(),
                wrist_K=[[515., 0., 320.], [0., 515., 240.], [0., 0., 1.]])
    robust = dict(rigid_tracking=True, cross_view=True, auto_table=True, visual_feedback=True)
    feedback = dict(visual_feedback=True, placement_feedback=True)
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"calibration.json"
        for opts, name, placement in [
            ({}, "geometry", False), (feedback, "feedback", True),
            (robust, "geometry", False), (dict(robust, stack_mode="fusion"), "fusion", True),
            (dict(stack_mode="feedback"), "feedback", True),
            (robust, "geometry", False),
        ]:
            path.write_text(json.dumps(dict(base, **opts)))
            with patch.dict(os.environ, STACK_V2_CALIBRATION=str(path)):
                adapter.reset("stack", normalized=True)
                adapter.set_normalized_scales(scales)
            policy = adapter.policy
            assert policy.stack_mode == name
            assert policy.controller.placement_feedback == placement
            assert policy.controller.cross_view_calibration == opts.get("cross_view", False)
            assert policy.pending is None and policy.plan is None


def pickup():
    cfg = dict(front_K=profile("stack")["rectified_K"], front_from_base=profile("stack")["front_from_base"],
               wrist_K=[[515., 0., 320.], [0., 515., 240.], [0., 0., 1.]])
    for side, sl in [("left", slice(0, 6)), ("right", slice(6, 12))]:
        arm = LocalMotion(COURSE_URDF, side, sl, cfg, np.full(6, -3.), np.full(6, 3.))
        xy = np.array([.22, .03])
        stream = arm._phases(None, "red", side, xy, yaw=.2, height=.028, tilt_deg=0.)
        moves = [next(stream) for _ in range(3)]
        assert [w.phase for w in moves] == ["approach", "descend", "close"]
        for plan, height in [(moves, .028), (plan_sort_pickup(arm, xy, axis=np.array([1., 0., 0.])), .026)]:
            tip = arm._tip_transform(plan[-1].target[:5])
            assert abs(tip[2, 3] - height) < .001


if __name__ == "__main__":
    modes()
    pickup()
    print("Stack mode resets and both Sort/Swap pickup contracts passed")
