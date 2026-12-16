"""Replay stable center estimates at the inspection decision boundary."""
import sys
from unittest.mock import Mock, patch
import numpy as np

with patch.dict(sys.modules, {"track1.lift": Mock(CUBE_HALF=.015)}):
    from track1 import stack_inspection


def label(dx, dy, tilt=0, *, visible=True, goal=None, missing=False):
    policy = Mock(release_minimum=.5, goal_xy=goal)
    policy.locator.locate.return_value = np.array([.26, 0]) if visible else None
    policy._tip_transform.return_value = np.eye(4)
    policy.wrist_from_tip = np.eye(4)
    green = np.array([.26, 0., .015, 0.])
    red = green + [dx / 1000, dy / 1000, .030, tilt]
    with patch.object(stack_inspection, "fit_observed_cube", side_effect=[None] if missing else [green, red] * 3):
        return stack_inspection.inspect_stack(policy, None, [None]*3, [None]*3, np.ones((3, 6)))["label"]


assert label(.45, -4.76) == "unclear"
assert label(1.39, -4.72) == "unclear"
assert label(-1.34, -4.05) == "unclear"
assert label(4.44, -1.24) == "unclear"
assert label(0, 4.1) == "unclear"
assert label(0, 6, 9) == "unclear"
assert label(6, 0) == "offset"
assert label(1, 1) == "good"

assert label(6, 0, visible=False) == "unclear"
assert label(6, 0, visible=False, goal=[np.nan, 0]) == "unclear"
assert label(6, 0, visible=False, goal=[.26, 0], missing=True) == "unclear"
assert label(6, 0, visible=False, goal=[.26, 0]) == "offset"
assert label(1, 1, visible=False, goal=[.26, 0]) == "good"
assert label(4, 0, visible=False, goal=[.26, 0]) == "unclear"
