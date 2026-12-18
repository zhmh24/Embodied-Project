"""Standalone Lift/Sort with the installed console's own follower scales."""
from lift_sort_v2_policy import DummyPolicy as Standalone, DummyPolicyConfig
from track1.xy_calibration import corrected


class DummyPolicy(Standalone):
    def enable_normalized(self):
        # The lab adapter resets before the console connects to the followers.
        self.normalized = True

    def prepare(self, camera, scales):
        self.cfg = corrected(camera)
        self.set_normalized_scales(scales)

    def get_action(self, inputs):
        if not self.arms:
            raise RuntimeError("Launch Lift or Sort using bench.py")
        return super().get_action(inputs)
