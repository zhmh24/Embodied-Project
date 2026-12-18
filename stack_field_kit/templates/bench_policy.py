"""Standalone Lift/Sort with the installed console's own follower scales."""
import numpy as np

from lift_sort_v2_policy import DummyPolicy as Standalone, DummyPolicyConfig
from track1.table_alignment import InsufficientTape, _project_lines, _samples
from track1.xy_calibration import corrected


def check_visible_stripes(arm, frame):
    """A missing stripe provides no information. Other visible stripes may contradict the saved pose."""
    k, pose = arm.locator.intrinsics, arm.locator.world_to_camera
    hits = _samples(arm.rectify['front'](frame), k, pose, wide=True)
    offsets = []
    for index, line in enumerate(_project_lines(k, pose)):
        points = hits[hits[:, 0] == index, 2:]
        # Same minimum support and pixel tolerance as the alignment holdout.
        offsets.append(float(np.median(abs(points @ line))) if len(points) >= 3 else None)
    if any(d is not None and d > 1.8 for d in offsets):
        raise ValueError(f"Visible tape conflicts with Stack camera, stripe offsets in px {offsets}")
    return offsets


class DummyPolicy(Standalone):
    def enable_normalized(self):
        # The lab adapter resets before the console connects to the followers.
        self.normalized = True

    def prepare(self, camera, scales, backup, trace):
        self.cfg = corrected(camera)
        self.set_normalized_scales(scales)
        self.backup_version = None
        if backup is None:
            return
        arm = self.arms['right']
        align = arm.align_front

        def align_with_backup(cfg, frame, task):
            try:
                report = align(cfg, frame, task)
            except InsufficientTape as exc:
                # The failed fit did not replace the locator. It still holds the
                # measured projection from the four anchors and two check points.
                offsets = check_visible_stripes(arm, frame)
                report = dict(source='stack_block_calibration', applied=False,
                              reason=str(exc), stripe_offset_px=offsets, **backup)
                trace.log('camera_fallback', **report)
                print('Tape incomplete. Using measured Stack camera. Verify unchanged setup.', flush=True)
            if report and not report['applied']:
                self.backup_version = backup['version']
            return report

        arm.align_front = align_with_backup

    def get_action(self, inputs):
        if not self.arms:
            raise RuntimeError("Launch Lift or Sort using bench.py")
        return super().get_action(inputs)
