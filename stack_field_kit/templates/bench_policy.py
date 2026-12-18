"""Standalone Lift/Sort with the installed console's own follower scales."""
import numpy as np

from lift_sort_v2_policy import DummyPolicy as Standalone, DummyPolicyConfig
from track1.table_alignment import InsufficientTape, RejectedTapeFit, _project_lines, _samples
from track1.xy_calibration import corrected


def check_visible_stripes(arm, frame):
    """A missing stripe provides no information. Other visible stripes may contradict the saved pose."""
    k, pose = arm.locator.intrinsics, arm.locator.world_to_camera
    hits = _samples(arm.rectify['front'](frame), k, pose, wide=True)
    offsets = []
    supported = []
    for index, line in enumerate(_project_lines(k, pose)):
        points = hits[hits[:, 0] == index, 2:]
        distances = abs(points @ line)
        offsets.append(float(np.median(distances)) if len(points) >= 3 else None)
        supported.append(len(points) >= (21 if index < 2 else 12)
                         and np.percentile(distances, 90) <= 1.8)
    # One misplaced stripe cannot override three independently well-supported
    # edges of the approved projection. Do not extrapolate a new pose from it.
    if sum(supported) < 3 and any(d is not None and d > 1.8 for d in offsets):
        raise ValueError(f"Visible tape conflicts with Stack camera, stripe offsets in px {offsets}")
    return offsets, supported


class DummyPolicy(Standalone):
    def retry_center(self, locator, image, color):
        from startup_view import retry_center
        xy = retry_center(locator,image,color)
        self.trace.log('pickup_refit',color=color,xy_mm=None if xy is None else (1000*xy).tolist())
        return xy

    def _path(self, arm, color, side, xy, axis):
        # Only select an alternative before yielding the first waypoint.
        # Never restart a path that stopped during execution.
        path = super()._path(arm,color,side,xy,axis)
        first = next(path,None)
        if first is not None:
            yield first
            yield from path
        elif axis is not None:
            self.trace.log('pickup_axis_retry',side=side,color=color)
            yield from super()._path(arm,color,side,xy,None)

    def enable_normalized(self):
        # The lab adapter resets before the console connects to the followers.
        self.normalized = True

    def prepare(self, camera, scales, backup, trace):
        self.trace = trace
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
            except (InsufficientTape, RejectedTapeFit) as exc:
                # The failed fit did not replace the locator. It still holds the
                # measured projection from the four anchors and two check points.
                offsets, supported = check_visible_stripes(arm, frame)
                if isinstance(exc, RejectedTapeFit) and sum(supported) < 3:
                    raise
                report = dict(source='stack_block_calibration', applied=False,
                              reason=str(exc), stripe_offset_px=offsets, supported=supported, **backup)
                trace.log('camera_fallback', **report)
                print('Using measured Stack camera. Verify unchanged setup.', flush=True)
            if report and not report['applied']:
                self.backup_version = backup['version']
            return report

        arm.align_front = align_with_backup

    def get_action(self, inputs):
        if not self.arms:
            raise RuntimeError("Launch Lift or Sort using bench.py")
        return super().get_action(inputs)
