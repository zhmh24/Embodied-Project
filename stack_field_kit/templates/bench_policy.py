"""Standalone Lift/Sort with the installed console's own follower scales."""
import numpy as np

from lift_sort_v2_policy import DummyPolicy as Standalone, DummyPolicyConfig
from track1.table_alignment import InsufficientTape, RejectedTapeFit, _project_lines, _samples
from track1.xy_calibration import corrected
from track1.scripted_lift import Waypoint
from bench_clearance import MotionGuard, park_step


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
    def reset(self):
        super().reset()
        self.cfg = None
        self.adapter_scales = None

    def set_normalized_scales(self, scales):
        # Some console versions call this before the first camera frame.
        # Only prepare() has both the measured scales and the camera model.
        reported = {s: np.array(scales[s+'_arm'], dtype=float, copy=True) for s in self.sides}
        if self.arms:
            self._compare_scales(reported, self.scales)
        self.adapter_scales = reported

    def _compare_scales(self, reported, live):
        for s in self.sides:
            if reported[s].shape != (6,) or not np.allclose(reported[s], live[s], atol=1e-6, rtol=0):
                raise ValueError(f'{s} adapter and live follower scales disagree')

    def _path_for_hint(self, arm, xy):
        return super()._path(arm,'red','right',xy,None)

    def retry_center(self, locator, image, color):
        from startup_view import retry_center
        xy = retry_center(locator,image,color)
        self.trace.log('pickup_refit',color=color,xy_mm=None if xy is None else (1000*xy).tolist())
        return xy

    def _path(self, arm, color, side, xy, axis):
        if arm is not None:
            self.guard.centers[side] = xy.copy()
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
        super().set_normalized_scales(scales)
        if self.adapter_scales is not None:
            self._compare_scales(self.adapter_scales, self.scales)
        self.guard = MotionGuard(self)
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

    def _model_angles(self, side, degrees):
        arm = self.arms[side]
        return np.deg2rad((degrees-arm.zero)*arm.sign)

    def _console_angles(self, side, angles):
        arm = self.arms[side]
        return np.rad2deg(angles)*arm.sign+arm.zero

    def _jaw_target(self, wp):
        if wp.phase == 'unfold':
            return wp.target[5]
        return super()._jaw_target(wp)

    def _sequence(self):
        for wp in super()._sequence():
            if wp.phase in ('approach', 'park'):
                stage = self.guard.route(wp)
                if stage is not None:
                    yield Waypoint('unfold' if wp.phase=='approach' else 'prepark', stage, 1)
            yield wp

    def _step(self, cmd):
        if self.phase.endswith(('_park','_prepark')):
            return park_step(cmd,self.target)
        return super()._step(cmd)

    def get_action(self, inputs):
        if not self.arms:
            raise RuntimeError("Launch Lift or Sort using bench.py")
        if self.guard.blocked:
            raise RuntimeError(self.guard.blocked)
        result = super().get_action(inputs)
        self.guard.check_command(self.command)
        return result
