"""Original Swap transfer primitives, isolated from V2 Sort jaw calibration."""
import numpy as np
from scipy.spatial.transform import Rotation
from track1.arm_spec import HOME, CUBE_HALF
from track1.front_policy import FrontPolicy
from track1.scripted_lift import Waypoint


class CameraSort(FrontPolicy):
    def __init__(self, urdf, low, high, intrinsics, extrinsics, origins, centers):
        super().__init__(urdf, low, high, intrinsics, extrinsics)
        self.origins = origins
        self.centers = centers
        self.slices = {"left": slice(0, 6), "right": slice(6, 12)}

    def _phases(self, observe, color, side, xy, *, yaw=0., height=.024, tilt_deg=None):
        origin = self.origins[side]
        arm_slice = self.slices[side]
        from track1.scripted_sort import plan_sort_pickup
        pickup = plan_sort_pickup(self, xy - origin[:2], yaw=yaw, height=height, tilt_deg=tilt_deg)
        if not pickup:
            return
        yield from pickup
        joints = observe()["state"]["arm"][arm_slice]
        if joints[5] < 0.05:
            return
        tip = self._tip(joints, origin)
        offset = self._grasp_offset(xy, tip)
        if yaw:
            offset[:3, :3] = offset[:3, :3] @ Rotation.from_euler("z", yaw).as_matrix()
        radial = xy - origin[:2]
        lift_xy = xy - 0.002 * radial / np.linalg.norm(radial)
        for height in (0.040, 0.075):
            lift, error = self._solve_held_position(
                tip, tip @ offset, [*lift_xy, height], joints[:5], origin, preserve_rotation=True,
            )
            if error > 0.014:
                return
            yield Waypoint("lift", np.r_[lift, 0.0], 29)
            reading = observe()
            joints = reading["state"]["arm"][arm_slice]
            if joints[5] < 0.05:
                return
            tip = self._tip(joints, origin)
            offset = self._refine(reading, color, tip, offset)
        center = self.centers[side]
        carry, error = self._solve_held_position(tip, tip @ offset, [*center, 0.115], joints[:5], origin)
        if error > 0.025:
            return
        yield Waypoint("carry", np.r_[carry, 0.0], 75)
        reading = observe()
        joints = reading["state"]["arm"][arm_slice]
        if joints[5] < 0.05:
            return
        tip = self._tip(joints, origin)
        offset = self._refine(reading, color, tip, offset)
        lower, error = self._solve_held_position(
            tip, tip @ offset, [*center, CUBE_HALF + 0.003], joints[:5], origin,
        )
        if error > 0.006:
            return
        yield Waypoint("lower", np.r_[lower, 0.0], 45)
        yield Waypoint("release", np.r_[lower, 0.65], 20)
        yield Waypoint("retreat", np.r_[carry, 0.65], 45)
