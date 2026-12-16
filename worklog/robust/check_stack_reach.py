"""Offline Stack IK regression with the course V2 follower and corrected URDF."""
import numpy as np

from joint_units import SINGLE_LIMITS_DEG
from track1.real_front import profile
from track1.stack_mount import nominal_wrist, stack_urdf
from track1.stack_v2 import ConsoleStack
from worklog.robust.run import Encoders


def main():
    urdf = stack_urdf()
    view = profile("stack")
    cfg = dict(front_K=view["rectified_K"], front_from_base=view["front_from_base"],
               wrist_K=[[515., 0., 320.], [0., 515., 240.], [0., 0., 1.]],
               rigid_tracking=True, wrist_from_tip=nominal_wrist(urdf))
    arm = ConsoleStack(urdf, cfg, Encoders("stack").scales["right_arm"], SINGLE_LIMITS_DEG)
    for x in (.24, .29, .295, .30):
        pickup, lift = arm._plan_pickup(np.array([x, 0.]))
        assert len(pickup) == 3 and len(lift) == 8
        tip = arm._tip_transform(pickup[-1].target[:5])
        tilt = np.degrees(np.arccos(np.clip(-tip[2, 2], -1, 1)))
        assert tilt < (1 if x == .24 else 6), (x, tilt)
        np.testing.assert_allclose(tip[:3, 3], [x-.021, 0., .028], atol=.001)
        end = arm._tip_transform(lift[-1].target[:5])
        np.testing.assert_allclose(end[:3, 3]-tip[:3, 3], [0., 0., .04], atol=.001)
    print("Stack near and far pickup and vertical lift passed")


if __name__ == "__main__":
    main()
