"""Check retry boundaries without opening a simulator or a device."""
import numpy as np
from track1.arm_spec import HOME
from track1.front_policy import CameraStack

def trial(enabled=True, moved=False, late=False):
    controller = CameraStack.__new__(CameraStack)
    controller.locator = object()
    controller.rescan_home = enabled
    q = HOME.copy()
    if moved:
        q[0] = .25
    attempts = []
    def stub(observe):
        attempts.append(1)
        controller.pickup_xy = [.22,0] if late else None
        return iter(())
    controller._stack_phases = stub
    actions = list(controller.phases(lambda: {"state":{"right_arm":q}}))
    assert q[0] == (.25 if moved else 0.)
    if enabled and not moved and not late:
        assert len(attempts)==2 and len(actions)==1
        assert actions[0].phase=="survey" and actions[0].steps==32
        assert np.allclose(actions[0].target,np.r_[.65,HOME[1:]])
    else:
        assert len(attempts)==1 and not actions

trial()
trial(enabled=False)
trial(moved=True)
trial(late=True)
