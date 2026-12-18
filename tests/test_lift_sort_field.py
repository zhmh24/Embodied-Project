"""No drivers, no robot assets required for the folded geometry contracts."""
from types import SimpleNamespace
import unittest
import numpy as np

from track1.stack_startup import FoldedStart


def fixture(task, side):
    f=object.__new__(FoldedStart)
    f.start=f.blocked=None
    tip=np.eye(4)
    tip[2,3]=.080
    f.policy=SimpleNamespace(fold_task=task,fold_side=side,
         lower=np.full(5,-2.),upper=np.full(5,2.),_tip_transform=lambda x:tip)
    f.arm=SimpleNamespace(offset=np.r_[np.zeros(5),24.],scale=np.ones(6),
                          minimum=np.zeros(6),maximum=np.full(6,100.))
    f.elbow_limit=2.
    f.adaptive=None
    f.clearance=lambda q,xy:np.array([.012,.002,.010])
    q=np.r_[np.deg2rad([3.,-90.,87.,65.,3.]),24.]
    return f,q,np.array([[.17,.03],[.25,-.04]])


class FieldContracts(unittest.TestCase):
    def test_one_cube_only_on_lift(self):
        for task in ('lift','sort','stack'):
            for n in (1,2):
                f,q,xy=fixture(task,'right')
                self.assertEqual(f.plan(q,xy[:n]),n==(1 if task=='lift' else 2))

    def test_left_fold_pan_does_not_extend_right(self):
        for side in ('left','right'):
            f,q,xy=fixture('sort',side)
            q[0]=np.deg2rad(-10.)
            self.assertEqual(f.plan(q,xy),side=='left')

    def test_overlap_and_limits(self):
        f,q,xy=fixture('sort','left')
        self.assertFalse(f.plan(q,np.repeat(xy[:1],2,axis=0)))
        q[0]=np.deg2rad(-21.)
        self.assertFalse(f.plan(q,xy))
        f,q,xy=fixture('lift','right')
        f.clearance=lambda q,xy:np.array([.012,.0007,.010])
        self.assertFalse(f.plan(q,xy[:1]))
