"""Regression checks for recording profiles, without a robot or simulator."""
from pathlib import Path
import numpy as np
from PIL import Image
from track1.real_front import check_view, identify, profile
from track1.stack_v2 import Rectifier
from track1.front_cube import FrontCubeLocator

root = Path("runs/front-real")
for view in ["lift","stack","sort","sort_late"]:
    task = view.split("_")[0]
    frame = np.array(Image.open(root/task/("050.png" if view=="sort_late" else "000.png")))
    assert identify(frame,task)==view
    c = dict(profile(view),recorded_view=view)
    check_view(c,frame,task)
    for bad in (np.zeros_like(frame),np.flip(frame,0),np.roll(frame,24,axis=1)):
        try:
            check_view(c,bad,task)
        except ValueError:
            continue
        raise AssertionError(f"Bad view accepted for {view}")
    k = np.array(c["rectified_K"])
    loc = FrontCubeLocator(k,c["front_from_base"])
    # Increasing base Y (robot left) moves right in this view.
    uv = loc._project(np.array([[.23,0,0],[.23,.18,0],[.23,.358,0]]),k,loc.world_to_camera)
    assert (np.diff(uv[:,0])>0).all()
    rectify = Rectifier(np.array(c["front_K"]),c["front_dist"],k)
    assert rectify(frame).shape==frame.shape
    print(view,"ok")
