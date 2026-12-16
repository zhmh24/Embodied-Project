"""Synthesize the recorded front lens from a perturbed pinhole render for V2."""
from functools import lru_cache

import numpy as np
from scipy.ndimage import map_coordinates
from track1.real_front import profile


@lru_cache(maxsize=4)
def coordinates(view):
    cfg = profile(view)
    k, dst = np.asarray(cfg["front_K"]), np.asarray(cfg["rectified_K"])
    a, b, p, q, c = cfg["front_dist"]
    v, u = np.indices((480, 640))
    xd = (u-k[0, 2])/k[0, 0]
    yd = (v-k[1, 2])/k[1, 1]
    r = np.linspace(0, 1.5, 4001)
    rd = r*(1+r*r*(a+r*r*(b+r*r*c)))
    if not np.all(np.diff(rd) > 0):
        raise ValueError("Non-monotonic calibration")
    x, y = xd, yd
    # Invert radial distortion with a lookup, iterate tangential terms.
    for _ in range(4):
        s = x*x+y*y
        a0 = xd-2*p*x*y-q*(s+2*x*x)
        b0 = yd-p*(s+2*y*y)-2*q*x*y
        radius = np.hypot(a0, b0)
        factor = np.interp(radius, rd, r)/np.maximum(radius, 1e-9)
        x, y = a0*factor, b0*factor
    return np.stack((y*dst[1, 1]+dst[1, 2], x*dst[0, 0]+dst[0, 2])).astype(np.float32)


def distort(rgb, view):
    xy = coordinates(view)
    return np.stack([map_coordinates(channel, xy, order=1) for channel in rgb.transpose(2, 0, 1)], axis=-1)
