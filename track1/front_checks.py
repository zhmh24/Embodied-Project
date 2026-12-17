"""Check surveyed fit points and independent raw front clicks. Never opens devices."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from track1.stack_v2 import intrinsics, extrinsics


def rectify_clicks(pixels, k, distortion):
    """Invert the lens model to convergence and check the forward round trip."""
    raw = np.asarray(pixels, dtype=float).reshape(-1, 1, 2)
    dist = np.asarray(distortion, dtype=float)
    if (not len(raw) or not np.isfinite(raw).all() or (raw < 0).any() or
            (raw >= [640, 480]).any() or dist.shape != (5,) or not np.isfinite(dist).all()):
        raise ValueError("Expected original 640x480 clicks and five finite lens coefficients")
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 80, 1e-10)
    if hasattr(cv2, "undistortPointsIter"):
        norm = cv2.undistortPointsIter(raw, k, dist, None, None, criteria)
    else:
        # OpenCV 5 exposes the iteration criteria on the main binding.
        norm = cv2.undistortPoints(raw, k, dist, criteria=criteria)
    rays = np.c_[norm[:,0,:], np.ones(len(norm))]
    back = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), k, dist)[0]
    if not np.isfinite(back).all() or np.max(np.linalg.norm(back-raw, axis=2)) > .05:
        raise ValueError("Unreliable lens inversion. Check intrinsics or choose marks away from edges")
    return (rays @ k.T)[:,:2]


def errors_mm(k, ex, xyz, rectified):
    """Intersect each camera ray with the actual height plane of its held-out point."""
    origin = -ex[:,:3].T @ ex[:,3]
    rays = np.c_[rectified, np.ones(len(xyz))] @ np.linalg.inv(k).T @ ex[:,:3]
    if (rays[:,2] >= -1e-7).any() or (origin[2] <= xyz[:,2]).any():
        raise ValueError("Invalid camera orientation or reference height")
    world = origin+rays*((xyz[:,2]-origin[2])/rays[:,2])[:,None]
    return 1000*np.linalg.norm(world[:,:2]-xyz[:,:2],axis=1)


def verify(camera, fit, checks):
    k = intrinsics(camera["front_K"])
    ex = extrinsics(camera["front_from_base"])
    for key in ("front_K", "front_dist"):
        if not np.allclose(camera[key], fit[key]):
            raise ValueError("Camera and fitting intrinsics differ")
    marks = np.asarray(fit["table_points"], float)
    if (marks.ndim != 2 or marks.shape[1] != 4 or len(marks)<6 or not np.isfinite(marks).all()
            or np.linalg.matrix_rank(marks[:,:2]-marks[0,:2])<2):
        raise ValueError("Invalid fit measurements")
    uvw = np.c_[marks[:,:2], np.ones(len(marks))] @ ex[:,[0,1,3]].T @ k.T
    if (uvw[:,2]<=0).any() or np.max(np.linalg.norm(uvw[:,:2]/uvw[:,2:]-marks[:,2:],axis=1))>2:
        raise ValueError("Camera does not reproduce fit marks within 2 px")
    data = np.array(checks, float)
    if (data.ndim!=2 or data.shape[1]!=5 or len(data)<3 or not np.isfinite(data).all()
            or np.max(abs(data[:,:3]))>1 or np.min(data[:,2])<0
            or np.linalg.matrix_rank(data[:,:2]-data[0,:2])<2
            or len(np.unique(data[:,:3],axis=0))!=len(data)):
        raise ValueError("Use at least three distinct non-collinear [x_m,y_m,z_m,u_raw,v_raw] checks")
    if np.min(np.linalg.norm(data[:,None,:2]-marks[None,:,:2],axis=2))<.001:
        raise ValueError("Choose independent check positions away from fit points")
    rect = rectify_clicks(data[:,3:], k, camera["front_dist"])
    return errors_mm(k, ex, data[:,:3], rect)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("camera","measurements","checks"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--limit-mm",type=float,default=3.)
    args = cli.parse_args()
    if not 0 < args.limit_mm < np.inf:
        cli.error("Expected a positive finite limit")
    errors = verify(*(json.loads(p.read_text(encoding="utf-8-sig"))
                      for p in (args.camera, args.measurements, args.checks)))
    for i,e in enumerate(errors,1):
        print(f"Point {i} XY error {e:.3f} mm")
    print(f"{sum(errors<=args.limit_mm)}/{len(errors)} within {args.limit_mm:g} mm, max {max(errors):.3f} mm")
    if max(errors) > args.limit_mm:
        raise SystemExit("Outside tolerance. Recheck survey and camera calibration.")
    print("Sampled front projection only. No hardware or grasp tested.")


if __name__ == "__main__":
    main()
