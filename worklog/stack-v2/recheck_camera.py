"""Paired, offline front-calibration and tape-alignment stress test. No robot access."""
import argparse
import csv
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from fit_camera import estimate
from track1.front_cube import FrontCubeLocator
from track1.front_checks import rectify_clicks, errors_mm
from track1.real_front import profile
from track1.table_alignment import align_table, LINES

NAMES = ("lift", "stack", "sort", "sort_late")
# Click noise (px), drift after surveying, missing tape, common surveying bias in X (mm).
CASES = {"fixed": (.45, False, False, 0), "drift": (.45, True, False, 0),
         "central": (.45, False, False, 0), "clean": (0, False, False, 0),
         "hidden": (.45, False, True, 0), "noisy": (1.2, False, False, 0),
         "bias": (.45, False, False, 6)}
MARKS = np.array([[x,y,0.] for x in (.141,.232,.323) for y in (-.08,.006,.092,.179,.266,.352,.438)])
CHECK = np.array([[x,y,z] for x in (.168,.285) for y in (-.035,.155,.395) for z in (0,.030)])


def move(ex, rng, shift, angle):
    r = Rotation.from_rotvec(np.deg2rad(rng.uniform(-angle, angle, 3))).as_matrix()
    return r @ np.column_stack((ex[:,:3], ex[:,3] - ex[:,:3] @ (rng.uniform(-1,1,3)*shift)))


def project(k, ex, xyz):
    h = (xyz @ ex[:,:3].T + ex[:,3]) @ k.T
    return h[:,:2]/h[:,2:]


def calibration(cfg, ex, noise, bias, clicks, central=False, legacy=False):
    k = np.array(cfg["front_K"])
    d = np.array(cfg["front_dist"])
    raw = cv2.projectPoints(MARKS, cv2.Rodrigues(ex[:,:3])[0], ex[:,3], k, d)[0].reshape(-1,2)
    raw += clicks * noise
    valid = np.all((raw >= 0) & (raw < [640,480]), axis=1)
    if central:
        valid &= np.linalg.norm((raw-k[:2,2])/k[0,0],axis=1)<.425
    if valid.sum() < 6:
        raise ValueError("Insufficient visible marks")
    uv = (cv2.undistortPoints(raw[valid,None,:], k, d, P=k).reshape(-1,2)
          if legacy else rectify_clicks(raw[valid], k, d))
    return estimate(k, np.c_[MARKS[valid,:2]+[bias/1000,0], uv])


def render(k, ex, xy, hidden):
    """Ideal rectified image. Use subpixel rasterization of 18 mm dark strips and cube."""
    im = np.full((480,640,3), 203, np.uint8)
    def paint(xyz, color):
        pts = (project(k, ex, xyz)*16-8).round().astype(np.int32)
        cv2.fillConvexPoly(im, cv2.convexHull(pts), color, shift=4)
    for i,(a,b,c) in enumerate(LINES):
        if hidden and i == 2:
            continue
        corners = np.array([[-c+w,x,0.] for x in (-.09,.45) for w in (-.009,.009)])
        if b:
            corners = corners[:,[1,0,2]]
        paint(corners, (32,32,32))
    cube = np.array([[x,y,z] for x in (-.015,.015) for y in (-.015,.015) for z in (0,.03)])
    paint(cube + [*xy,0.], (204,28,30))
    return im


def score(k, actual, guess, im, xy, auto):
    loc = FrontCubeLocator(k, guess)
    try:
        if auto:
            loc, report = align_table(loc, im)
    except ValueError as exc:
        return dict(status="tape_rejected", detail=str(exc))
    # Evaluation-only probes. No ground truth enters either fit.
    uv = project(k, actual, CHECK)
    worst = max(errors_mm(k, loc.world_to_camera, CHECK, uv))
    found = loc.locate(im)
    err = None if found is None else float(1000*np.linalg.norm(found-xy))
    status = "ok" if err is not None and max(worst,err)<=3 else "localization_failed"
    return dict(status=status, max_probe_mm=worst, cube_mm=err, applied=bool(auto and report["applied"]))


def trial(seed, case):
    noise, drift, hidden, bias = CASES[case]
    rng = np.random.default_rng([1726,seed])
    name = NAMES[seed%len(NAMES)]
    cfg = profile(name)
    k, old = np.array(cfg["rectified_K"]), np.array(cfg["front_from_base"])
    survey = move(old, rng, [.025,.025,.060], 4.)
    changed = move(survey, rng, [.004,.004,.004], .55)
    actual = changed if drift else survey
    clicks = rng.normal(size=(len(MARKS),2))
    xy = rng.uniform([.17,-.045],[.29,.045])
    if name.startswith("sort"):
        xy[1] += .179
    im = render(k, actual, xy, hidden)
    base = dict(seed=seed, view=name, case=case)
    yield dict(**base, mode="old", **score(k, actual, old, im, xy, False))
    if case in ("clean", "fixed"):
        try:
            prev, err = calibration(cfg, survey, noise, bias, clicks, legacy=True)
        except ValueError as exc:
            yield dict(**base, mode="legacy", status="fit_rejected", detail=str(exc))
        else:
            yield dict(**base, mode="legacy", fit_px=max(err), **score(k, actual, prev, im, xy, False))
    try:
        fit, residual = calibration(cfg, survey, noise, bias, clicks, central=case=="central")
    except ValueError as exc:
        for mode in ("refit","auto"):
            yield dict(**base, mode=mode, status="fit_rejected", detail=str(exc))
        return
    for mode in ("refit","auto"):
        yield dict(**base, mode=mode, fit_px=max(residual),
                   **score(k, actual, fit, im, xy, mode=="auto"))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--n", type=int, default=100)
    cli.add_argument("--start", type=int, default=182000)
    args = cli.parse_args()
    if args.n < 1 or args.start < 0:
        cli.error("Use a nonnegative start seed and a positive trial count")
    args.out.mkdir(parents=True)
    fields = "seed view case mode status fit_px max_probe_mm cube_mm applied detail".split()
    with (args.out/"trials.csv").open("x",newline="",encoding="utf8") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        for case in CASES:
            rows = [r for s in range(args.start,args.start+args.n) for r in trial(s,case)]
            writer.writerows(rows)
            f.flush()
            for mode in dict.fromkeys(row["mode"] for row in rows):
                subset = [r for r in rows if r["mode"]==mode]
                print(case,mode, {s:sum(r["status"]==s for r in subset)
                                  for s in ("ok","fit_rejected","tape_rejected","localization_failed")},flush=True)


if __name__ == "__main__":
    main()
