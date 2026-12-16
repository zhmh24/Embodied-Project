"""Local camera check on released first frames. No sensor connection."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from track1.front_cube import FrontCubeLocator
from track1.real_front import identify, profile
from track1.stack_v2 import Rectifier
from track1.table_alignment import align_table


def displacement(reference, candidate, task):
    # Compare projections of the same grid at half cube height. The supplied
    # camera prior is a reference for injected error, not physical ground truth.
    y0 = .179 if task == "sort" else 0.
    points = np.array([[x, y0+y, .015] for x in [.17, .23, .29] for y in [-.06, 0., .06]])
    uv = reference._project(points, reference.intrinsics, reference.world_to_camera)
    rays = np.c_[uv, np.ones(len(uv))] @ candidate.pixel_to_world_ray.T
    origin = candidate.camera_origin
    xyz = origin + rays*((.015-origin[2])/rays[:, 2:])
    return float(np.median(np.linalg.norm(xyz-points, axis=1))*1000)


def review(root):
    for task, n in (("lift", 50), ("stack", 100), ("sort", 100)):
        for i in range(n):
            image = np.asarray(Image.open(root/task/f"{i:03d}.png"))
            view = identify(image, task)
            p = profile(view)
            rgb = Rectifier(np.asarray(p["front_K"]), p["front_dist"], p["rectified_K"])(image)
            k, t = np.array(p["rectified_K"]), np.array(p["front_from_base"])
            ref = FrontCubeLocator(k, t)
            rng = np.random.default_rng([131, n, i])
            delta = rng.uniform(-.004, .004, 3)
            rot = Rotation.from_rotvec(np.deg2rad(rng.uniform(-.65, .65, 3))).as_matrix()
            err = FrontCubeLocator(k, rot @ np.c_[t[:, :3], t[:, 3]-t[:, :3] @ delta])
            for kind, prior in [("original", ref), ("injected", err)]:
                row = dict(task=task, view=view, i=i, kind=kind, before=displacement(ref, prior, task))
                try:
                    found, report = align_table(prior, rgb)
                    row.update(report, after=displacement(ref, found, task))
                except ValueError as exc:
                    row["refused"] = str(exc)
                yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    results = list(review(args.frames))
    with args.out.open("x") as file:
        json.dump(results, file)
    for kind in ("original", "injected"):
        for view in ("lift", "stack", "sort", "sort_late", "all"):
            rows = [r for r in results if r["kind"] == kind and view in (r["view"], "all")]
            valid = [r for r in rows if "after" in r]
            metrics = np.array([[r["before"], r["after"]] for r in valid])
            print(kind, view, "accepted", len(valid), "/", len(rows),
                  "adjusted", sum(r["applied"] for r in valid),
                  "median/p90/p100", np.percentile(metrics, [50, 90, 100], axis=0).round(2).tolist())
    print(Counter(r["refused"] for r in results if "refused" in r))
