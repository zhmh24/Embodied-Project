"""Test the last-resort printed-cube mask against known positions and adjacent frames."""
import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

from check import frame
from track1.real_front import profile, inset_red_pose
from track1.stack_v2 import PrintedStackLocator, Rectifier


def synthetic(locator):
    worst = []
    false = []
    for x in (.18, .23, .28):
        for y in (-.05, 0., .05):
            for yaw in np.linspace(-.7, .7, 7):
                pose = np.eye(4)
                pose[:3, 3] = [x, y, .015]
                pose[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
                image = frame(locator, pose, [200, 35, 35])
                yx = image[..., 0] != 0
                image[ndimage.binary_dilation(yx) & ~yx] = [150, 65, 65]
                center = np.array([x, y])
                seed = locator.locate(image, max_residual_px=10)
                assert seed is not None
                answer = inset_red_pose(locator, image, seed)
                if answer is not None:
                    worst.append(np.linalg.norm(answer[0] - center) * 1000)
                masked = image.copy()
                masked[:int(np.median(np.where(yx)[0])), :] = 0
                false.append(inset_red_pose(locator, masked, center) is not None)
    print("Projected silhouettes", len(worst), "of", len(false), "median/max mm",
          np.round(np.percentile(worst, [50, 100]), 3), "half-covered accepted", sum(false))
    assert len(worst) >= 50 and max(worst) < 1 and not any(false)
    for bad in (np.zeros_like(image), np.full_like(image, [190, 35, 35])):
        assert inset_red_pose(locator, bad, center) is None


def adjacent(root, locator, config):
    """Check repeats for the three starts rejected before the fallback was added."""
    import av
    import pyarrow.parquet as pq
    rectify = Rectifier(np.asarray(config["front_K"]), config["front_dist"], np.asarray(config["rectified_K"]))
    visited = set()
    for row in pq.read_table(root / "meta/episodes").to_pylist():
        episode = row["episode_index"]
        if episode not in (22, 49, 94):
            continue
        visited.add(episode)
        prefix = "videos/observation.images.front"
        chunk, file, start = [row[prefix + "/" + k] for k in ("chunk_index", "file_index", "from_timestamp")]
        results = []
        n = 0
        with av.open(str(root / prefix / f"chunk-{chunk:03d}/file-{file:03d}.mp4")) as video:
            stream = video.streams.video[0]
            video.seek(int(start / stream.time_base), stream=stream)
            for f in video.decode(stream):
                tick = round((f.time-start)*30)
                if tick < 0:
                    continue
                if tick >= 5:
                    break
                assert tick == n
                n += 1
                image = rectify(f.to_ndarray(format="rgb24"))
                seed = locator.locate(image, max_residual_px=10)
                fit = None if seed is None else inset_red_pose(locator, image, seed)
                if fit is not None:
                    results.append(np.r_[fit[0] * 1000, fit[1]])
        assert n == 5
        print(episode, len(results), "of", n, "XY (mm) and yaw (rad) range",
              np.round(np.ptp(results, axis=0), 4) if results else "no detection")
        if episode in (22, 49):
            assert not results
        else:
            assert len(results) >= 3 and np.max(np.ptp(results, axis=0)[:2]) < 1
    assert visited == {22, 49, 94}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?")
    args = parser.parse_args()
    cfg = profile("stack")
    loc = PrintedStackLocator(cfg["rectified_K"], cfg["front_from_base"])
    synthetic(loc)
    if args.data:
        adjacent(args.data, loc, cfg)
