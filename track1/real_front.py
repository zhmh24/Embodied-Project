"""Course recording camera priors. Always validate against the actual table."""
import json
from pathlib import Path

import numpy as np
from track1.front_cube import FrontCubeLocator


def profile(name):
    return json.loads(Path(__file__).with_name("front_profiles.json").read_text())[name]


def offline_camera(path, cfg):
    """Recognize the local test configurations, including older unmarked copies."""
    fixtures = {"synthetic-only.json", "original-test-only.json", "tracked-test-only.json"}
    return bool(cfg.get("offline_only")) or Path(path).name in fixtures


def configure(camera, name):
    """Render the pinhole image expected after rectification, not raw lens pixels."""
    import sapien
    from scipy.spatial.transform import Rotation

    cfg = profile(name)
    t = np.array(cfg["front_from_base"])
    k = np.array(cfg["rectified_K"])
    r = t[:, :3]
    # SAPIEN local forward, left, up mapped into OpenCV right, down, forward.
    rot = Rotation.from_matrix(r.T @ np.array([[0,-1,0],[0,0,-1],[1,0,0]]))
    camera.set_local_pose(sapien.Pose(-r.T@t[:,3], rot.as_quat(scalar_first=True)))
    camera.set_perspective_parameters(.01,5,k[0,0],k[1,1],k[0,2],k[1,2],0)


def _match(rgb, task):
    """Match inner vertical stripes and the two horizontal stripes in raw RGB."""
    if rgb.shape != (480,640,3) or rgb.dtype != np.uint8:
        raise ValueError("Need the original 640x480 RGB frame")
    gray = rgb.mean(axis=2)
    threshold = min(175., .69*np.percentile(gray[::8,::8],90))
    def centers(image, rows, windows):
        hits = [[] for _ in windows]
        for i in rows:
            edges = np.flatnonzero(np.diff(np.r_[False,image[i]<threshold,False].astype(int)))
            for lo,hi in edges.reshape(-1,2):
                mid = (lo+hi)/2
                for j,(a,b) in enumerate(windows):
                    if 12<=hi-lo<=28 and a<mid<b:
                        hits[j].append(mid)
        if any(len(h)<len(rows)*.45 for h in hits):
            raise ValueError("Insufficient visible tape, check exposure or recalibrate")
        return [np.median(h) for h in hits]

    xy = centers(gray,range(154,310,4),[(151,266),(390,515)])
    xy += centers(gray.T,range(248,420,4),[(48,150),(305,396)])
    references = {"lift":[231,478,82,344],"stack":[231,477,82,344],
                  "sort":[190,437,102,363],"sort_late":[220,465,98,357]}
    choices = ("sort","sort_late") if task=="sort" else (task,)
    delta,name = min((np.max(np.abs(np.subtract(xy,references[n]))),n) for n in choices)
    return name, float(delta)


def identify(rgb, task):
    name, delta = _match(rgb, task)
    if delta > 6:
        raise ValueError(f"Unexpected table alignment ({delta:.1f} px), recalibrate before use")
    return name



class TableLocator(FrontCubeLocator):
    """Isolate the dominant coloured component under changes in exposure."""

    red_difference = 32
    red_ratio = 1.25

    @classmethod
    def _colored_pixels(cls, rgb, color):
        from scipy.ndimage import label, binary_fill_holes
        r,g,b = rgb.astype(np.int16).transpose(2,0,1)
        if color=="red":
            mask = (r>60) & (r-np.maximum(g,b)>cls.red_difference) & (r>cls.red_ratio*np.maximum(g,b))
        elif color=="green":
            other = np.maximum(r, b)
            contrast = g-other
            mask = (g > 65) & (contrast > 18) & (g > 1.10*other)
            # A green cast can connect a large patch of tabletop to the mask.
            # Estimate its tint from bright, nearly neutral pixels only.
            if np.count_nonzero(mask) > mask.size*.08:
                background = contrast[(other > 110) & (np.abs(contrast) < 50)]
                if background.size > mask.size*.2:
                    mask &= contrast > np.median(background)+16
        else:
            raise ValueError(color)
        groups,n = label(mask,np.ones((3,3)))
        if not n:
            return None
        sizes = np.bincount(groups.ravel())[1:]
        if sizes.max()<35:
            return None
        y,x = np.where(binary_fill_holes(groups==1+np.argmax(sizes)))
        return np.column_stack((x,y))+.5

    def locate(self,rgb,color="red",*,max_residual_px=4,allow_hidden_top=False):
        # A rotated square can be sqrt(2) wider than an axis-aligned box.
        # Validate its observed silhouette before accepting a coarse box.
        from track1.stack_inspection import fit_observed_cube
        from types import SimpleNamespace
        seed = super().locate(rgb,color,max_residual_px=max(10,max_residual_px),
                              allow_hidden_top=allow_hidden_top)
        if seed is None:
            return None
        fit = fit_observed_cube(SimpleNamespace(locator=self),
                                [(rgb,self.intrinsics,self.world_to_camera)],color,seed,tabletop=True)
        if fit is not None and np.linalg.norm(fit[:2]-seed)<.009:
            return fit[:2]
        return super().locate(rgb,color,max_residual_px=min(4,max_residual_px),
                              allow_hidden_top=allow_hidden_top)


class LetterLocator(TableLocator):
    red_difference = 44
    red_ratio = 1.45


class LowContrastLocator(TableLocator):
    """Retain a faded printed face for the whole-silhouette check only."""
    red_difference = 26
    red_ratio = 1.17


def check_view(cfg, rgb, task):
    if "recorded_view" in cfg:
        found = identify(rgb,task)
        if cfg["recorded_view"] != found:
            raise ValueError(f"Expected {cfg['recorded_view']}, saw {found}. Refit the front camera")


def silhouette_pose(locator, image, seed, *, color="red", mask=TableLocator, inset=0):
    """Fallback for a printed cube. Compare the entire mask to the projected solid."""
    from scipy.optimize import least_squares
    from scipy.spatial import ConvexHull
    from scipy.spatial.transform import Rotation

    pixels = mask._colored_pixels(image, color)
    if pixels is None or not 500 <= len(pixels) <= 2300:
        return None
    low, high = pixels.min(0), pixels.max(0)
    if np.any(high-low>72) or np.any(low<3) or np.any(high>[636,476]):
        return None
    if inset:
        from scipy.ndimage import binary_erosion
        region = np.zeros(image.shape[:2], dtype=bool)
        u, v = pixels.astype(int).T
        region[v, u] = True
        pixels = np.column_stack(np.where(binary_erosion(region, iterations=inset))[::-1]) + .5
        if len(pixels) < 500:
            return None
    # Match support lines of the two convex silhouettes in 32 directions.
    theta = np.arange(32)*np.pi/16
    directions = np.stack([np.cos(theta),np.sin(theta)])
    observed = (pixels@directions).max(0)+.5

    def project(x):
        corners = Rotation.from_euler("z",x[2]).apply(locator.corners)
        return locator._project(corners+[*x[:2],0],locator.intrinsics,locator.world_to_camera)

    def residual(x):
        return (project(x)@directions).max(0)-observed

    candidates = []
    for angle in (0.,-.45,.45):
        fit = least_squares(residual,[*seed,angle],loss="soft_l1",max_nfev=35)
        if fit.success:
            candidates.append(fit)
    if not candidates:
        return None
    best = min(candidates,key=lambda f:f.cost)
    x,y,angle = best.x
    if (not (.15<=x<=.314 and abs(y)<=.083) or np.linalg.norm(best.x[:2]-seed)>.005
            or np.median(abs(best.fun))>2):
        return None
    hull = ConvexHull(project(best.x))
    planes = hull.equations
    overlap = np.count_nonzero((pixels@planes[:,:2].T+planes[:,2]).max(1)<=0)
    iou = overlap / (len(pixels)+hull.volume-overlap)
    if iou < .80:
        return None
    return best.x[:2], (angle+np.pi/4)%(np.pi/2)-np.pi/4


def inset_red_pose(locator, image, seed):
    """Recover a coherent one-pixel color fringe on a printed red cube.

    Only for a failed initial Stack view. Two color masks must agree on a
    nearby pose, and the original, unmodified silhouette must still agree
    with the full projected cube. Do not invent corners behind a jaw.
    """
    from track1.stack_tracking import silhouette_overlap
    a = silhouette_pose(locator, image, seed, mask=LetterLocator, inset=1)
    if a is None or np.linalg.norm(a[0] - seed) > .0025:
        return None
    # The wider color band can include one more pixel of chroma bleed.
    b = silhouette_pose(locator, image, seed, mask=TableLocator, inset=1)
    if b is None:
        b = silhouette_pose(locator, image, seed, mask=TableLocator, inset=2)
    if b is None or np.linalg.norm(a[0] - b[0]) > .001:
        return None
    # Two adjacent faces of a square give equivalent headings.
    heading_delta = (b[1] - a[1] + np.pi/4) % (np.pi/2) - np.pi/4
    if abs(heading_delta) > .05 or silhouette_overlap(locator, image, "red", *a) < .80:
        return None
    return a


if __name__ == "__main__":
    import argparse
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("lift","stack","sort"))
    parser.add_argument("frame",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--base",type=Path,help="Preserve wrist and jaw settings only")
    parser.add_argument("--cross-view",action="store_true",
                        help="Use wrist compensation with a verified Stack wrist calibration")
    parser.add_argument("--rigid-tracking",action="store_true",
                        help="Use bounded Stack wrist tracking with measured wrist intrinsics and mount")
    parser.add_argument("--robust", action="store_true",
                        help="Verify tape now and at each start, enable bounded visual feedback")
    args = parser.parse_args()
    rgb = np.array(Image.open(args.frame).convert("RGB"))
    name = _match(rgb, args.task)[0] if args.robust else identify(rgb, args.task)
    cfg = dict(profile(name), recorded_view=name)
    if args.robust:
        from track1.stack_v2 import Rectifier
        from track1.table_alignment import align_view
        rectify = Rectifier(np.asarray(cfg["front_K"]), cfg["front_dist"], cfg["rectified_K"])
        loc = FrontCubeLocator(cfg["rectified_K"], cfg["front_from_base"])
        _, report = align_view(loc, rectify, rgb, args.task, name)
        print("Table alignment", report)
        # Save the prior only. Each episode recomputes its own correction.
        cfg.update(auto_table=True, visual_feedback=True)
        if args.task == "stack":
            args.rigid_tracking = args.cross_view = True
    if args.base:
        original = json.loads(args.base.read_text())
        if offline_camera(args.base, original):
            parser.error("Offline test fixture. Supply measured wrist calibration.")
        for field in ("wrist_K","wrist_dist","wrist_from_tip","jaw_profile","left_jaw","right_jaw"):
            if field in original:
                cfg[field] = original[field]
    if args.task=="stack" and "wrist_K" not in cfg:
        parser.error("Stack needs --base with measured wrist_K")
    if args.cross_view or args.rigid_tracking:
        if args.task != "stack" or "wrist_from_tip" not in cfg:
            parser.error("Wrist options require Stack and measured wrist_from_tip in --base")
        from track1.stack_v2 import extrinsics, intrinsics
        extrinsics(cfg["wrist_from_tip"])
        intrinsics(cfg["wrist_K"])
        if args.cross_view:
            cfg["cross_view"] = True
        if args.rigid_tracking:
            cfg["rigid_tracking"] = True
    with args.output.open("x") as out:
        json.dump(cfg,out,indent=2)
    print("Matched",name,"Check independent table points before deployment.")
