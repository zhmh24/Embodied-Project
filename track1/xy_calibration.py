"""Estimate a constant tabletop shift from independent measured cube centers."""
import argparse
import json
from pathlib import Path
import numpy as np
from .stack_v2 import matrix, extrinsics, intrinsics, ConsoleLocator, Rectifier


def corrected(cfg):
    """Correct a constant XY localization bias in right-base coordinates."""
    t = extrinsics(cfg["front_from_base"]).copy()
    offset = matrix(cfg.get("correction_mm", [0, 0]), (2,))
    if np.linalg.norm(offset) > 10:
        raise ValueError("Recalibrate camera instead of applying a large shift")
    t[:, 3] -= t[:, :2] @ (offset / 1000)
    return dict(cfg, front_from_base=t, wrist_K=cfg.get("wrist_K", cfg["front_K"]))


def errors(cfg, samples, folder):
    from PIL import Image
    cfg = corrected(cfg)
    k = intrinsics(cfg["front_K"])
    from .real_front import TableLocator, check_view
    locator = TableLocator if cfg.get("recorded_view") in ("sort","sort_late") else ConsoleLocator
    loc = locator(intrinsics(cfg.get("rectified_K",k)), cfg["front_from_base"])
    rectify = Rectifier(k, cfg.get("front_dist"), cfg.get("rectified_K"))
    result = []
    for name, color, x, y in samples:
        with Image.open(folder/name) as im:
            if im.size != (640,480):
                raise ValueError("Use unmodified 640x480 front images")
            rgb = np.array(im.convert("RGB"))
        if "recorded_view" in cfg:
            check_view(cfg,rgb,cfg["recorded_view"].split("_")[0])
        xy = loc.locate(rectify(rgb), color)
        if xy is None:
            raise ValueError(f"Cannot locate {color} in {name}")
        result.append(matrix([x,y], (2,)) - 1000*xy)
    return np.array(result)


def fit(cfg, rows, folder):
    if len(rows) < 4 or len(set(tuple(r[2:]) for r in rows)) != len(rows):
        raise ValueError("Use at least four distinct reference positions")
    train, test = rows[:-1], rows[-1:]
    offset = np.median(errors(cfg, train, folder), axis=0)
    result = dict(cfg, correction_mm=(matrix(cfg.get("correction_mm",[0,0]),(2,))+offset).tolist())
    residuals = np.linalg.norm(errors(result, train+test, folder), axis=1)
    print("Correction mm",result["correction_mm"],"residuals mm",residuals.round(2))
    if residuals.max()>2:
        raise ValueError("Residual exceeds 2 mm. Check orientation and refit camera")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("camera","samples","output"):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    result = fit(json.loads(args.camera.read_text()),json.loads(args.samples.read_text()),args.samples.parent)
    with args.output.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
