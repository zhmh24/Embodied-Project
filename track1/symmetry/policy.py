"""Sequential RGB policy. No simulator state or seeded layout is available here."""
import numpy as np
from scipy.ndimage import label

from track1.arm_spec import HOME, SWAP_PARK as PARK
from track1.front_cube import FrontCubeLocator
from track1.scripted_lift import Waypoint
from track1.swap_v2 import SwapV2
from track1.symmetry.task import COLORS, REFERENCE_LIMIT, GOAL_LIMIT, aligned, errors, goals


class YellowLocator(FrontCubeLocator):
    @staticmethod
    def _colored_pixels(rgb, color):
        if color != "yellow":
            return FrontCubeLocator._colored_pixels(rgb, color)
        r, g, b = rgb.astype(float).transpose(2, 0, 1)
        mask = (r > 85) & (g > 75) & (np.minimum(r, g) > b*1.55) & (r < g*1.75) & (g < r*1.1)
        regions, n = label(mask)
        if not n:
            return None
        sizes = np.bincount(regions.ravel())[1:]
        if sizes.max() < 30 or np.count_nonzero(sizes > .35*sizes.max()) != 1:
            return None
        v, u = np.where(regions == 1+sizes.argmax())
        return np.column_stack((u, v)) + .5


class SymmetryPolicy(SwapV2):
    def phases(self, read, pattern, radius_mm):
        self.views = ("front",)
        self.last = np.tile(HOME, 2)
        self.events, self.starts = [], {}
        self.status = "clear"

        def observe():
            frame = read()
            frame["image"]["front"] = self.rectify(frame["image"]["front"])
            return frame

        for side, sl in self.slices.items():
            self.last[sl] = PARK[sl]
            yield Waypoint(side+"_clear", self.last.copy(), 22)
            if np.max(abs(read()["state"]["arm"] - self.last)) > .025:
                self.status = "clear_failed"
                return
        locator = YellowLocator(self.k, self.ex)
        center = locator.locate(observe()["image"]["front"], "yellow")
        if center is None or not (.19 <= center[0] <= .235 and .16 <= center[1] <= .198):
            self.status = "invalid_reference"
            return
        target = goals(center, pattern, radius_mm)
        for side, color in (("left", "red"), ("right", "green")):
            image = observe()["image"]["front"]
            current = locator.locate(image, "yellow")
            if current is None or np.linalg.norm(current-center) > REFERENCE_LIMIT:
                self.status = "reference_changed"
                return
            pose = self._read(image, color)
            if pose is None or not (.165 < pose[0] < .27 and
                                    .12 < abs(pose[1]-center[1]) < .225 and
                                    (pose[1] > center[1]) == (side == "left")):
                self.status = "invalid_source"
                return
            self.starts[color] = pose[:2].copy()
            if not (yield from self._transfer(observe, side, color, pose, target[color])):
                return
            if self.events[-1]["observed_error_m"] > GOAL_LIMIT:
                self.status = "placement_error"
                return
        image = observe()["image"]["front"]
        seen = {c: self._read(image, c) for c in COLORS}
        seen["yellow"] = locator.locate(image, "yellow")
        if any(p is None for p in seen.values()) or not aligned(*errors(
                {c: p[:2] for c, p in seen.items()}, center, pattern, radius_mm)):
            self.status = "unverified"
            return
        yield Waypoint("right_settle", PARK.copy(), 35)
        self.status = "complete"
