"""Offline synthetic RGB, scoring and waypoint checks. No physics or robot."""
import numpy as np
from PIL import Image, ImageDraw

from track1.arm_spec import HOME, SWAP_PARK
from track1.stack_mount import stack_urdf
from track1.symmetry.policy import YellowLocator, SymmetryPolicy
from track1.symmetry.task import ANGLES, RADII, goals, errors, aligned, layout

K = np.array([[550., 0, 320], [0, 550., 240], [0, 0, 1.]])
EX = np.array([[0., -1., 0., .179], [-1., 0., 0., .22], [0., 0., -1., .55]])
RGB = {"red": (220, 28, 24), "green": (18, 180, 70), "yellow": (240, 188, 20)}
LOC = YellowLocator(K, EX)


def render(points):
    image = Image.new("RGB", (640, 480), "#dedede")
    for color, xy in points.items():
        pixels = LOC._projected_bounds(LOC.corners + [*xy, 0])
        ImageDraw.Draw(image).rectangle(tuple(np.rint(pixels-.5).astype(int)), fill=RGB[color])
    return np.asarray(image)


def dry_run(pattern, radius):
    # Perfect joint response, synthetic release at intended goal and blank wrists.
    points = layout(np.random.default_rng(3))
    target = goals(points["yellow"], pattern, radius)
    origins = {"left": np.array([0., .358, 0.]), "right": np.zeros(3)}
    policy = SymmetryPolicy(stack_urdf(), np.full(12, -3.), np.full(12, 3.), K, EX, origins,
                            wrists={s: dict(wrist_K=K) for s in origins})
    q = np.tile(HOME, 2)
    blank = np.zeros((480, 640, 3), dtype=np.uint8)

    def read():
        return {"state": {"arm": q.copy()}, "image": {
            "front": render(points), "left_wrist": blank, "right_wrist": blank}}

    for wp in policy.phases(read, pattern, radius):
        side, phase = wp.phase.split("_", 1)
        sl = policy.slices[side]
        other = policy.slices["right" if side == "left" else "left"]
        np.testing.assert_array_equal(q[other], wp.target[other])
        q[:] = wp.target
        color = "red" if side == "left" else "green"
        if phase in ("close", "lift", "carry", "lower"):
            q[sl][-1] = .25
            points.pop(color, None)
        if phase == "release":
            points[color] = target[color]
    assert policy.status == "complete", (pattern, radius, policy.status, policy.events)
    np.testing.assert_array_equal(q, SWAP_PARK)


def main():
    assert LOC.locate(render({}), "yellow") is None
    for seed in range(100):
        xyz = layout(np.random.default_rng(seed))
        c = xyz["yellow"]
        estimate = LOC.locate(render(xyz), "yellow")
        assert np.linalg.norm(c-estimate) < .002
        for name in ANGLES:
            for radius in RADII:
                t = goals(c, name, radius)
                assert aligned(*errors(dict(t, yellow=c), c, name, radius))
                assert not aligned(*errors(dict(t, yellow=c+[.006, 0]), c, name, radius))
                assert not aligned(*errors(dict(red=t["green"], green=t["red"], yellow=c), c, name, radius))
                assert not aligned(*errors(dict(red=t["red"]+[.009, 0], green=t["green"]+[.009, 0], yellow=c), c, name, radius))
                assert not aligned(*errors(xyz, c, name, radius))
    print("100 synthetic reference detections and 600 scoring cases passed")
    for pattern in ANGLES:
        for radius in RADII:
            dry_run(pattern, radius)
    print("Six idealized waypoint sequences passed")


if __name__ == "__main__":
    main()
