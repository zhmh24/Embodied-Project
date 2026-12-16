"""Shared task geometry in the right arm base frame, metres."""
import numpy as np

ANGLES = {"horizontal": 0, "red-forward": 20, "green-forward": -20}
RADII = (80, 100)
COLORS = ("red", "green")
REFERENCE_LIMIT = .005
GOAL_LIMIT = .012
MIDPOINT_LIMIT = .008


def goals(center, pattern, radius_mm):
    if pattern not in ANGLES or radius_mm not in RADII:
        raise ValueError("Unknown symmetry instruction")
    center = np.asarray(center, dtype=float)
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError("Invalid reference")
    angle = np.deg2rad(ANGLES[pattern])
    offset = radius_mm / 1000 * np.array([np.sin(angle), np.cos(angle)])
    return {"red": center + offset, "green": center - offset}


def layout(rng):
    # Source cubes stay in their own half. No source already meets its goal.
    return {"yellow": rng.uniform([.201, .169], [.224, .189]),
            "red": rng.uniform([.185, .325], [.245, .37]),
            "green": rng.uniform([.185, -.012], [.245, .033])}


def errors(positions, center, pattern, radius_mm):
    target = goals(center, pattern, radius_mm)
    delta = {c: float(np.linalg.norm(positions[c] - target[c])) for c in COLORS}
    delta["yellow"] = float(np.linalg.norm(positions["yellow"] - center))
    midpoint = (positions["red"] + positions["green"]) / 2
    return delta, float(np.linalg.norm(midpoint - positions["yellow"]))


def aligned(delta, midpoint):
    return (all(delta[c] <= GOAL_LIMIT for c in COLORS)
            and delta["yellow"] <= REFERENCE_LIMIT and midpoint <= MIDPOINT_LIMIT)
