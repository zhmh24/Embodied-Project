"""Offline parity check for inputs collected with the synthetic normalized bus.

Replay the simulated measurements through the extracted V2 PolicyFileAdapter.
Compare phase, finish state and position targets after encoder quantization.
This script opens neither a simulator nor a hardware connection.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]


def encoded_target(command, data, profile):
    native = np.asarray(command, dtype=float)
    assert native.shape == (6,) and np.all(np.isfinite(native))
    assert np.max(abs(native[:5])) <= 100 and 0 <= native[5] <= 100
    spans = np.asarray(data["spans"])
    ticks = np.floor((native[:5]+100)*spans/200)
    g = np.floor(native[5]*data["jaw"]/100)*100/data["jaw"]
    opening = profile["approach"]
    max_open = opening+.4*(opening-profile["width"])/(.6-data["width"])
    angle = np.interp(g, [profile["close"], profile["width"], opening, max_open],
                      [0., data["width"], .60, 1.])
    return np.r_[(ticks-spans/2)*(2*np.pi/4095), angle]


def replay(folder, adapter, encoder_contact=False, refined=False):
    data = json.loads((folder / "inputs.json").read_text())
    cfg = folder / "calibration.json"
    assert json.loads(cfg.read_text())["offline_only"]
    os.environ["STACK_V2_CALIBRATION"] = str(cfg)
    adapter.reset("stack", normalized=True)
    adapter.set_normalized_scales({"right_arm": np.r_[np.array(data["spans"])*360/4095/200, 1.]})
    policy = adapter.policy
    controller = policy.controller
    assert controller.rigid_tracking == (data["mode"] != "free")
    assert not controller.rescan_home and not controller.occlusion_tracking
    # Synthetic high starting wrist. Never modify a field configuration.
    controller.occlusion_tracking = data["mode"] == "exposed"
    controller.encoder_contact = data.get("encoder_contact", encoder_contact)
    controller.refined_tracking = data.get("refined_tracking", refined)
    images = {}
    deltas = []
    assert data["sampled"][0] == 0 and sorted(set(data["sampled"])) == data["sampled"]
    observed = []
    previous = policy._observe

    def measured():
        if policy.reading is None:
            observed.append(t)
        return previous()

    policy._observe = measured
    for t, (q, expected, phase, finished) in enumerate(data["rows"]):
        if t in data["sampled"]:
            for view in ("front", "wrist"):
                with Image.open(folder / f"{t}-{view}.png") as image:
                    images[view] = np.asarray(image)
        obs = dict(images=images, state=dict(right_arm=np.array(q, np.float32)),
                   task=dict(prompt="stack the red cube on the green cube"))
        try:
            out = adapter.get_action(obs, strict=True)
        except RuntimeError as exc:
            if t or expected is not None or "No Stack pickup plan" not in str(exc):
                raise
            assert len(data["rows"]) == 1 and phase == "plan"
            break
        assert expected is not None
        assert (policy.phase, policy.finished) == (phase, finished), (folder, t, policy.phase, phase)
        target = encoded_target(out, data, controller.profile)
        deltas.append(np.max(np.abs(target-expected)))
    assert observed == data["sampled"], (folder, observed, data["sampled"])
    high = max(deltas, default=0.)
    print(folder.name, len(observed), "image pairs", len(deltas), "targets",
          sum(d > 1e-9 for d in deltas), "different, max", f"{high:.4g}", "rad")
    return len(observed), len(deltas), sum(d > 1e-9 for d in deltas), high


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("console", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--encoder-contact", action="store_true",
                        help="Use the encoded contact target on tapes without mode metadata")
    parser.add_argument("--refined", action="store_true", help="Use subpixel correction on older tapes")
    args = parser.parse_args()
    sys.path.insert(0, str(args.console.resolve() / "scripts"))
    from policy_adapter import PolicyFileAdapter
    adapter = PolicyFileAdapter(ROOT / "stack_v2_policy.py")
    folders = sorted(f.parent for f in args.folder.glob("*/inputs.json"))
    if not folders:
        parser.error("Expected one directory per simulated tape")
    rows = np.array([replay(folder, adapter, args.encoder_contact, args.refined) for folder in folders])
    print(len(rows), "episodes", *np.sum(rows[:, :3], axis=0).astype(int), rows[:, -1].max())
    assert rows[:, -1].max() <= 2*np.pi/4095 + 1.e-8
