import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation

from track1.check_console import draw_front, fixture, observation
from track1.console_policy import ArmMap, DummyPolicy, DummyPolicyConfig
from track1.arm_spec import COURSE_URDF, JOINT_NAMES


def urdf_pose(element):
    result = np.eye(4)
    result[:3, 3] = np.fromstring(element.get("xyz"), sep=" ")
    result[:3, :3] = Rotation.from_euler("xyz", np.fromstring(element.get("rpy"), sep=" ")).as_matrix()
    return result


def lateral_extent(urdf):
    """Conservative Y bounds from boxes enclosing every course collision STL."""
    robot = ElementTree.parse(urdf).getroot()
    boxes = {}
    for link in robot.findall("link"):
        points = []
        for collision in link.findall("collision"):
            mesh = collision.find("geometry/mesh")
            path = urdf.parent / mesh.attrib["filename"]
            with path.open("rb") as stream:
                ascii_stl = stream.read(11) == b"solid ASCII"
            if ascii_stl:
                with path.open() as stream:
                    vertices = np.loadtxt((line.split("vertex", 1)[1] for line in stream if "vertex" in line))
            else:
                triangles = np.fromfile(path, dtype=[("normal", "<3f4"), ("points", "<9f4"),
                                                      ("attributes", "<u2")], offset=84)
                vertices = triangles["points"].reshape(-1, 3)
            scale = np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
            bounds = np.array([vertices.min(axis=0), vertices.max(axis=0)]) * scale
            corners = np.array(np.meshgrid(*bounds.T)).reshape(3, -1).T
            local = urdf_pose(collision.find("origin"))
            points.extend(corners @ local[:3, :3].T + local[:3, 3])
        boxes[link.attrib["name"]] = np.array(points)
    children = {}
    for joint in robot.findall("joint"):
        axis = joint.find("axis")
        axis = None if joint.get("type") == "fixed" else np.fromstring(axis.get("xyz"), sep=" ")
        parent = joint.find("parent").get("link")
        children.setdefault(parent, []).append((joint.find("child").get("link"), urdf_pose(joint.find("origin")),
                                                axis, joint.get("name")))

    def bounds(q):
        pending = [("base_link", np.eye(4))]
        lows, highs = [], []
        while pending:
            name, pose = pending.pop()
            if boxes[name].size:
                y = boxes[name] @ pose[1, :3] + pose[1, 3]
                lows.append(y.min())
                highs.append(y.max())
            for child, origin, axis, joint in children.get(name, []):
                child_pose = pose @ origin
                if axis is not None:
                    rotation = Rotation.from_rotvec(q[JOINT_NAMES.index(joint)] * axis)
                    child_pose[:3, :3] = child_pose[:3, :3] @ rotation.as_matrix()
                pending.append((child, child_pose))
        return min(lows), max(highs)
    return bounds


class ConsolePolicyTest(unittest.TestCase):
    def test_arm_map_reversed_joints_offset_and_scale(self):
        mapping = ArmMap({"joint_zero_deg": [10, -20, 5, 0, 1], "joint_sign": [-1, 1, -1, 1, 1],
                          "gripper_percent": [10, 90], "gripper_rad": [0., 1.]})
        q = np.r_[np.deg2rad([5, 2, 3, 1, -4]), .5]
        native = mapping.to_console(q)
        np.testing.assert_allclose(native, [5, -18, 2, 1, -3, 50])
        np.testing.assert_allclose(mapping.to_model(native), q)

    def load_fixture(self, task):
        urdf = Path(os.getenv("TRACK1_TEST_URDF", COURSE_URDF))
        if not urdf.is_file():
            self.skipTest("Set TRACK1_TEST_URDF to the course URDF")
        spec = fixture(urdf)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "synthetic.json"
            path.write_text(json.dumps(spec), encoding="utf-8")
            with patch.dict(os.environ, TRACK1_RIG_PROFILE=str(path)):
                policy = DummyPolicy(DummyPolicyConfig("dual_arm" if task == "sort" else "single_arm"))
        obs = observation(task, draw_front(task, spec["front"]))
        inputs = dict(images=obs["images"], state=obs["state"], prompt=obs["task"]["prompt"])
        return policy, inputs

    def test_stationary_arm_waits_then_stops(self):
        policy, inputs = self.load_fixture("lift")
        measured = inputs["state"]["right_arm"][:5]
        phases = []
        for _ in range(120):
            command = policy.get_action(inputs)
            self.assertLessEqual(max(abs(command[:5] - measured)), np.rad2deg(.05) + .001)
            phases.append(policy.phase)
        self.assertEqual(set(phases), {"approach", "hold"})
        self.assertEqual(policy.reason, "tracking timeout at approach")
        np.testing.assert_allclose(command[:5], measured)

    def test_sort_handover_at_outer_regions(self):
        policy, inputs = self.load_fixture("sort")
        bounds = lateral_extent(policy.urdf)
        left_y = policy.profile["sort"]["origins_m"]["left"][1]
        first_tick = {}
        min_gap = np.inf
        for tick in range(1, 501):
            targets = policy.get_action(inputs).reshape(2, 6)
            first_tick.setdefault(policy.phase, tick)
            # Use per-arm mappings for the real console home + virtual follower feedback.
            widths = [bounds(q) for q in policy.measured]
            min_gap = min(min_gap, left_y + widths[0][0] - widths[1][1])
            if policy.phase == "hold":
                break
            for side, target in zip(("left_arm", "right_arm"), targets):
                inputs["state"][side] = target.copy()
                inputs["state"][side][5] = max(target[5], 20.)
        self.assertGreater(min_gap, 0)
        self.assertIn("left_retreat", first_tick)
        self.assertEqual(policy.reason, "planner returned after left_retreat")
        self.assertLessEqual(first_tick["hold"], 360)  # 12 s at 30 Hz before compute / IO
        print(f"Virtual Sort: lower-bound Y gap {min_gap:.4f} m, phase starts {first_tick}")

    def test_stack_release_with_injected_support_residual(self):
        policy, inputs = self.load_fixture("stack")
        first_tick = {}
        for tick in range(1, 391):
            target = policy.get_action(inputs)
            first_tick.setdefault(policy.phase, tick)
            if policy.phase == "hold":
                break
            feedback = policy.arms[0].to_model(target)
            feedback[5] = max(feedback[5], .2)  # Jaw blocked by a virtual object.
            if policy.phase == "seat":
                # Inject the sensor signature consumed by the seat check. The
                # underlying fixture has static images and no contact physics.
                pose = policy.controller._tip_transform
                q = feedback[:5]
                dz = np.array([(pose(q + e)[2, 3] - pose(q)[2, 3]) / .001 for e in .001 * np.eye(5)])
                joint = np.argmax(abs(dz))
                q[joint] += .0012 / dz[joint]
            inputs["state"]["right_arm"] = policy.arms[0].to_console(feedback)
        self.assertLess(first_tick["settle"], first_tick["release"])
        self.assertLess(first_tick["release"], first_tick["retreat"])
        self.assertEqual(policy.reason, "planner returned after retreat")
        print(f"Injected Stack support response: phase starts {first_tick}")
