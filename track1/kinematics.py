"""Forward kinematics for the console, using only the joints in the course URDF."""

from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation

from track1.arm_spec import JOINT_NAMES


class UrdfKinematics:
    """Right-handed URDF joint coordinates, metres and radians, relative to base_link."""

    def __init__(self, path):
        joints = ElementTree.parse(path).getroot().findall("joint")
        named = {joint.attrib["name"]: joint for joint in joints}
        parents = {joint.find("child").attrib["link"]: joint for joint in joints}
        self.limits = np.array([[float(named[name].find("limit").attrib[key])
                                 for key in ("lower", "upper")] for name in JOINT_NAMES])
        self.chains = {}
        for link in ("gripper_frame_link", "camera_link"):
            child = link
            chain = []
            while child != "base_link":
                joint = parents[child]
                origin = joint.find("origin")
                transform = np.eye(4)
                transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                transform[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
                index = None
                axis = None
                if joint.attrib["type"] != "fixed":
                    index = JOINT_NAMES[:5].index(joint.attrib["name"])
                    axis = np.fromstring(joint.find("axis").attrib["xyz"], sep=" ")
                    axis /= np.linalg.norm(axis)
                chain.append((transform, index, axis))
                child = joint.find("parent").attrib["link"]
            self.chains[link] = chain[::-1]

    def transform(self, angles, link="gripper_frame_link"):
        pose = np.eye(4)
        for origin, index, axis in self.chains[link]:
            pose = pose @ origin
            if index is not None:
                pose[:3, :3] = pose[:3, :3] @ Rotation.from_rotvec(axis * angles[index]).as_matrix()
        return pose
