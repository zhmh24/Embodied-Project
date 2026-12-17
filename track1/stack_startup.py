"""Guarded Stack start from the observed folded SO-101 pose. All lengths in m."""
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from track1.stack_mount import origin


def _rz(angle):
    m = np.eye(4)
    m[:3, :3] = Rotation.from_euler("z", angle).as_matrix()
    return m


@lru_cache(maxsize=3)
def meshes(path):
    tree = ET.parse(path)

    def points(name):
        parts = []
        for item in tree.findall(f"./link[@name='{name}']/collision"):
            mesh = item.find("geometry/mesh")
            if mesh is None:
                raise ValueError("Expected SO-101 collision meshes")
            data = (Path(path).parent / mesh.get("filename")).read_bytes()
            n = int.from_bytes(data[80:84], "little")
            if n and len(data) == 84 + 50*n:
                dtype = np.dtype([("normal", "<3f4"), ("xyz", "<9f4"), ("flags", "<u2")])
                v = np.frombuffer(data, dtype, offset=84)["xyz"].reshape(-1, 3)
            elif data.startswith(b"solid"):
                # The corrected camera mount is ASCII, the other parts are binary.
                v = np.array([line.split()[1:] for line in data.splitlines()
                              if line.lstrip().startswith(b"vertex")], float)
            else:
                raise ValueError("Unsupported collision mesh")
            v = v * np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
            frame = origin(item)
            parts.append(v @ frame[:3, :3].T + frame[:3, 3])
        v = np.unique(np.concatenate(parts), axis=0)
        return v[ConvexHull(v).vertices]

    return (points("shoulder_link")[:, 0].min(), points("gripper_link"),
            points("moving_jaw_so101_v1_link"), origin(tree.find("./joint[@name='gripper']")))


class FoldedStart:
    """Precheck the whole elbow arc and check measured tracking at every callback."""

    def __init__(self, controller, path, arm):
        self.policy, self.arm = controller, arm
        self.edge, self.fixed, self.moving, self.joint = meshes(Path(path).resolve())
        from track1.kinematics import UrdfKinematics
        self.elbow_limit = UrdfKinematics(path).limits[2, 1]
        self.to_hand = np.linalg.inv(controller.tip_frame)
        self.start = None
        self.index = 0
        self.wait = 0
        self.blocked = None
        self.minimum = np.full(3, np.inf)

    def transforms(self, q):
        hand = self.policy._tip_transform(q[:5]) @ self.to_hand
        jaw = (q[5] - self.arm.offset[5]) / self.arm.scale[5]
        return hand, hand @ self.joint @ _rz(jaw)

    def floor_height(self, q):
        return min((v @ m[2, :3]).min()+m[2, 3] for m, v in
                   zip(self.transforms(q), (self.fixed, self.moving), strict=True))

    def clearance(self, q, xy):
        p = self.policy
        hand, finger = self.transforms(q)
        shoulder = p.frames[0] @ _rz(q[0])
        shoulder[2, 3] += p.station_z
        rel = np.linalg.solve(shoulder, hand)
        gap = self.edge - (self.fixed @ rel[0, :3]).max() - rel[0, 3]
        centers = np.column_stack((xy, [.015, .015]))
        radius = np.array([.015*np.sqrt(2), .015*np.sqrt(2), .015])
        floor = cubes = np.inf
        for m, vertices in ((hand, self.fixed), (finger, self.moving)):
            v = vertices @ m[:3, :3].T + m[:3, 3]
            lo, hi = v.min(0), v.max(0)
            sep = np.maximum(centers-hi, lo-centers)-radius
            distance = np.linalg.norm(np.maximum(sep, 0), axis=1)
            # Extra separating planes tighten the bound for a diagonal pass.
            # The circumscribed disk covers every yaw of a 30 mm cube.
            if distance.min() < .008:
                a = np.arange(32)*np.pi/16
                axes = np.stack((np.cos(a), np.sin(a)))
                margin = (centers[:, :2] @ axes - (v[:, :2] @ axes).max(0)).max(1)
                distance = np.maximum(distance, margin-radius[0])
            cubes = min(cubes, distance.min())
            floor = min(floor, lo[2])
        return np.array([floor, gap, cubes])

    def valid(self, q):
        p = self.policy
        # An encoder observation under load can exceed the console's command
        # range by up to three ticks. The actual URDF limit remains mandatory.
        observed_max = p.upper.copy()
        observed_max[2] = min(self.elbow_limit, p.upper[2] + 3*(2*np.pi/4095))
        return (np.all(q[:5] >= p.lower) and np.all(q[:5] <= observed_max)
                and self.arm.minimum[5] <= q[5] <= self.arm.maximum[5])

    def plan(self, q, xy):
        if self.start is not None or self.blocked:
            return False
        angles = np.rad2deg(np.r_[q[:5], (q[5]-self.arm.offset[5])/self.arm.scale[5]])
        if (not np.isfinite(angles).all() or np.any(angles < [-5,-100,72,56,-12,-10])
                or np.any(angles > [16,-80,94,79,17,10])):
            return False
        xy = np.asarray(xy, float)
        if xy.shape != (2, 2) or not np.isfinite(xy).all() or np.linalg.norm(xy[0]-xy[1]) < .045:
            return False
        path = np.tile(q, (65, 1))
        t = np.linspace(0., 1., len(path))
        path[:, 2] -= np.deg2rad(16)*t*t*(3-2*t)
        if not all(map(self.valid, path)) or self.policy._tip_transform(path[-1, :5])[2, 3] < .065:
            return False
        distances = np.array([self.clearance(a, xy) for a in path])
        self.minimum = distances.min(axis=0)
        if not np.all(self.minimum >= [.005, .0008, .008]) or np.any(np.diff(distances[:, 0]) < -1e-6):
            return False
        self.start, self.path, self.xy = q.copy(), path[::2], xy.copy()
        # Send only bounded targets along the already checked rising arc.
        self.path[:, 2] = np.minimum(self.path[:, 2], self.policy.upper[2])
        return True

    def advance(self, q):
        if self.blocked:
            return q
        if (not self.valid(q) or not np.all(self.clearance(q, self.xy) >= [.005, .0008, .008])
                or np.max(abs(q[:5] - self.path[self.index, :5])) > .035
                or abs(q[5]-self.start[5]) > 1.):
            self.blocked = "fold_tracking_or_clearance"
            return q
        last = self.index == len(self.path)-1
        if abs(q[2]-self.path[self.index, 2]) > (.006 if last else .012):
            self.wait += 1
            if self.wait > 12:
                self.blocked = "fold_no_progress"
                return q
            return self.path[self.index].copy()
        self.wait = 0
        if last:
            return None
        self.index += 1
        return self.path[self.index].copy()
