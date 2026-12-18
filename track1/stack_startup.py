"""Guarded Stack start from the observed folded SO-101 pose. All lengths in m."""
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from track1.stack_mount import origin


def _separation_axes():
    az = np.arange(32) * np.pi / 16
    tilt = np.arange(1, 8)[:, None] * np.pi / 16
    return np.column_stack(((np.cos(az)*np.cos(tilt)).ravel(),
                            (np.sin(az)*np.cos(tilt)).ravel(),
                            np.repeat(-np.sin(tilt), len(az))))


_DOWN = _separation_axes()
_RADII = .015*(np.sqrt(2)*np.linalg.norm(_DOWN[:, :2], axis=1) + abs(_DOWN[:, 2]))

def cylinder_bound(vertices,center,seed):
    """Tighten a lower bound, without estimating the yaw or assuming a visible face.

    A vector between convex sets suggests a separating axis. Only the support
    gap along a unit axis, never the distance between two witness points,
    can certify clearance. Stop early when an upper bound proves it too small.
    """
    radius=.015*np.sqrt(2)
    u=seed
    best=0.
    w=None
    for _ in range(24):
        idx=np.argmax(vertices@u)
        block=center.copy()
        block[2]-=.015*np.sign(u[2])
        block[:2]-=radius*u[:2]/max(np.linalg.norm(u[:2]),1.e-15)
        a=block-vertices[idx]
        support=center@u-np.max(vertices@u)-.015*abs(u[2])-radius*np.linalg.norm(u[:2])
        best=max(best,support)
        if best>=.008:break
        if w is None:w=a
        else:
            direction=a-w
            w=w+np.clip(-(w@direction)/max(direction@direction,1.e-18),0,1)*direction
        length=np.linalg.norm(w)
        if length<.008 or length-best<1.e-7:break
        u=w/length
    return best


def _rz(angle):
    m = np.eye(4)
    m[:3, :3] = Rotation.from_euler("z", angle).as_matrix()
    return m


@lru_cache(maxsize=8)
def link_hulls(path, names, split=False):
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
        def hull(vertices):
            v = np.unique(vertices, axis=0)
            return v[ConvexHull(v).vertices]
        if split:
            return tuple(map(hull, parts))
        return hull(np.concatenate(parts))

    return tuple(points(name) for name in names)


@lru_cache(maxsize=3)
def meshes(path):
    names = ("shoulder_link", "gripper_link", "moving_jaw_so101_v1_link")
    return (*link_hulls(path, names), origin(ET.parse(path).find("./joint[@name='gripper']")))


def segment_samples(q, target):
    """Include the midpoint and endpoint, at most 0.375 degrees per arm axis."""
    span = np.max(abs(target[:5]-q[:5]))
    steps = 2*max(1, int(np.ceil(span/np.deg2rad(.75))))
    return np.linspace(q, target, steps+1)[1:]


class FoldedStart:
    """Precheck the whole elbow arc and check measured tracking at every callback."""

    MIN_GAPS = np.array([.005, .0008, .008])  # table, shoulder, cubes in meters

    def __init__(self, controller, path, arm):
        self.policy, self.arm = controller, arm
        self.shoulder, self.fixed, self.moving, self.joint = meshes(Path(path).resolve())
        self.edge=self.shoulder[:,0].min()
        # Each unit normal gives a lower bound on separation. Additional
        # directions may prove clearance, never certify an overlapping pair.
        a=np.arange(16)*np.pi/8
        radius=np.tan(np.deg2rad([1,3,6,12,20,32,48,65,80]))[:,None]
        dirs=np.c_[np.ones(radius.size*len(a)),(radius*np.sin(a)).ravel(),(radius*np.cos(a)).ravel()]
        self.axes=dirs/np.linalg.norm(dirs,axis=1)[:,None]
        self.support=(self.shoulder@self.axes.T).min(0)
        self.path_to_model = Path(path).resolve()
        self.refinements=0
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

    def component_gap(self, rel, moving):
        """Check individual URDF parts when one hull bridges empty space.

        Each pair needs a separating plane. The worst pair bounds the gap
        for both assemblies, even when different pairs use different planes.
        """
        hand = 'moving_jaw_so101_v1_link' if moving else 'gripper_link'
        shoulder, parts = link_hulls(self.path_to_model, ('shoulder_link',hand), split=True)
        bounds = [(s @ self.axes.T).min(0) for s in shoulder]
        gap = np.inf
        for part in parts:
            support = ((part @ rel[:3,:3].T + rel[:3,3]) @ self.axes.T).max(0)
            for lower in bounds:
                gap = min(gap, (lower-support).max())
        return gap

    def clearance(self, q, xy):
        p = self.policy
        hand, finger = self.transforms(q)
        shoulder = p.frames[0] @ _rz(q[0])
        shoulder[2, 3] += p.station_z
        gap=np.inf
        for m,v in ((hand,self.fixed),(finger,self.moving)):
            rel=np.linalg.solve(shoulder,m)
            plane=self.edge-(v@rel[0,:3]).max()-rel[0,3]
            if plane<.0008:
                hull=v@rel[:3,:3].T+rel[:3,3]
                extra=np.max(self.support-(hull@self.axes.T).max(0))
                plane=max(plane,extra)
                if plane<.0008:
                    plane=max(plane,self.component_gap(rel,v is self.moving))
                if plane>=.0008:self.refinements+=1
            gap=min(gap,plane)
        centers = np.column_stack((xy, np.full(len(xy), .015)))
        radius = np.array([.015*np.sqrt(2), .015*np.sqrt(2), .015])
        floor = cubes = np.inf
        for m, vertices in ((hand, self.fixed), (finger, self.moving)):
            v = vertices @ m[:3, :3].T + m[:3, 3]
            lo, hi = v.min(0), v.max(0)
            floor = min(floor, lo[2])
            if not len(centers):
                continue
            sep = np.maximum(centers-hi, lo-centers)-radius
            distance = np.linalg.norm(np.maximum(sep, 0), axis=1)
            # Extra separating planes tighten the bound for a diagonal pass.
            # The circumscribed disk covers every yaw of a 30 mm cube.
            if distance.min() < .008:
                a = np.arange(32)*np.pi/16
                axes = np.stack((np.cos(a), np.sin(a)))
                margin = (centers[:, :2] @ axes - (v[:, :2] @ axes).max(0)).max(1)
                distance = np.maximum(distance, margin-radius[0])
            if distance.min() < .008:
                # A tilted plane can separate an inclined finger from a cube
                # even when their horizontal projections overlap. The support
                # of an enclosing cylinder bounds every possible cube yaw.
                # Sampling fewer normals can only underestimate the true gap.
                hull_support = (v @ _DOWN.T).max(0)
                margins=centers @ _DOWN.T - hull_support - _RADII
                bound = margins.max(1)
                distance = np.maximum(distance, bound)
                for i in np.flatnonzero(distance<.008):
                    distance[i]=max(distance[i],cylinder_bound(v,centers[i],_DOWN[np.argmax(margins[i])]))
            cubes = min(cubes, distance.min())
        return np.array([floor, gap, cubes])

    def observed_max(self):
        p = self.policy
        # An encoder observation under load can exceed the console's command
        # range by up to three ticks. The actual URDF limit remains mandatory.
        observed_max = p.upper.copy()
        observed_max[2] = min(self.elbow_limit, p.upper[2] + 3*(2*np.pi/4095))
        return observed_max

    def valid(self, q):
        return (np.all(q[:5] >= self.policy.lower) and np.all(q[:5] <= self.observed_max())
                and self.arm.minimum[5] <= q[5] <= self.arm.maximum[5])

    def _endpoints(self, q):
        yield 16
        if not getattr(self.policy,'estimated',False):
            return
        yield from (14,12,18,20,15,17,13,19)
        # A fixed endpoint can run beyond the height needed for the next phase.
        # Find the first elbow tick reaching that height. Verify its entire
        # trajectory below, including joint limits and the rising-floor test.
        for ticks in range(1, int(20*4095/360)+1):
            angle = ticks*360/4095
            trial = q[:5].copy()
            trial[2] -= np.deg2rad(angle)
            if self.policy._tip_transform(trial)[2,3] >= .065:
                yield angle
                return

    def plan(self, q, xy):
        if self.start is not None or self.blocked:
            return False
        self.clearance_warnings = []
        self.closest_rejected = None
        self.minimum = np.full(3, np.inf)
        angles = np.rad2deg(np.r_[q[:5], (q[5]-self.arm.offset[5])/self.arm.scale[5]])
        if (not np.isfinite(angles).all() or np.any(angles < [-5,-100,72,56,-12,-10])
                or np.any(angles > [16,-80,94,79,17,10])):
            return False
        xy = np.asarray(xy, float)
        if xy.shape != (2, 2) or not np.isfinite(xy).all() or np.linalg.norm(xy[0]-xy[1]) < .045:
            return False
        # Keep the same elbow-only sweep and maximum step. A shorter arc
        # can avoid a late obstacle, a longer one can reach the required height.
        # Search intermediate endpoints only if the original set fails.
        for degrees in self._endpoints(q):
            path = np.tile(q, (2*int(np.ceil(2*degrees))+1, 1))
            t = np.linspace(0., 1., len(path))
            path[:, 2] -= np.deg2rad(degrees)*t*t*(3-2*t)
            if not all(map(self.valid, path)) or self.policy._tip_transform(path[-1, :5])[2, 3] < .065:
                continue
            distances = np.array([self.clearance(a, xy) for a in path])
            self.minimum = distances.min(axis=0)
            if not np.isfinite(distances).all():
                self.closest_rejected = None
                return False
            rising = np.all(np.diff(distances[:, 0]) >= -1e-6)
            if np.any(self.minimum < self.MIN_GAPS):
                self.clearance_warnings.append(dict(degrees=degrees,minimum_mm=(self.minimum*1000).tolist()))
                # Every arc starts at this same measured pose.
                if np.any(distances[0] < self.MIN_GAPS):
                    self.closest_rejected = None
                    return False
                if rising:
                    # Rank diagnostic summaries only. No rejected path is retained.
                    ratios = self.minimum / self.MIN_GAPS
                    i = int(np.argmin(ratios))
                    key = (float(ratios[i]), -degrees)
                    best = self.closest_rejected
                    if best is None or key > (best['fraction'], -best['degrees']):
                        self.closest_rejected = dict(degrees=degrees, fraction=key[0],
                            obstacle=('table','shoulder','blocks')[i],
                            gap_mm=float(self.minimum[i]*1000), required_mm=float(self.MIN_GAPS[i]*1000),
                            minimum_mm=(self.minimum*1000).tolist())
                continue
            if not rising:
                continue
            self.closest_rejected = None
            self.start, self.path, self.xy = q.copy(), path[::2], xy.copy()
            self.path[:, 2] = np.minimum(self.path[:, 2], self.policy.upper[2])
            self.arc_degrees = degrees
            return True
        return False

    def _next_target(self, q, index):
        """Check the next command from measured joints, including tracking error."""
        target = self.path[index]
        # Sample at least the midpoint and endpoint, and more densely when
        # lag would make a step longer than the nominal planning spacing.
        for sample in segment_samples(q, target):
            gaps = self.clearance(sample,self.xy)
            if not self.valid(sample) or not np.isfinite(gaps).all() or np.any(gaps < self.MIN_GAPS):
                self.blocked = "fold_next_segment"
                self.segment_stop = dict(index=index, gap_mm=(1000*gaps).tolist()
                                         if np.isfinite(gaps).all() else None)
                return q.copy()
        self.index = index
        return target.copy()

    def advance(self, q):
        if self.blocked:
            return q
        if (not self.valid(q) or not np.all(self.clearance(q, self.xy) >= self.MIN_GAPS)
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
            return self._next_target(q,self.index)
        self.wait = 0
        if last:
            return None
        return self._next_target(q,self.index+1)
