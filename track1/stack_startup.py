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


@lru_cache(maxsize=3)
def meshes(path, full_arm=False):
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

    if full_arm:
        return tuple(points(name) for name in ("base_link", "shoulder_link", "upper_arm_link",
                                                "lower_arm_link", "wrist_link", "gripper_link",
                                                "moving_jaw_so101_v1_link"))
    return (points("shoulder_link"), points("gripper_link"),
            points("moving_jaw_so101_v1_link"), origin(tree.find("./joint[@name='gripper']")))


class FoldedStart:
    """Precheck the whole elbow arc and check measured tracking at every callback."""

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
        self.refinements=0
        from track1.kinematics import UrdfKinematics
        self.elbow_limit = UrdfKinematics(path).limits[2, 1]
        self.to_hand = np.linalg.inv(controller.tip_frame)
        self.start = None
        self.index = 0
        self.wait = 0
        self.blocked = None
        self.minimum = np.full(3, np.inf)
        self.route = None
        self.plan_report = None
        self.near = False
        self.retreat_model = None
        self.clear_index = 0
        self.best_gap = 0.
        self.full_clearance = False
        self.adaptive = getattr(controller, "adaptive_station", None)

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
        gap=np.inf
        for m,v in ((hand,self.fixed),(finger,self.moving)):
            rel=np.linalg.solve(shoulder,m)
            plane=self.edge-(v@rel[0,:3]).max()-rel[0,3]
            if plane<.0008:
                hull=v@rel[:3,:3].T+rel[:3,3]
                extra=np.max(self.support-(hull@self.axes.T).max(0))
                if extra>=.0008:self.refinements+=1
                plane=max(plane,extra)
            gap=min(gap,plane)
        centers = np.column_stack((xy, np.full(len(xy), .015)))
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

    def _routes(self, q, xy, near):
        # First retreat away from the nearer cube. Return to exactly the same
        # overhead endpoint, so subsequent grasp planning sees the usual pose.
        # Pan directions are tried symmetrically. Shoulder and pitch change
        # reach and elevation without changing jaw closure or wrist roll.
        tip = self.policy._tip_transform(q[:5])[:2,3]
        nearest = xy[np.argmin(np.linalg.norm(xy-tip,axis=1))]
        lean = np.sign((nearest-tip) @ np.array([-np.sin(q[0]),np.cos(q[0])]))
        sign = 1. if lean >= 0 else -1.
        if near:
            candidates = [(s*a,b,d) for a,b,d in [(3.,-.5,-.5),(4.5,-.25,-.4),(1.,-.9,-.7)]
                          for s in (sign,-sign)]
        elif self.adaptive == "233":
            candidates = [(s*a,b,d) for a,b,d in [(3.,0.,-.35),(4.5,-.5,-.4),(2.,-.25,.25)]
                          for s in (sign,-sign)]
        else:
            candidates = [(s*a,b,d) for a,b,d in [(1.25,-.55,-.45),(2.,0.,0.),(3.,-.4,-.6)]
                          for s in (sign,-sign)]
        for pan, shoulder, pitch in candidates:
            # Progress along the elbow arc is strictly increasing. Near the
            # start, additional axes reach their maximum displacement early.
            n = 40 if near else 32
            t = np.linspace(0., 1., n+1)
            smooth = t*t*(3.-2.*t)
            tail = np.linspace(0., 1., 81)
            tail = tail*tail*(3.-2.*tail)
            pivot = 4. if near else 2.
            rise = np.r_[pivot*smooth, pivot+(16.-pivot)*tail[1:]]
            offset = np.r_[smooth, 1.-tail[1:]]
            path = np.tile(q, (len(offset),1))
            path[:,2] -= np.deg2rad(rise)
            path[:,[0,1,3]] += offset[:,None]*np.deg2rad([pan,shoulder,pitch])
            yield path, (pan,shoulder,pitch), n+16

    def _alternate(self, q, xy, initial):
        if self.adaptive not in ('241','233') or not self.valid(q):
            return False
        if np.any(q[:5]>self.policy.upper) or not np.all(initial[:2]>=[.005,.0008]):
            return False
        near = initial[2] < .008
        if near:
            # The reduced-margin experiment is confined to offline analysis.
            if (getattr(self.policy,'live',True) or self.retreat_model is None
                    or initial[2]<=0 or self.retreat_model(q,xy)<.002):
                return False
        for path, bend, split in self._routes(q,xy,near):
            if (not all(map(self.valid,path)) or np.any(path[:,:5]>self.policy.upper)
                    or self.policy._tip_transform(path[-1,:5])[2,3]<.065):
                continue
            if np.max(abs(np.diff(path[::2,:5],axis=0)))>.012:
                continue
            gaps=[]
            clear=not near
            idx=0
            for i,a in enumerate(path):
                g=self.clearance(a,xy)
                if not np.all(np.isfinite(g)) or g[0]<.005 or g[1]<.0008 or g[2]<=0:
                    break
                if i and g[0]<gaps[-1][0]-1.e-6:
                    break
                if not clear:
                    # Never rely on a new inferred cube pose after moving.
                    # Require a rising floor, then latch the full gate.
                    refined=self.retreat_model(a,xy)
                    if not np.isfinite(refined) or refined<.002:
                        break
                    if g[2]>=.008 and refined>=.008:
                        clear=True
                        idx=i
                    elif i>=split or (i and refined < gaps[0][2]+.004*(i/split)**2):
                        break
                    else:
                        g[2]=refined
                if clear and g[2]<.008:
                    break
                gaps.append(g)
            else:
                if not clear:
                    continue
                self.minimum=np.min(gaps,axis=0)
                self.start,self.path,self.xy=q.copy(),path[::2].copy(),xy.copy()
                self.near=near
                self.clear_index=(idx+1)//2
                self.best_gap=gaps[0][2]
                self.route='sim_retreat' if near else 'detour'
                self.plan_report=dict(route=self.route,bend_deg=list(bend),samples=len(path),
                                      clear_sample=idx,minimum_mm=(self.minimum*1000).tolist())
                return True
        return False

    def plan(self, q, xy):
        if self.start is not None or self.blocked:
            return False
        angles = np.rad2deg(np.r_[q[:5], (q[5]-self.arm.offset[5])/self.arm.scale[5]])
        pan_min = -16 if getattr(self.policy, 'fold_side', 'right') == 'left' else -5
        if (not np.isfinite(angles).all() or np.any(angles < [pan_min,-100,72,56,-12,-10])
                or np.any(angles > [16,-80,94,79,17,10])):
            return False
        xy = np.asarray(xy, float)
        count = 1 if getattr(self.policy, 'fold_task', 'stack') == 'lift' else 2
        if (xy.shape != (count, 2) or not np.isfinite(xy).all()
                or (count == 2 and np.linalg.norm(xy[0]-xy[1]) < .045)):
            return False
        path = np.tile(q, (65, 1))
        t = np.linspace(0., 1., len(path))
        path[:, 2] -= np.deg2rad(16)*t*t*(3-2*t)
        if not all(map(self.valid, path)) or self.policy._tip_transform(path[-1, :5])[2, 3] < .065:
            return False
        distances = np.array([self.clearance(a, xy) for a in path])
        self.minimum = distances.min(axis=0)
        if not np.all(self.minimum >= [.005, .0008, .008]) or np.any(np.diff(distances[:, 0]) < -1e-6):
            return self._alternate(q,xy,distances[0])
        self.route='elbow'
        self.start, self.path, self.xy = q.copy(), path[::2], xy.copy()
        # Send only bounded targets along the already checked rising arc.
        self.path[:, 2] = np.minimum(self.path[:, 2], self.policy.upper[2])
        return True

    def advance(self, q):
        if self.blocked:
            return q
        gap=self.clearance(q,self.xy)
        cube_ok=gap[2]>=.008
        if self.near and not self.full_clearance:
            if self.retreat_model is None or getattr(self.policy,'live',True):
                self.blocked="unverified_retreat"
                return q
            measured=self.retreat_model(q,self.xy)
            if (not np.isfinite(measured) or measured<max(.002,self.best_gap-.00055)
                    or gap[2]<=0 or gap[0]<.005 or gap[1]<.0008):
                self.blocked="retreat_clearance"
                return q
            self.best_gap=max(measured,self.best_gap)
            # The command index leads the physical robot with transport delay.
            # Use the measured separation for the transition, bounded by a
            # short tracking window. Once full clearance is reached, latch it.
            if cube_ok and measured>=.008:
                self.full_clearance=True
            elif self.index<=self.clear_index+4 and self.index<len(self.path)-1:
                cube_ok=True
            else:
                cube_ok=False
        if (not self.valid(q) or not np.all(gap[:2] >= [.005, .0008]) or not cube_ok
                or np.max(abs(q[:5] - self.path[self.index, :5])) > .035
                or abs(q[5]-self.start[5]) > 1.):
            self.blocked = "fold_tracking_or_clearance"
            return q
        last = self.index == len(self.path)-1
        moving = self.route in ('detour','sim_retreat')
        lag = np.max(abs(q[:5]-self.path[self.index,:5])) if moving else abs(q[2]-self.path[self.index,2])
        if lag > (.006 if last else .007 if moving else .012):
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
