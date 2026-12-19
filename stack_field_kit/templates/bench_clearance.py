"""Geometry for the lab Lift and Sort controllers. Coordinates in metres, jaw in percent."""
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from field_units import SINGLE_LIMITS_DEG
from motion_feedback import log_joint_limit
from first_run import station_prior
from station241 import arm as station
from bridge241 import atomic
from track1.arm_spec import COURSE_URDF, TARGET_DELTA_LIMIT
from track1.console_policy import ArmMap
from track1.kinematics import UrdfKinematics
from track1.stack_startup import FoldedStart, link_hulls, segment_samples, _rz
from track1.stack_v2 import calibrated_limits

LIMIT = np.r_[TARGET_DELTA_LIMIT[:5], 1.5]
GAPS = dict(table=.005, shoulder=.0008, block=.008, other_arm=.008)
MINIMUM = np.array(list(GAPS.values()))


def park_step(q,goal):
    # Finish the shoulder and elbow together, without exceeding any axis limit.
    return (goal-q)/max(1,int(np.ceil(np.max(abs(goal-q)/LIMIT)-1e-10)))


def report(gaps, dual):
    return {key:round(float(1000*gap),3) for key,gap in zip(GAPS,gaps,strict=True)
            if key!='other_arm' or dual}


class JointLimit(ValueError):
    def __init__(self,side,q):
        self.side,self.q = side,q.copy()
        super().__init__('Joint outside planner limits')


class Obstruction(ValueError):
    def __init__(self, name, gap):
        self.name = name
        self.mm = round(1000*gap, 3) if np.isfinite(gap) else None
        super().__init__(f'{name} clearance {self.mm} mm, need {1000*GAPS[name]:g} mm')


def separation(a, b):
    """Smallest lower bound over every pair of link boxes, in a shared frame."""
    lo, hi = a
    other_lo, other_hi = b
    gap = np.maximum(lo[:,None]-other_hi, other_lo-hi[:,None])
    return np.min(np.linalg.norm(np.maximum(gap,0.), axis=2))


class Geometry:
    def __init__(self, p, side, prior):
        self.side = side
        a = self.arm = p.arms[side]
        self.origin = a.origins[side]
        spec = p.cfg.get('arms', {}).get(side)
        source = 'provided' if spec else 'nominal_v2'
        if not spec and side == 'right' and np.allclose(p.scales[side], station.SCALE, atol=1e-6, rtol=0):
            spec = prior['arms'][side]
            source = 'station_estimate'
            if 'right_jaw' not in p.cfg:
                close, opened = prior['jaw']['targets']
                width = prior['jaw']['held_width_pct']
                a.profile = dict(close=close, band=(width-3,width+3), opened=opened)
        bounds = UrdfKinematics(COURSE_URDF).limits[:5]
        a.zero,a.sign,a.lower,a.upper = calibrated_limits(
            {'arms':{'right':spec or {}}}, p.scales[side], SINGLE_LIMITS_DEG, bounds)
        a.station_z = 0.  # Same table plane as the Lift/Sort planner.
        self.nominal = not spec or 'gripper_rad' not in spec
        if self.nominal:
            # Same piecewise proxy as worklog/robust/run.py.
            left = side=='left'
            close, held, opened = (14.3,28.,40.) if left else (21.6,31.,46.)
            angle = .30 if left else .28 if p.dual else .32
            self.percent = [close,held,opened,opened+.4*(opened-held)/(.6-angle)]
            self.angles = [0.,angle,.6,1.]
            mapper = SimpleNamespace(offset=np.zeros(6),scale=np.ones(6))
        else:
            mapper = ArmMap(spec)
        self.fold = FoldedStart(a,COURSE_URDF,mapper)
        p.trace.log('clearance_model',side=side,source=source,zero=a.zero,sign=a.sign,
                    jaw=a.profile,nominal_jaw=self.nominal,minimum_m=GAPS)
        if p.dual:
            base, upper, lower, wrist = link_hulls(Path(COURSE_URDF).resolve(), (
                'base_link','upper_arm_link','lower_arm_link','wrist_link'))
            self.vertices = (base,self.fold.shoulder,upper,lower,wrist,self.fold.fixed,self.fold.moving)

    def pose(self,q):
        if not self.nominal:
            return q
        q = q.copy()
        q[5] = np.interp(q[5],self.percent,self.angles)
        return q

    def boxes(self,q):
        m = np.eye(4)
        m[:3,3] = self.origin
        matrices = [m]
        for frame, angle in zip(self.arm.frames,q[:5],strict=True):
            m = m @ frame @ _rz(angle)
            matrices.append(m)
        jaw = (q[5]-self.fold.arm.offset[5])/self.fold.arm.scale[5]
        matrices.append(m @ self.fold.joint @ _rz(jaw))
        lo,hi = [],[]
        for vertices,t in zip(self.vertices,matrices,strict=True):
            v = vertices @ t[:3,:3].T + t[:3,3]
            lo.append(v.min(0))
            hi.append(v.max(0))
        return np.array(lo),np.array(hi)

    def check(self,q,centers,idle):
        if not np.isfinite(q).all():
            raise ValueError('Nonfinite joint segment')
        if np.any(q[:5]<self.arm.lower-1e-6) or np.any(q[:5]>self.arm.upper+1e-6):
            raise JointLimit(self.side,q)
        pose = self.pose(q)
        gaps = self.fold.clearance(pose,centers)
        if not len(centers):
            gaps[2] = 1.  # No non-contact block in this phase.
        cross = 1. if idle is None else separation(self.boxes(pose),idle)
        values = np.append(gaps,cross)
        for i in np.flatnonzero(~np.isfinite(values) | (values < MINIMUM)):
            raise Obstruction(tuple(GAPS)[i],values[i])
        return values


class MotionGuard:
    def __init__(self,p):
        self.p = p
        prior = station_prior()
        self.geometry = {s:Geometry(p,s,prior) for s in p.sides}
        self.centers = {}
        self.blocked = None
        self.checked = None

    def stop(self,reason,phase,prefix=''):
        if isinstance(reason,JointLimit):
            s = reason.side
            source = 'measured' if np.array_equal(reason.q,self.p.q[s]) else 'planned'
            log_joint_limit(self.p.trace,s,phase,source,self.p.arms[s],reason.q,tolerance=1e-6)
        self.blocked = f'{self.p.side} {phase}: {prefix}{reason}'
        self.p.trace.log('no_clear_path',side=self.p.side,phase=phase,message=self.blocked)
        raise ValueError(self.blocked)

    def obstacles(self,side,phase):
        # The selected cube is a contact object only during the manipulation.
        include = phase in ('approach','unfold','prepark','park')
        xy = [v for s,v in self.centers.items() if s!=side or include]
        return np.asarray(xy).reshape(-1,2)-self.geometry[side].origin[:2]

    def idle_boxes(self,commands):
        p = self.p
        if not p.dual:
            return None
        side = 'right' if p.side=='left' else 'left'
        g = self.geometry[side]
        q,end = p.q[side],commands[side]
        boxes = g.boxes(g.pose(q))
        if np.allclose(q,end,atol=1e-6,rtol=0):
            return boxes
        # Independent follower timing. Bound all sampled idle positions together.
        samples = [boxes]
        g.check(q,self.obstacles(side,'park'),None)
        for point in segment_samples(q,end):
            g.check(point,self.obstacles(side,'park'),None)
            samples.append(g.boxes(g.pose(point)))
        return np.min([a for a,b in samples],0),np.max([b for a,b in samples],0)

    def sweep(self,side,start,goals,centers,idle,park=False):
        """Reproduce V2 approach clipping or synchronized parking, including jaw travel."""
        g = self.geometry[side]
        q = start.copy()
        minimum = g.check(q,centers,idle)
        for goal in goals:
            for _ in range(int(np.ceil(np.max(abs(goal-q)/LIMIT)))):
                end = q+(park_step(q,goal) if park else np.clip(goal-q,-LIMIT,LIMIT))
                for point in segment_samples(q,end):
                    minimum = np.minimum(minimum,g.check(point,centers,idle))
                q = end
        return minimum

    def route(self,wp):
        p,side,phase = self.p,self.p.side,wp.phase
        if p.dual and 'left' not in self.centers:
            loc = p.arms[side].locator
            xy = loc.locate(p.rgb,'green',allow_hidden_top=False)
            if xy is None:
                xy = p.retry_center(loc,p.rgb,'green')
            if xy is None or not np.isfinite(xy).all():
                self.stop('Missing green obstacle position',phase)
            self.centers['left'] = xy
        if phase=='park':
            self.centers[side] = p.arms[side].centers[side].copy()
        start = p.command[side]
        goal = np.r_[wp.target[:5],p._jaw_target(wp)]
        centers = self.obstacles(side,phase)
        try:
            idle = self.idle_boxes(p.command)
        except ValueError as exc:
            self.stop(exc,phase,prefix='idle arm: ')
        try:
            self.geometry[side].check(p.q[side],centers,idle)
            self.geometry[side].check(goal,centers,idle)
        except ValueError as exc:
            self.reject(exc,phase,idle)
        failures = []
        for degrees in (0,16,14,12,18,20,15,17,13,19):
            stage = (start if phase=='approach' else goal).copy()
            stage[2] -= np.deg2rad(degrees)
            try:
                gaps = self.sweep(side,start,[stage,goal] if degrees else [goal],centers,idle,phase=='park')
            except ValueError as exc:
                failures.append(dict(degrees=degrees,reason=str(exc)))
                continue
            p.trace.log('clearance_route',side=side,phase=phase,elbow_deg=degrees,
                        minimum_mm=report(gaps,p.dual),rejected=failures)
            return stage if degrees else None
        p.trace.log('clearance_rejected',phase=phase,side=side,attempts=failures)
        closest = next((r for r in failures if 'block clearance' in r['reason']),failures[-1])
        self.reject('No clear route. '+closest['reason'],phase,idle)

    def reject(self,exc,phase,idle):
        p = self.p
        if phase=='approach' and p.trace.operation=='check' and 'block clearance' in str(exc):
            try:
                if self.suggest(idle):
                    exc = f'{exc}. See last_check.png for suggested placement and repeat Check.'
            except Exception as error:
                p.trace.log('placement_hint_error',error=str(error))
        self.stop(exc,phase)

    def suggest(self,idle):
        p = self.p
        layouts = ([[230,140],[230,218]],[[245,130],[245,228]]) if p.dual else ([[215,52]],[[245,44]])
        for layout in layouts:
            centers = np.asarray(layout)/1000
            arm = p.arms['right']
            wp = next(p._path_for_hint(arm,centers[0]),None)
            if wp is None:
                continue
            start = p.q['right']
            stage = start.copy()
            stage[2] -= np.deg2rad(16)
            goal = np.r_[wp.target[:5],arm.profile['opened']]
            try:
                gaps = self.sweep('right',start,[stage,goal],centers,idle)
            except ValueError:
                continue
            loc = arm.locator
            points = np.c_[centers,np.full(len(centers),.015)]
            uvz = (points@loc.world_to_camera[:3,:3].T+loc.world_to_camera[:3,3])@loc.intrinsics.T
            pixels = np.rint(uvz[:,:2]/uvz[:,2:]).astype(int)
            if np.any(uvz[:,2]<=0) or np.any(pixels<24) or np.any(pixels>=[616,456]):
                continue
            info = dict(suggested_mm=layout,order=['red','green'][:len(layout)],
                        minimum_mm=report(gaps,p.dual),scope='right approach only, repeat Check')
            p.trace.log('placement_hint',**info)
            image = cv2.cvtColor(p.rgb,cv2.COLOR_RGB2BGR)
            for label,xy,color in zip('RG',pixels,[(40,40,255),(40,240,50)]):
                cv2.drawMarker(image,tuple(xy),color,cv2.MARKER_CROSS,20,2)
                cv2.putText(image,label,tuple(xy+[7,-7]),0,.55,color,2)
            cv2.putText(image,'Suggested only - repeat Check',(10,22),0,.55,(255,255,255),2)
            cv2.imencode('.png',image)[1].tofile(p.trace.root/'last_check.png')
            atomic(p.trace.root/'last_check.json',dict(attempt=p.trace.id,placement_hint=info))
            return True

    def check_command(self,commands):
        p = self.p
        phase = p.phase.split('_',1)[-1]
        side = p.side
        centers = self.obstacles(side,phase)
        # Reuse only an identical measured segment, including both arms and obstacles.
        key = (p.phase, centers.tobytes(), *(x[s].tobytes() for x in (p.q,commands) for s in p.sides))
        if key==self.checked:
            return
        try:
            idle = self.idle_boxes(commands)
            g = self.geometry[side]
            g.check(p.q[side],centers,idle)
            for point in segment_samples(p.q[side],commands[side]):
                g.check(point,centers,idle)
            self.checked = key
        except ValueError as exc:
            self.stop(exc,phase)

    def check_limited(self,targets):
        p = self.p
        limited = {}
        for s,target in zip(p.sides,targets,strict=True):
            native = target*p.scales[s]
            limited[s] = np.r_[p._model_angles(s,native[:5]),native[5]]
        if any(not np.allclose(limited[s],p.command[s],atol=1e-6,rtol=0) for s in p.sides):
            self.check_command(limited)
