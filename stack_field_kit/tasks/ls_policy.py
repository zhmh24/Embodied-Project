"""Station-bound normalized Lift / Sort. Inputs are camera images and encoders only."""
from dataclasses import dataclass
from pathlib import Path
import sys
import zlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from station241 import arm, require, StationLocator, FrontFrame, COURSE_URDF, top, np, cv2
from ls_session import context
from joint_units import normalized_to_degrees, degrees_to_normalized, SINGLE_LIMITS_DEG
from track1.arm_spec import TARGET_DELTA_LIMIT
from track1.stack_v2 import ConsoleStack
from track1.console_policy import ArmMap
from track1.stack_startup import FoldedStart, meshes, _rz
from track1.scripted_lift import Waypoint
from track1.front_policy import CameraSort
from track1.pickup_feedback import face_axis


@dataclass
class DummyPolicyConfig:
    policy_type: str = 'single_arm'


def scales_for(spans):
    return np.r_[np.asarray(spans[:5])*360/4095/200, 1.]


class Picker(ConsoleStack):
    def __init__(self, cfg, side, task):
        self.fold_side, self.fold_task = side, task
        self.adaptive_station = cfg['station']
        spec = cfg['arms'][side]
        self.live = True  # Identical clearance checks in rehearsal and on site.
        self.station_z = -cfg['tables'][side]*.001
        self.arm = ArmMap(spec)
        self.scale = scales_for(cfg['spans'][side])
        # Work entirely in the active base's local XY frame, with Z=0 at the table.
        self.base_xy = np.asarray(cfg['bases'][side][:2])*.001
        self.R = top.rz(cfg['bases'][side][2])
        front = np.array(cfg['front_from_base'], float)
        front[:, 3] += front[:, :2] @ self.base_xy
        front[:, :3] = front[:, :3] @ self.R
        super().__init__(COURSE_URDF, dict(cfg, front_from_base=front, arms={'right':spec},
                       auto_table=False, cross_view=False), self.scale, SINGLE_LIMITS_DEG)
        self.profile = dict(cfg['jaws'][side])
        # A lighter squeeze can hold the block slightly wider than Stack.
        # Keep the narrow lower bound against empty closure, and require dwell.
        lo,hi=self.profile['band']
        self.profile['band']=(lo,min(hi+.65,self.profile['approach']-3.))
        if task=='sort':
            # Static spacer data and powered widths differ under compliance.
            # Keep a gap from both the closing limit and the fully open target.
            w=self.profile['width']
            self.profile['band']=(max(self.profile['close']+2.,w-(4.3 if side=='left' else 2.)),
                                  min(self.profile['approach']-5.,w+4.6))
        self.fold = FoldedStart(self, COURSE_URDF, self.arm)
        self.locator = StationLocator(self.locator.intrinsics, self.locator.world_to_camera)
        self.pose = top.Pose(self.locator.intrinsics)
        self.pose.pos = self.locator.camera_origin*1000
        self.pose.rot = self.locator.world_to_camera[:, :3]
        self.origins = {side: np.zeros(3)}
        self.centers = {side: np.array([.232, 0.])}
        self.slices = {side: slice(0, 6)}

    def _tip_transform(self, angles):
        pose = super()._tip_transform(angles)
        pose[2, 3] += self.station_z
        return pose

    def _sort_grip(self, q):
        return self._has_grip(q)

    def confirm_loaded(self):
        # Only after six consecutive loaded readings, allow slight further
        # compression under load. Never accept the free closing position.
        if self.fold_task=='sort' and self.fold_side=='left':
            low,high=self.profile['band']
            lower=max(self.profile['close']+1.45,self.profile['width']-5.,
                      self.q[5]-2.25)
            self.profile['band']=(min(low,lower),high)

    def envelopes(self,q):
        # Conservative axis-aligned bounds, including the passive arm.
        transform=np.eye(4)
        transform[:3,:3]=self.R
        transform[:3,3]=np.r_[self.base_xy,self.station_z]
        frames=[transform]
        for frame,a in zip(self.frames,q[:5]):
            frames.append(frames[-1]@frame@_rz(a))
        frames.append(frames[-1]@self.fold.joint@_rz((q[5]-self.arm.offset[5])/self.arm.scale[5]))
        hulls=meshes(COURSE_URDF, True)
        pts=[v@t[:3,:3].T+t[:3,3] for t,v in zip(frames,hulls,strict=True)]
        return np.array([p.min(0) for p in pts]),np.array([p.max(0) for p in pts]),pts

    def local(self, xy):
        return (np.asarray(xy)-self.base_xy) @ self.R[:2, :2]

    def read(self, native):
        require(native.shape == (6,) and np.isfinite(native).all() and
                max(abs(native[:5])) <= 100 and 0 <= native[5] <= 100, 'invalid encoder')
        q = normalized_to_degrees(native, self.scale).astype(float)
        q[:5] = np.deg2rad((q[:5]-self.zero)*self.sign)
        self.record_width(q[5])
        return q

    def encode(self, q):
        d = np.r_[np.rad2deg(q[:5])*self.sign+self.zero, q[5]]
        require(np.all(np.isfinite(d)) and np.all(d >= SINGLE_LIMITS_DEG[:, 0]-.0001)
                and np.all(d <= SINGLE_LIMITS_DEG[:, 1]+.0001), 'command range')
        y = degrees_to_normalized(d, self.scale)
        require(max(abs(y)) <= 100.0001, 'normalized range')
        return np.clip(y, -100, 100)

    def estimate(self, image, color):
        pixels = top.hull(image, color)
        if pixels is not None:
            fit, error = self.pose.locate(pixels+.5)
            if np.isfinite(fit).all() and error < 2.3:
                return fit[:2]*.001, np.deg2rad(fit[2])
        from track1.pickup_feedback import table_pose
        result = table_pose(self, image, color, self.q, initial=True, lift=self.fold_task=='lift')
        return result

    def lifting(self, xy, yaw):
        # Keep the Stack grasp and extend its vertical lift beyond the 50 mm criterion.
        take, lift = self._plan_pickup(xy, yaw)
        if not take:
            return
        ref = self._tip_transform(take[-1].target[:5])
        seed = lift[-1].target[:5]
        cube = ref @ self._grasp_offset(xy, ref)
        for h in (.050, .065, .083):
            # The wrist reaches its pitch limit after the initial vertical lift.
            # Constrain the carried center and uprightness, allow slight tilt.
            seed, err = self._solve_held_position(ref, cube, [*xy, .015+h], seed)
            if err > .014:
                return
            lift.append(Waypoint('lift', np.r_[seed, 0.], 8))
        yield from take
        yield from lift


class DummyPolicy:
    def __init__(self, config):
        self.task = {'single_arm':'lift','dual_arm':'sort'}[config.policy_type]
        self.sides = ['left','right'] if self.task=='sort' else ['right']
        self.phase = 'ready'
        self.done = self.normalized = False
        self.plan = self.scales = None
        self.events = []
        self.tick = 0
        self.issue = None

    def enable_normalized(self):
        self.normalized = True

    def set_normalized_scales(self, scales):
        self.scales = scales

    def setup(self):
        cfg = self.cfg = context['profile']
        require(cfg['station']==arm.REF['station'] and cfg['task']==self.task and
                cfg['domain']==context['domain'] and cfg['session']==context['session'],
                'session or station mismatch')
        require(cfg['domain']=='offline' or cfg.get('verified') is True, 'unverified calibration')
        self.arms = {s:Picker(cfg,s,self.task) for s in self.sides}
        for s, a in self.arms.items():
            for scales in (self.scales, context['scales']):
                if scales is not None:
                    require(np.allclose(scales[s+'_arm'],a.scale,atol=1.e-6), 'wrong scale')
        self.front = self.arms['right']
        self.region = cv2.convexHull(np.array(cfg['region_mm'],'f'))
        self.colors = ['red'] if self.task=='lift' else ['red','green']
        self.last_image = None
        self.cache = {}
        self.command = {}
        self.plan = self.sequence()

    def see(self, c, color):
        key = (c.fold_side,color)
        if key not in self.cache:
            item = c.estimate(self.rgb, color)
            if item is not None:
                xy, yaw = item
                world = c.R[:2,:2]@xy + c.base_xy
                if (not np.isfinite([*world, yaw]).all() or
                        cv2.pointPolygonTest(self.region, tuple(world*1000), False)<0):
                    item = None
            self.cache[key] = item
        return self.cache[key]

    def prepare(self):
        views = [self.see(self.front,k) for k in self.colors]
        if any(v is None for v in views):
            return False
        world = np.array([v[0] for v in views])
        if len(world)==2 and np.linalg.norm(world[0]-world[1]) < .045:
            return False
        self.to_open = []
        for side,c in self.arms.items():
            q = c.q
            require(c.fold.valid(q), side+'_start_limit')
            xy = c.local(world)
            gap = c.fold.clearance(q,xy)
            require(np.all(gap >= [.005,.0008,.003]),side+'_initial_clearance')
            # Lift and Sort have different folded homes. Pitch can sweep the
            # shoulder during a direct approach even when the tip is at 44 mm.
            if c._tip_transform(q[:5])[2,3] <= .065:
                probe = FoldedStart(c,COURSE_URDF,c.arm)
                self.oriented(c,probe,views,xy)
                require(probe.plan(q,xy),side+'_fold_path')
                self.to_open.append(side)
        if 'expected' in context:
            require(np.max(np.linalg.norm(world*1000-context['expected'],axis=1))<5.,
                    'scene changed since Check')
        self.world = world
        self.initial_views=views
        context['checked'] = (world*1000).round(2).tolist()
        return True

    def partial_red(self,c,prior):
        # Do not recenter a block on the centroid of a truncated mask.
        # Require the visible pixels to stay inside the pre-unfold projection
        # and retain edge support in two non-parallel directions.
        xy,yaw=prior
        pixels=c.locator._colored_pixels(self.rgb,'red')
        if pixels is None or len(pixels)<350:
            return False
        uv=c.pose.project(top.cube([*np.multiply(xy,1000.),np.rad2deg(yaw)]))
        hull=cv2.convexHull(uv.astype('f'))
        size=cv2.contourArea(hull)
        if not .40*size<=len(pixels)<=1.12*size:
            return False
        support=top.support(uv)
        dist=pixels@top.DIRECTIONS-support
        if np.mean(dist.max(1)>2.)>.025:
            return False
        matched=np.flatnonzero(abs(dist.max(0))<2.)
        return len(matched)>=9 and any(6<=abs(i-k)<=10 for i in matched for k in matched)

    def oriented(self,c,probe,views,xy):
        # Use the existing conservative oriented support bound only on clear
        # single-block views. A second exposure must agree before movement.
        if self.task!='lift':
            return
        from live241 import support_model, check_arc
        pixels=top.hull(self.rgb,'red')
        if pixels is None:
            return
        fit,rms=c.pose.locate(pixels+.5)
        if rms>1.25 or np.linalg.norm(fit[:2]-xy[0]*1000)>1.:
            return
        model=support_model(c,xy,[fit[2]],[7.],[.5])
        if probe is c.fold:
            prior=getattr(c,'first_model',None)
            if prior:
                check_arc(probe,lambda q,centers,arc:min(prior(q,centers,arc),model(q,centers,arc)))
        else:
            c.first_model=model
            check_arc(probe,model)

    def sequence(self):
        for attempt in range(10):
            if self.prepare():
                break
            self.phase='reacquire'
            yield
        else:
            raise ValueError('target_not_confirmed')
        for side in self.to_open:
            c=self.arms[side]
            stable=0
            last=None
            for i in range(40):
                views = [self.see(self.front,k) for k in self.colors]
                if self.last_image!=last and all(v is not None for v in views):
                    now=np.array([v[0] for v in views])
                    stable=stable+1 if np.linalg.norm(now-self.world,axis=1).max()<.003 else 0
                    last=self.last_image
                if stable>=3:
                    break
                self.phase='confirm'
                yield
            require(stable>=3,side+'_unstable_views')
            self.oriented(c,c.fold,views,c.local(now))
            require(c.fold.plan(c.q,c.local(now)),side+'_unverified_path')
            self.events.append([side,c.fold.route])
            self.phase=side+'_unfold'
            while True:
                target=c.fold.advance(c.q)
                require(not c.fold.blocked, c.fold.blocked)
                if target is None:
                    break
                self.command[side]=target
                yield
        for side in reversed(self.sides):
            c=self.arms[side]
            color='red' if side=='right' else 'green'
            partial=False
            frames=set()
            for i in range(14):
                pose=self.see(c,color)
                if pose is not None:
                    break
                if (self.task=='lift' and side in self.to_open
                        and self.partial_red(c,self.initial_views[0])):
                    frames.add(self.last_image)
                    if len(frames)>=2:
                        pose=self.initial_views[0]
                        partial=True
                        self.events.append([side,'partial_recheck'])
                        break
                else:
                    frames.clear()
                self.phase='reacquire'
                yield
            require(pose is not None,side+'_missing_cube')
            xy,yaw=pose
            start=c.q.copy()
            def observe():
                return {'state':{'arm':c.q},'image':{'front':self.rgb}}
            def pickup():
                if self.task=='lift':
                    return c.lifting(xy,yaw)
                return CameraSort._phases(c,observe,color,side,xy,axis=face_axis(xy,yaw))
            path=pickup()
            approach=next(path,None)
            require(approach is not None,side+'_reach')
            yield from self.move(side,approach)
            seen=self.see(c,color)
            if self.task=='lift' and 'wrist' in self.images:
                reading={'state':{'right_arm':c.q},'image':{'front':self.rgb,
                    'wrist':c.rectify['wrist'](self.images['wrist'])}}
                fix=c._pickup_center(reading,xy,yaw)
                if fix is not None and np.linalg.norm(fix-xy)<.004 and (
                        seen is None or np.linalg.norm(fix-seen[0])<.002):
                    seen=(fix,yaw)
            if partial:
                require((seen is not None and np.linalg.norm(seen[0]-xy)<.003)
                        or self.partial_red(c,pose),'unconfirmed_after_occlusion')
            if seen is not None:
                delta=np.linalg.norm(seen[0]-xy)
                require(delta<.007,side+'_moved')
                if delta>.0015:
                    xy=seen[0]
                    path=pickup()
                    retry=next(path,None)
                    require(retry is not None,side+'_replan')
                    yield from self.move(side,retry)
                    self.events.append([side,'corrected',float(delta*1000)])
            last=None
            for wp in path:
                if wp.phase in ('lift','release','carry','lower'):
                    require(c._has_grip(c.q),side+'_grip')
                if wp.phase=='retreat':
                    require(c.q[5]>(c.profile['band'][1]+c.profile['approach'])/2,side+'_release')
                    ref=c._tip_transform(c.q[:5])
                    ref[:2,3] += .003*ref[:2,0]
                    clear,err=c._vertical_target(ref,.006,c.q[:5])
                    require(err<.002,side+'_clearance')
                    yield from self.move(side,Waypoint('clear',np.r_[clear,.65],10))
                yield from self.move(side,wp)
                last=wp.phase
            require(last==('lift' if self.task=='lift' else 'retreat'),side+'_incomplete_'+str(last))
            if self.task=='sort':
                yield from self.move(side,Waypoint('park',np.r_[start[:5],.65],70))
                require(max(abs(c.q[:5]-start[:5]))<.12,side+'_park')
            else:
                require(c._has_grip(c.q),'hold_unconfirmed')
        self.phase='hold'
        self.done=True

    def move(self,side,wp):
        c=self.arms[side]
        self.phase=side+'_'+wp.phase
        target=wp.target.copy()
        target[5]=c.profile['close' if target[5]==0 else 'approach']
        cmd=self.command[side]
        limit=np.r_[TARGET_DELTA_LIMIT[:5],1.5]
        count=max(wp.steps+int(wp.phase=='close')*9,int(np.ceil(max(abs(target-cmd)/limit)))+5)
        for _ in range(count):
            cmd+=np.clip(target-cmd,-limit,limit)
            yield
        if wp.phase=='close':
            self.events.append([side,'closed',round(c.q[5],3)])
            require(c._has_grip(c.q),side+'_grip')
            c.confirm_loaded()

    def check_pair(self,positions):
        low,high,left=self.arms['left'].envelopes(positions['left'])
        a,b,right=self.arms['right'].envelopes(positions['right'])
        gap=np.maximum(a-high[:,None,:],low[:,None,:]-b)
        for i,k in np.argwhere(np.max(gap,axis=2)<=.008):
            # Overlapping AABBs need not indicate contact. Only accept a
            # separating projection with the same required 8 mm margin.
            u,v=left[i],right[k]
            diff=u.mean(0)-v.mean(0)
            for _ in range(16):
                length=np.linalg.norm(diff)
                require(length>.008,'arm_clearance')
                axis=diff/length
                support=u[(u@axis).argmin()]-v[(v@axis).argmax()]
                if support@axis>.008:
                    break
                step=support-diff
                diff+=step*np.clip(-(step@diff)/max(step@step,1.e-16),0,1)
            else:
                raise ValueError('arm_clearance')

    def get_action(self, inputs):
        require(self.normalized and context.get('task')==self.task and
                inputs['prompt'].strip().lower()==('lift the cube' if self.task=='lift' else 'sort the cubes by color'),
                'use the station launcher and correct task')
        raw=np.concatenate([inputs['state'][s+'_arm'] for s in self.sides])
        if context.get('capture'):
            return raw
        if self.plan is None:
            self.setup()
        if self.issue or self.done:
            return self.last.copy()
        self.images=inputs['images']
        for side,c in self.arms.items():
            c.q=c.read(inputs['state'][side+'_arm'])
            if side not in self.command:
                self.command[side]=c.q.copy()
        try:
            look=self.phase in ('ready','confirm','reacquire') or not hasattr(self,'rgb')
            if look or self.tick%3==0:
                front=self.images['front']
                require(front.shape==(480,640,3) and front.dtype==np.uint8,'image_format')
                self.last_image=zlib.crc32(np.ascontiguousarray(front))
                self.rgb=self.front.rectify['front'](front).view(FrontFrame)
                self.cache.clear()
            if self.task=='sort':
                self.check_pair({s:c.q for s,c in self.arms.items()})
            next(self.plan,None)
            if self.task=='sort':
                self.check_pair(self.command)
            self.last=np.concatenate([c.encode(self.command[s]) for s,c in self.arms.items()])
        except ValueError as error:
            self.issue=str(error)
            context['issue']=self.issue
            if not hasattr(self,'last'):
                self.last=raw.copy()
            print('Hold',self.phase,self.issue,flush=True)
        self.tick+=1
        return self.last.copy()
