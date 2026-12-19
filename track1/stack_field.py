"""Opt-in field observation handling for the right-arm V2 Stack policy."""
import zlib
import os

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

from track1.stack_selfcal import SelfCalStack
from track1.stack_v2 import ConsoleLocator
from track1.table_alignment import align_table


class FrontFrame(np.ndarray):
    """Only a rectified front frame may use the warm-light fallback."""


def component(mask):
    n, labels, boxes, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'))
    if n < 2 or boxes[1:, 4].max() < 35:
        return None
    return labels == 1 + np.argmax(boxes[1:, 4])


def exposure_mask(rgb, color):
    """Require agreement of two exposure adjustments on the same front frame."""
    if os.getenv("TRACK1_RESCUE") != "1":
        return None
    channel = {"red": 0, "green": 1}[color]
    main = rgb[:, :, channel].astype(np.int16)
    other = np.max(np.delete(rgb, channel, axis=2), axis=2).astype(np.int16)
    masks = []
    for gain in (1.6, 2.0):
        mask = component((main >= 38) & (gain*main > 72) &
                         (main > 1.45*other) & (gain*(main-other) > 40))
        if mask is None or not 100 <= mask.sum() <= 3500:
            return None
        masks.append(mask)
    a, b = masks
    if (a & b).sum() < .90*(a | b).sum():
        return None
    return a & b


class FieldLocator(ConsoleLocator):
    @classmethod
    def _colored_pixels(cls, rgb, color):
        if not isinstance(rgb, FrontFrame):
            return super()._colored_pixels(rgb, color)
        r,g,b=np.asarray(rgb,dtype=np.int16).transpose(2,0,1)
        if color=='red':
            diff=r-np.maximum(g,b)
            seed=(r>68)&(diff>48)&(r>1.24*np.maximum(g,b))
            weak=(r>60)&(diff>37)
        elif color=='green':
            # In warm light the top can be yellow-green. Require contrast
            # against blue first. Only extend to a connected dark side.
            seed=(g>60)&(g-b>30)&(g-r>=-10)
            weak=((g>40)&(g-r>=-8)&(g-b>=7)&(g<140)) | ((g-b>=22)&(g-r>=-15)&(g>60))
        else:
            raise ValueError(color)
        mask=component(seed)
        if mask is None:
            mask = exposure_mask(rgb, color)
        if mask is None:
            return None
        # Never infer new edges from a white printed character.
        for _ in range(3):
            mask |= weak & (cv2.dilate(mask.astype('uint8'),np.ones((3,3),np.uint8))!=0)
        y,x=np.where(binary_fill_holes(mask))
        return np.c_[x+.5,y+.5]


def jaw_key(motor):
    keys=('range_min','range_max','homing_offset')
    if not isinstance(motor,dict) or any(type(motor.get(k)) is not int for k in keys):
        raise ValueError("Missing right gripper encoder calibration")
    a,b,h=[motor[k] for k in keys]
    if not 0 <= a < b <= 4095 or not -4095 <= h <= 4095:
        raise ValueError("Bad gripper limits")
    return [a,b,h]


def jaw_profile(empty, held, closing, opening):
    """Use independent stable per-trial medians, not hundreds of correlated frames."""
    empty=np.asarray(empty,dtype=float)
    held=np.asarray(held,dtype=float)
    if (empty.ndim!=1 or held.ndim!=1 or min(len(empty),len(held))<2
            or not np.isfinite(np.r_[empty,held,closing,opening]).all()
            or np.ptp(held)>2 or np.ptp(empty)>4):
        raise ValueError("Need at least two independent consistent empty and loaded examples")
    mid=float(np.median(held))
    # Keep the same narrow acceptance width as the existing Stack estimator.
    if not (0<=empty.min() and empty.max()+5<mid and 0<=closing<mid-5
            and mid+5<opening<=100):
        raise ValueError("Empty and loaded samples or targets not separated")
    return dict(width=mid,band=[mid-1.05,mid+1.05],close=float(closing),
                approach=float(opening),release=float(opening),settle_steps=9)


class PhaseFrames:
    """Fallback when the V2 callback contains RGB but no capture timestamps.

    A changed image is a necessary freshness signal, not a guarantee of low latency.
    Wait only at vision checkpoints. A timeout stops the plan without opening.
    """
    CHECKS={'approach','descend','field_survey','rescan','rescan_descend','pickup_clear',
            'calibrate','close','lift','carry','align_above','settle'}

    def __init__(self):
        self.last={}
        self.invalid=set()
        self.age={'front':0,'wrist':0}
        self.waits=0
        self.previous=None
        self.settled=0

    def update(self, images, q):
        for k in self.age:
            sig=zlib.crc32(np.ascontiguousarray(images[k]))
            if self.last.get(k)!=sig:
                self.invalid.discard(k)
                if np.ptp(images[k][::8,::8],axis=(0,1)).max()<12:
                    self.invalid.add(k)
            self.age[k]=self.age[k]+1 if self.last.get(k)==sig else 0
            self.last[k]=sig
        if self.previous is None or np.max(abs(q[:5]-self.previous))>.004:
            self.settled=0
        else:
            self.settled+=1
        self.previous=q[:5].copy()

    def gate(self, phase):
        if phase not in self.CHECKS:
            self.waits=0
            return 'ok'
        # Allow unequal rates. A view must have refreshed after a stationary
        # sample. Simultaneous changes of both cameras are not required.
        if not self.invalid and self.settled>=2 and max(self.age.values())<min(4,self.settled):
            self.waits=0
            return 'ok'
        self.waits+=1
        if self.waits>9:
            return 'stop'
        return 'wait'


class FieldStack(SelfCalStack):
    def __init__(self, urdf, calibration, scale, limits):
        super().__init__(urdf,calibration,scale,limits)
        self.intent = os.getenv("TRACK1_INTENT") == "1"
        self.grasp_first = self.intent or os.getenv("TRACK1_GRASP_FIRST") == "1"
        opts=calibration['stack_field']
        flags={'color','fresh_frames','high_support_check','high_rescan','prefer_survey'}
        if (not isinstance(opts,dict) or not opts or set(opts)-flags-{'jaw_key'}
                or any(type(opts[k]) is not bool for k in flags if k in opts)):
            raise ValueError("Invalid stack_field options")
        if 'jaw_key' in opts:
            key=opts['jaw_key']
            if (not isinstance(key,list) or len(key)!=3 or 'jaw_profile' not in calibration
                    or jaw_key(dict(zip(('range_min','range_max','homing_offset'),key)))!=key):
                raise ValueError("A field jaw key needs a calibrated jaw profile")
        if calibration.get('recorded_view') is not None or not calibration.get('auto_table'):
            raise ValueError("Use a station profile with auto_table, without a recording preset")
        if np.any(calibration.get('correction_mm',[0,0])):
            raise ValueError("Fixed offsets cannot be combined with the field profile")
        if opts.get('color'):
            self.locator=FieldLocator(self.locator.intrinsics,self.locator.world_to_camera)
            rectify=self.rectify['front']
            self.rectify['front']=lambda rgb:rectify(rgb).view(FrontFrame)
        self.frame_gate=PhaseFrames() if opts.get('fresh_frames') else None
        self.high_support_check=opts.get('high_support_check',False)
        self.high_rescan=opts.get('high_rescan',False)
        self.prefer_survey=opts.get('prefer_survey',False)
        if self.prefer_survey and not (self.high_rescan and self.high_support_check):
            raise ValueError("Survey priority needs both observation strategies")
        if (self.high_support_check or self.high_rescan) and self.frame_gate is None:
            raise ValueError("High support verification requires new observations")
        if calibration.get('domain') in ('measured', 'live_estimate'):
            if self.high_support_check or self.high_rescan:
                raise ValueError("High observation motions are for simulator evaluation only")
            if self.frame_gate is None or 'jaw_key' not in opts:
                raise ValueError("Field mode requires a per-device jaw and frame checks")

    def _pan_target(self,obs,partial_green=False):
        from track1.stack_tracking import palm_center
        q=obs['state']['right_arm']
        pose=self._tip_transform(q[:5])
        if (q[5]<self.release_minimum or pose[2,3]<.095 or abs(q[0])>.20
                or np.linalg.norm(pose[:2,3])<.22):
            return
        rgb=obs['image']['front']
        red=self.locator._colored_pixels(rgb,'red')
        green=self.locator._colored_pixels(rgb,'green')
        if red is None or green is None:
            return
        if partial_green:
            # A confident red fit and a low-IoU support by the palm already
            # identify which object is occluded. Do not guess from box area.
            small=green
            if len(small)<60:
                return
        else:
            small,large=sorted([red,green],key=len)
            if not 60<=len(small)<.75*len(large):
                return
        def projection(t):
            xyz=np.stack([t[:3,3],palm_center(t)])
            return self.locator._project(xyz,self.locator.intrinsics,self.locator.world_to_camera)
        if np.min(np.linalg.norm(projection(pose)-small.mean(0),axis=1))>48:
            return
        def distance(t):
            return min(np.linalg.norm(projection(t)-px.mean(0),axis=1).min() for px in (red,green))
        choices=[]
        for delta in [-.38,.38]:
            target=q[:5].copy()
            target[0]+=delta
            if np.any(target<self.lower) or np.any(target>self.upper):
                continue
            arc=[self._tip_transform(z) for z in np.linspace(q[:5],target,12)]
            if min(x[2,3] for x in arc)>.09 and distance(arc[-1])>60:
                choices.append((distance(arc[-1]),target))
        if not choices:
            return
        return max(choices,key=lambda v:v[0])[1]

    def _stack_phases(self,observe):
        from track1.scripted_lift import Waypoint
        self._planned_survey=None
        yield from super()._stack_phases(observe)
        # No retry after ANY movement. Remain open and high throughout.
        if not self.high_rescan or self.phase!='ready' or self.pickup_xy is not None:
            return
        q1=self._planned_survey
        if q1 is None:
            q1=self._pan_target(observe())
        if q1 is None:
            return
        self._log('field_survey')
        yield Waypoint('field_survey',np.r_[q1,.60],28)
        read=observe()
        state=read['state']['right_arm']
        if np.max(abs(state[:5]-q1))>.04 or state[5]<self.release_minimum:
            return
        self.locator,_=align_table(self.locator,read['image']['front'])
        yield from super()._stack_phases(observe)

    def _can_observe_support(self,reading,red,green,quality):
        if (green is None or quality<.37 or np.linalg.norm(green-red)<.055
                or not .15<=green[0]<=.314 or abs(green[1])>.083):
            return False
        from track1.stack_tracking import palm_center
        tip=self._tip_transform(reading['state']['right_arm'][:5])
        if tip[2,3]<=.075 or np.linalg.norm(palm_center(tip)[:2]-green)>=.105:
            return False
        if self.prefer_survey and self.phase=='ready':
            self._planned_survey=self._pan_target(reading,partial_green=True)
            if self._planned_survey is not None:
                return False
        return True

    def _clear_approach(self,reading,wp):
        from track1.arm_spec import TARGET_DELTA_LIMIT
        if wp.phase!='approach' or wp.target[5]!=.60:
            return False
        q=reading['state']['right_arm'][:5]
        # Follow the same per-axis slew, rather than just checking endpoints.
        for step in range(wp.steps+1):
            cap=step*TARGET_DELTA_LIMIT[:5]
            if self._tip_transform(q+np.clip(wp.target[:5]-q,-cap,cap))[2,3]<.065:
                return False
        self._log('check_support_from_approach')
        return True

    def _recheck_support(self,reading,red,yaw,prior):
        q=reading['state']['right_arm']
        if q[5]<self.release_minimum or self._tip_transform(q[:5])[2,3]<.065:
            return None
        green,quality=self._green_pose(reading['image']['front'])
        seen=self._pickup_center(reading,red,yaw)
        if (green is None or quality<.90 or np.linalg.norm(green-prior)>.020
                or np.linalg.norm(green-red)<.045 or seen is None
                or np.linalg.norm(seen-red)>.003):
            self._log('support_unresolved')
            return None
        self._log('support_reobserved',quality=float(quality))
        return green,quality

    def _green_pose(self,image):
        xy,quality=super()._green_pose(image)
        if xy is None or quality>=.80 or not isinstance(self.locator,FieldLocator):
            return xy,quality
        # A single yaw initialization can align the wrong face. Compare
        # the original and eroded contour, then score on the untouched mask.
        from track1.real_front import silhouette_pose
        from track1.stack_tracking import silhouette_overlap
        def fit(inset):
            return silhouette_pose(self.locator,image,xy,color='green',
                                   mask=FieldLocator,inset=inset)
        a=fit(0)
        if a is not None:
            b=fit(1)
            if (b is not None and np.linalg.norm(a[0]-b[0])<=.001
                    and abs((a[1]-b[1]+np.pi/4)%(np.pi/2)-np.pi/4)<=.05):
                score=silhouette_overlap(self.locator,image,'green',*a)
                if score>=.80:
                    return a[0],score
        return xy,quality

    def align_front(self,cfg,rgb,task):
        # A single table is symmetric. Large changes require a new station
        # proposal, never silently change base or orientation at runtime.
        if task!='stack':
            raise ValueError("Stack field profile selected for another task")
        im=self.rectify['front'](rgb)
        try:
            self.locator,report=align_table(self.locator,im)
        except ValueError:
            from track1.field_table import propose
            estimate,diag=propose(rgb,cfg)
            old=self.locator.world_to_camera
            new=np.array(estimate['front_from_base'])
            grid=np.array([[x,y,1.] for x in (.15,.314) for y in (-.083,.092,.266)])
            shifted=np.linalg.solve(old[:,[0,1,3]],new[:,[0,1,3]]@grid.T).T
            mm=1000*np.linalg.norm(shifted[:,:2]/shifted[:,2:]-grid[:,:2],axis=1).max()
            if (not np.isfinite(mm) or mm>25 or np.trace(new[:,:3]@old[:,:3].T)<1+2*np.cos(np.deg2rad(6))):
                raise ValueError("Camera moved beyond local correction. Refit the station profile.")
            revised=type(self.locator)(self.locator.intrinsics,new)
            self.locator,report=align_table(revised,im)
            self._log('reacquire_table',mm=float(mm),evidence=diag)
        self._log('station_table',**report)
        return report
