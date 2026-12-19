"""Course submission entry. Start through field.py console to bind a station."""
import numpy as np
import bridge241 as bridge
from policy_v2 import DummyPolicyConfig
from station241 import require
from joint_units import normalized_to_degrees, degrees_to_normalized,SINGLE_LIMITS_DEG
from track1.stack_tracking import wrist_center
import zlib

def small_rotation(c,frame,prior):
    """Resolve small in-hand rotations using visible non-border edges only."""
    from scipy.spatial import ConvexHull,QhullError
    from scipy.spatial.transform import Rotation
    from scipy.optimize import least_squares
    from track1.stack_inspection import _edges
    from track1.arm_spec import CUBE_HALF
    edges=_edges(c.locator,frame,'red')
    if edges is None or len(edges)<125 or min(np.ptp(edges,axis=0))<100:return
    pts=(c.locator.corners-[0.,0.,CUBE_HALF])@prior[:3,:3].T
    def residual(x):
        cloud=pts@Rotation.from_rotvec(x[3:]).as_matrix().T+prior[:3,3]+x[:3]*.001
        if np.min(cloud@c.wrist_from_tip[2,:3]+c.wrist_from_tip[2,3])<.015:
            raise ValueError('behind lens')
        vertices=c.locator._project(cloud,c.wrist_intrinsics,c.wrist_from_tip)
        planes=ConvexHull(vertices).equations
        return (edges@planes[:,:2].T+planes[:,2]).max(axis=1)+.45
    limit=np.array([3.,3.,3.,.05,.05,.05])
    try:
        fit=least_squares(residual,np.zeros(6),bounds=(-limit,limit),loss='soft_l1',max_nfev=28)
        if (not fit.success or np.linalg.norm(fit.x[:3])>2. or np.linalg.norm(fit.x[3:])>.04
                or np.percentile(abs(fit.fun),95)>1. or np.percentile(abs(fit.fun),99)>2.):return
        # Require all 6 directions to be observable in the measured outline.
        jac=fit.jac/np.array([1,1,1,20,20,20])
        if np.linalg.svd(jac,compute_uv=False)[-1]<4.:return
    except (QhullError,ValueError,np.linalg.LinAlgError):return
    out=prior.copy()
    out[:3,:3]=Rotation.from_rotvec(fit.x[3:]).as_matrix()@prior[:3,:3]
    out[:3,3]+=fit.x[:3]*.001
    return out

def pair(c,q,pose_limit):
    if len(c.recent_wrist)<2 or not c.reading:return
    frames=c.recent_wrist[-2:]
    if frames[0][1]==frames[1][1] or frames[0][0]>=frames[1][0]:return
    if not np.array_equal(frames[-1][3],c.reading['image']['wrist']):return
    if any(np.max(abs(a[:5]-q[:5]))>pose_limit or not 0<=c.clock-i<=6 for i,_,a,_ in frames):return
    return frames

def recheck_grasp(c):
    """Once at a stationary carry checkpoint, validate compression against two new wrist frames."""
    original=c._has_grip
    evidence=c._held_evidence
    c.recent_wrist=[]
    def verify_lift(offset):
        observed=evidence(offset)
        if (observed is not None or c.phase!='lift' or offset is None or c.width_anchor is None
                or not c.samples or not c._width_stable(c.width_anchor,.85)
                or not c._width_stable(c.profile['width'],1.05)):return observed
        records=pair(c,c.samples[-1][1],.012)
        if records is None:return
        poses=[small_rotation(c,im,offset) for _,_,_,im in records]
        if any(t is None for t in poses):return
        a,b=poses
        if (np.linalg.norm(a[:3,3]-b[:3,3])>.0005 or np.linalg.norm(a[:3,:3]-b[:3,:3])>.015):return
        c._log('lift_pose_reverified')
        return b
    c._held_evidence=verify_lift
    def guarded(q):
        if original(q):return True
        if (c.phase!='carry' or c.width_anchor is None or c.grip_offset is None or c.lift_offset is None
                or len(c.recent_wrist)<2 or c._width_stable(c.width_anchor,.85)
                or not c._width_stable(c.width_anchor,1.45)
                or not c._width_stable(c.profile['width'],1.05)):return False
        records=pair(c,q,.004)
        if records is None:return False
        poses=[]
        for _,_,_,frame in records:
            fit=wrist_center(c.locator,frame,c.wrist_intrinsics,c.wrist_from_tip,c.grip_offset,
                             fine=True,robust_retry=True)
            if fit is None or np.linalg.norm(fit[:3,3]-c.grip_offset[:3,3])>.003:return False
            poses.append(fit)
        if (np.linalg.norm(poses[0][:3,3]-poses[1][:3,3])>.001
                or np.linalg.norm(poses[0][:3,:3]-poses[1][:3,:3])>.04):return False
        c.width_anchor=float(np.median([s[1][5] for s in list(c.samples)[-6:]]))
        c.grip_offset=poses[1]
        c._log('carry_width_reverified',width=c.width_anchor)
        return True
    c._has_grip=guarded

def remember(impl,inputs):
    c=impl.controller
    if impl.backend.phase not in ('lift','carry') or impl.backend.remaining>9:
        c.recent_wrist.clear()
        return
    if getattr(c,'recent_phase',None)!=impl.backend.phase:
        c.recent_phase=impl.backend.phase
        c.recent_wrist.clear()
    im=inputs['images'].get('wrist')
    if im is None or im.shape!=(480,640,3):return
    crc=zlib.crc32(np.ascontiguousarray(im))
    if any(v[1]==crc for v in c.recent_wrist):return
    q=normalized_to_degrees(inputs['state']['right_arm'],impl.scales['right_arm']).astype(float)
    q[:5]=np.deg2rad((q[:5]-c.zero)*c.sign)
    c.recent_wrist.append((c.clock,crc,q,c.rectify['wrist'](im).copy()))
    c.recent_wrist[:]=c.recent_wrist[-3:]

def secondary_yaw(c,front,img,model,color,center):
    """Allow only consistent, complete chroma contours in both pixel grids."""
    from station241 import top,cv2,FrontFrame,arm,PRIORS
    if arm.REF['station']!='233':return None
    raw=top.Pose(np.asarray(PRIORS['front_K']),np.asarray(PRIORS['front_dist']))
    raw.rot,raw.pos=model.rot,model.pos
    estimates=[]
    for im,cam in [(front,raw),(img,model)]:
        pts=c.locator._colored_pixels(im.view(FrontFrame),color)
        if pts is None or len(pts)<180 or np.any(pts<4) or np.any(pts>[636,476]):return None
        uv=cv2.convexHull(pts.astype('f'))[:,0]
        if len(pts)<.85*cv2.contourArea(uv) or np.max(np.ptp(uv,axis=0))>105:return None
        pose,err=cam.locate(uv)
        delta=np.linalg.norm(center*1000-pose[:2])
        if err>1.75 or delta>1.25:return None
        estimates.append((pose,delta))
    a,b=[x[0] for x in estimates]
    angle=(b[2]-a[2]+45)%90-45
    if abs(angle)>3 or np.linalg.norm(a[:2]-b[:2])>.65:return None
    return a[2]+.5*angle,max(x[1] for x in estimates),10.+abs(angle)*.5

def square_model(c,xy,front):
    from station241 import top,arm
    model=top.Pose(c.locator.intrinsics)
    model.rot=c.locator.world_to_camera[:,:3]
    model.pos=c.locator.camera_origin*1000
    img=c.rectify['front'](front)
    yaw=[]
    disagreement=[]
    uncertainty=[]
    for color,center in zip(('red','green'),xy):
        uv=top.hull(img,color)
        if uv is None:return None
        pose,err=model.locate(uv+.5)
        diff=np.linalg.norm(center*1000-pose[:2])
        estimate=(pose[2],diff,7.) if err<=1.25 and diff<=1.5 else secondary_yaw(c,front,img,model,color,center)
        if estimate is None:
            if arm.REF['station']!='233':return None
            estimate=(0.,0.,45.)  # Unresolved cube keeps its full enclosing cylinder.
        yaw.append(estimate[0])
        disagreement.append(estimate[1])
        uncertainty.append(estimate[2])
    if min(uncertainty)==45:return None
    # Closest separating plane for the two convex finger hulls and each cube.
    az=np.arange(96)*np.pi/48
    el=np.arange(33)*np.pi/64
    axes=np.stack([np.outer(np.cos(el),np.cos(az)),np.outer(np.cos(el),np.sin(az)),
                   -np.outer(np.sin(el),np.ones_like(az))],axis=-1).reshape(-1,3)
    radii=[]
    for angle,spread in zip(yaw,uncertainty):
        # Maximal support over the estimated interval for a 30 mm square.
        rel=np.arctan2(axes[:,1],axes[:,0])-np.deg2rad(angle)
        to_diagonal=abs(rel%(np.pi/2)-np.pi/4)
        radii.append(15*(np.sqrt(2)*np.cos(np.maximum(0,to_diagonal-np.deg2rad(spread)))*
                   np.linalg.norm(axes[:,:2],axis=1)+abs(axes[:,2])))
    reference=np.array(xy,copy=True)
    def separation(q,centers,arc=False):
        drift=np.linalg.norm(centers-reference,axis=1)*1000.
        if arc and max(drift)>1.:return 0.
        bound=np.inf
        for m,vertices in zip(c.fold.transforms(q),(c.fold.fixed,c.fold.moving)):
            hull=vertices@m[:3,:3].T+m[:3,3]
            limit=(1000*hull@axes.T).max(0)
            for i,center in enumerate(centers):
                # Additional reserve on a moving arc, beyond the 8 mm limit.
                margin=(disagreement[i]+drift[i]+.5) if arc or uncertainty[i]>7 else 0.
                bound=min(bound,np.max(axes@np.r_[center*1000,15]-radii[i]-limit)-margin)
        return bound
    return separation

def oriented_clearance(c,q,xy,front):
    model=square_model(c,xy,front)
    return model(q,xy) if model else 0.

def check_arc(fold,model):
    """Use the same support bound for preflight, planning and measured arc tracking."""
    original=getattr(fold,'disk_clearance',fold.clearance)
    if not model:
        fold.clearance=original
        return
    fold.disk_clearance=original
    def clearance(q,xy):
        gap=original(q,xy)
        if 0.<gap[2]<.008:
            gap[2]=max(gap[2],.001*model(q,xy,True))
        return gap
    fold.clearance=clearance

def second_arc(c,model,first):
    """Require an independent exposure before using a marginal cube clearance."""
    crc=zlib.crc32(np.ascontiguousarray(first))
    def confirm(image,xy):
        if zlib.crc32(np.ascontiguousarray(image))==crc:return False
        # A clipped or inconsistent contour can only use the enclosing cylinder.
        newer=None if bridge.CTX.get('partial') else square_model(c,xy,image)
        def both(q,centers,arc):
            return min(model(q,centers,arc),newer(q,centers,arc))
        check_arc(c.fold,both if newer and model else None)
        return True
    return confirm

def update_front(impl,inputs):
    from occlusion241 import enable
    c=impl.controller
    native=inputs['state']['right_arm']
    q=normalized_to_degrees(native,impl.scales['right_arm']).astype(float)
    q[:5]=np.deg2rad((q[:5]-c.zero)*c.sign)
    enable(impl,q,bridge.CTX)
    return q

def clearance_warning(stage, minimum, required, *, degrees=None, alternate=None):
    # These are modeled lower bounds. Even zero does not prove physical contact.
    gaps=np.asarray(minimum,float)
    if not np.isfinite(gaps).all():
        reason='invalid_estimate'
    elif np.any(gaps<=0):
        reason='separation_unconfirmed'
    elif np.any(gaps<required):
        reason='below_margin'
    else:
        return
    info=dict(stage=stage,reason=reason,minimum_mm=gaps.tolist() if np.isfinite(gaps).all() else None,
              required_mm=list(required),degrees=degrees,alternate_degrees=alternate)
    bridge.CTX.setdefault('clearance_warnings',[]).append(info)
    bridge.CTX['trace'].log('clearance_warning',**info)


def report_blocked_arc(probe):
    best=probe.closest_rejected
    if best is None:
        return
    detail=(f"STOP. No unfolding path passed. Closest rejected arc {best['degrees']:.3f} deg, "
            f"{best['obstacle']} gap {best['gap_mm']:.3f} mm, required {best['required_mm']:.3f} mm.")
    bridge.CTX['path_mm']=np.round(best['minimum_mm'],2).tolist()
    bridge.CTX['trace'].log('no_clear_path',closest_rejected=best,message=detail)
    print(detail,flush=True)
    raise ValueError(detail)


def placement_hint(impl,q,xy):
    """Only on a failed Check. Test alternative layouts without changing the scene or plan."""
    from station241 import COURSE_URDF,review_camera
    from track1.stack_startup import FoldedStart
    c=impl.controller
    model=review_camera(bridge.CTX['estimate'])
    low=impl.backend.station_fk.transform(q[:5])[2,3]<=.030
    # Candidate centers in the right region, in base mm. No assumed cube yaw.
    for centers in ([[215,52],[228,-53]],[[230,44],[245,-44]],[[245,54],[250,-54]]):
        candidate=np.array(centers,float)/1000
        if not all(map(c.inside,candidate)):continue
        pixels=model.project(np.c_[centers,[15.,15.]])
        if not np.all((pixels>30)&(pixels<[610,450])):continue
        probe=FoldedStart(c,COURSE_URDF,c.arm)
        gaps=probe.clearance(q,candidate)
        if not np.isfinite(gaps).all() or not np.all(gaps>=[.005,1e-9,.010]):continue
        if low:
            if not probe.plan(q,candidate) or probe.minimum[2]<.010:continue
            gaps=probe.minimum
        info=dict(observed_mm=(1000*xy).round(1).tolist(),suggested_mm=centers,
                  gap_mm=np.round(gaps*1000,2).tolist(),unfold_checked=bool(low))
        bridge.CTX['placement_hint']=info
        bridge.CTX['trace'].log('placement_hint',**info)
        return info


def suggest_on_check(impl,q,xy):
    ctx=bridge.CTX
    if ctx.get('mode')!='check' or not ctx.get('first'):return
    try:
        hint=placement_hint(impl,q,xy)
    except Exception as exc:
        ctx['trace'].log('placement_hint_error',error=str(exc))
        return
    if hint:
        raise ValueError('Block clearance. See the proposed layout in last_check.png. '
                         'Use staff-approved placement and Check again.')


def preflight(impl,inputs):
    c=impl.controller
    bridge.CTX.pop('partial',None)
    for key in ('gap_mm','path_mm','limit_detail','checked','reason','edge_arc'):
        bridge.CTX.pop(key,None)
    c.confirm_arc=None
    check_arc(c.fold,None)
    native=inputs['state']['right_arm']
    q=update_front(impl,inputs)
    if not c.fold.valid(q):
        from station241 import arm
        from motion_feedback import log_joint_limit
        log_joint_limit(bridge.CTX['trace'],'right','startup','measured',c,q,
                        upper=c.fold.observed_max(),jaw_range=(c.arm.minimum[5],c.arm.maximum[5]))
        deg=normalized_to_degrees(native,impl.scales['right_arm'])
        limits=arm.LIMIT
        notes=[]
        for k,value in enumerate(np.rad2deg(q[:5])):
            if not limits[k,0]<=value<=limits[k,1]:
                notes.append(f'{arm.ORDER[k]} URDF {value:.3f}°')
            if not SINGLE_LIMITS_DEG[k,0]<=deg[k]<=SINGLE_LIMITS_DEG[k,1]:
                notes.append(f'{arm.ORDER[k]} V2 {deg[k]:.3f}°')
            if not abs(native[k])<=100:notes.append(f'{arm.ORDER[k]} 量程 {native[k]:.3f}')
        if not c.arm.minimum[5]<=q[5]<=c.arm.maximum[5]:notes.append(f'夹爪模型开度 {q[5]:.3f}%')
        bridge.CTX['limit_detail']=notes
        raise ValueError('实测 Home 超出模型限位，请核对关节和起姿 '+'，'.join(notes))
    xy=c.start_centers(inputs['images']['front'])
    require(xy is not None,'请检查红绿块可见性、白平衡与四点范围，再 Check')
    gap=c.fold.clearance(q,xy)*1000
    partial=bridge.CTX.get('partial')
    if not partial and 0<gap[2]<3:
        gap[2]=max(gap[2],oriented_clearance(c,q,xy,inputs['images']['front']))
    print('241 estimated clearance table,shoulder,cubes mm',np.round(gap,2),flush=True)
    bridge.CTX['gap_mm']=np.round(gap,2).tolist()
    clearance_warning('home',gap,[5,0,5 if partial else 3])
    if np.isfinite(gap).all() and gap[0]<5:
        raise ValueError(f'Home table gap {gap[0]:.2f} mm. Block placement cannot fix this. '
                         'Check the stationary pose and station with staff. Review table and joint calibration.')
    if np.isfinite(gap).all() and gap[1]<=0:
        raise ValueError(f'Home shoulder gap {gap[1]:.2f} mm. Check the actual starting pose with staff.')
    if np.isfinite(gap).all() and gap[2]<(5 if partial else 3):
        suggest_on_check(impl,q,xy)
    if partial:
        require(gap[2]>=5,'夹爪遮挡处与方块间隙不足 5 mm，请检查布局')
    require(np.isfinite(gap).all() and gap[0]>=5 and gap[1]>0 and gap[2]>=3,
            'Home 预测间隙不足，检查起姿、方块与机位 '+str(np.round(gap,2)))
    if impl.backend.station_fk.transform(q[:5])[2,3]<=.030:
        from track1.stack_startup import FoldedStart
        probe=FoldedStart(c,impl.calibration['urdf'],c.arm)
        model=None if bridge.CTX.get('partial') else square_model(c,xy,inputs['images']['front'])
        check_arc(probe,model)
        planned=probe.plan(q,xy)
        for rejected in probe.clearance_warnings:
            clearance_warning('unfold',rejected['minimum_mm'],probe.MIN_GAPS*1000,
                              degrees=rejected['degrees'],alternate=probe.arc_degrees if planned else None)
        if planned and probe.arc_degrees!=16:
            bridge.CTX['trace'].log('unfold_retry',degrees=probe.arc_degrees)
        minimum=np.round(probe.minimum*1e3,2)
        if np.isfinite(minimum).all():bridge.CTX['path_mm']=minimum.tolist()
        if not planned:
            if (np.isfinite(probe.minimum).all() and np.all(probe.minimum[:2]>=probe.MIN_GAPS[:2])
                    and probe.minimum[2]<probe.MIN_GAPS[2]):
                suggest_on_check(impl,q,xy)
            report_blocked_arc(probe)
            if not np.isfinite(minimum).all():
                raise ValueError('低位展开超出已验证的姿态、块距或动作范围，请核对复位和布局')
            detail=[name for name,loss in zip(('桌面','肩部','方块'),probe.minimum<[.005,.0008,.008]) if loss]
            reason='、'.join(detail)+'间隙不足' if detail else '最低点没有持续上升'
            raise ValueError('低位展开检查未通过，桌/肩/块最低间距 mm '+str(minimum)+'，'+reason)
        check_arc(c.fold,model)
        from station241 import arm
        if arm.REF['station']=='233' and model and probe.minimum[2]<.009:
            bridge.CTX['edge_arc']=True
            c.confirm_arc=second_arc(c,model,inputs['images']['front'])
            print('方块预测间隙接近 8 mm。核对实物和布局，展开前用新画面再验整段轨迹。',flush=True)
        # Observation may be a fraction above the V2 elbow command ceiling.
        # Use exactly the first bounded target of the already checked rising arc.
        deg=normalized_to_degrees(native,impl.scales['right_arm'])
        if deg[2]>SINGLE_LIMITS_DEG[2,1]:
            require(deg[2]-SINGLE_LIMITS_DEG[2,1]<=3*360/4095,'肘关节超限，请检查复位')
            first=probe.path[0]
            target=deg.copy()
            target[2]=np.rad2deg(first[2])*c.sign[2]+c.zero[2]
            require(abs(target[2]-deg[2])<=3*360/4095+.00001 and
                    np.all(c.fold.clearance(first,xy)>=probe.MIN_GAPS),'低位起始目标未通过间隙检查')
            impl.backend.wait_native=degrees_to_normalized(target,impl.scales['right_arm'])
    return xy

class DummyPolicy:
    def __init__(self,config):
        self.reset()

    def reset(self):
        self.normalized=False
        self.impl=None

    def enable_normalized(self):
        self.normalized=True

    def set_normalized_scales(self,scales):
        bridge.scale_check(scales)

    def get_action(self,inputs):
        ctx=bridge.CTX
        require(self.normalized and ctx.get('mode') in ('check','run') and 'scales' in ctx,
                '使用 field.py console 从现场控制台启动')
        if ctx['profile'] is None and not ctx.get('first'):
            require(ctx['mode']=='check','未激活现场标定')
            return np.asarray(inputs['state']['right_arm']).copy()
        if ctx['mode']=='check':ctx['home_ok']=True
        if self.impl is None:
            if ctx.get('first'):
                from live_start import stack_config
                ctx['estimate']=stack_config(ctx['project'],inputs['images']['front'],ctx['meta'],
                                             ctx['trace'],ctx['known'],ctx['previous'])
            self.impl=bridge.backend(ctx['profile'],ctx['meta'],ctx['scales'],ctx.get('estimate'))
            if not self.impl.controller.top_only:
                recheck_grasp(self.impl.controller)
            xy=preflight(self.impl,inputs)
            if ctx.get('expected') is not None:
                delta=np.linalg.norm(1000*xy-np.asarray(ctx['expected']),axis=1)
                require(np.isfinite(delta).all(),'Invalid target shift')
                if ctx.get('first') and np.max(delta)>4:
                    # preflight already rechecked the entire start using the new centers.
                    ctx['trace'].log('pickup_replanned',shift_mm=delta.tolist(),
                                     checked_mm=ctx['expected'],current_mm=(1000*xy).tolist())
                else:
                    require(np.max(delta)<=4,'Check 后定位变化超过 4 mm，请确认机位并重新 Check')
            ctx['checked']=np.round(xy*1000,1).tolist()
            print('241 Geometry | red,green mm',ctx['checked'],flush=True)
        elif self.impl.backend.phase=='ready':
            update_front(self.impl,inputs)
        if not self.impl.controller.top_only:
            remember(self.impl,inputs)
        action=self.impl.get_action(inputs)
        if ctx.get('trace') is not None:
            bridge.observe(ctx['trace'].tick,self.impl)
        if self.impl.backend.phase!='ready':
            self.impl.controller.locator.startup_retry=None
        if ctx['mode']=='check':
            why=getattr(self.impl.controller,'reason','')
            ctx['reason']=why
            require(why not in ('unverified_fold','unverified_swept_clearance','outside_checked_region',
                            'invalid_or_frozen_view','check_start_pose','fold_next_segment'),
                    'Geometry 启动检查未通过 '+str(why))
        elif ctx.get('last_phase')!=self.impl.phase:
            ctx['last_phase']=self.impl.phase
            print('241 phase',self.impl.phase,flush=True)
        if self.impl.finished and not ctx.get('reported'):
            ctx['reported']=True
            print('241 plan',self.impl.reason,'| 需现场检查堆叠和持物状态',flush=True)
        return action
