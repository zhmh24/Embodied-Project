"""On-site survey math. No hardware I/O, no automatic actuation."""
import json, sys
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import joint241 as j
import quick241 as arm

HERE = Path(__file__).resolve().parent
GEO = HERE / 'geometry'
if not GEO.exists():
    GEO = HERE.parent / 'reset_final'
    sys.path.append(str(HERE.parents[2]/'track1_robot_console_v2/robot_console/scripts'))
sys.path.insert(0,str(GEO))
from track1.arm_spec import COURSE_URDF
from track1.stack_mount import origin
from track1 import stack_top as top
from track1.stack_v2 import Rectifier
from track1.stack_field import FieldLocator, FrontFrame, jaw_profile
from track1.stack_station import attach_station
from track1.v2_rig import inspect_mount

PRIORS=json.loads((HERE/'priors241.json').read_bytes())
NOMINAL=np.asarray(inspect_mount(COURSE_URDF)['wrist_from_tip'])
TIP=origin(ET.parse(COURSE_URDF).find(".//joint[@name='gripper_frame_joint']"))
TIP[:3,3]*=1000

def require(ok, why):
    if not ok: raise ValueError(why)

class StationLocator(FieldLocator):
    """Fall back to an independent chroma contour on front frames with severe color casts."""
    @classmethod
    def _colored_pixels(cls,rgb,color):
        pixels=super()._colored_pixels(rgb,color)
        if not isinstance(rgb,FrontFrame):return pixels
        if pixels is not None:
            size=np.ptp(pixels,axis=0)
            if min(size)>=14 and max(size)<=125 and min(size)>=.44*max(size):
                return pixels
        hull=top.hull(rgb,color)
        if hull is None:
            from startup_view import ContrastLocator
            return ContrastLocator._colored_pixels(rgb,color)
        mask=np.zeros(rgb.shape[:2],np.uint8)
        cv2.fillConvexPoly(mask,hull.astype(np.int32),1)
        y,x=np.where(mask)
        return np.c_[x+.5,y+.5]

    def locate_oriented(self,rgb,color="red",*,max_residual_px=4):
        xy=super().locate_oriented(rgb,color,max_residual_px=max_residual_px)
        if xy is not None or not isinstance(rgb,FrontFrame):return xy
        uv=top.hull(rgb,color)
        if uv is None:return None
        model=top.Pose(self.intrinsics)
        model.rot=self.world_to_camera[:,:3]
        model.pos=self.camera_origin*1000
        pose,err=model.locate(uv+.5)
        peak=max(abs(top.support(model.project(top.cube(pose)))-top.support(uv+.5)))
        if err<=1.5 and peak<=max_residual_px:return pose[:2]/1000
        retry=getattr(self,'startup_retry',None)
        if retry is not None:return retry(model,uv+.5,pose,color)

def review_camera(cfg):
    model=top.Pose(np.asarray(cfg['front_K']),np.asarray(cfg['front_dist']))
    T=np.asarray(cfg['front_from_base'])
    model.rot=T[:,:3]
    model.pos=-1000*model.rot.T@T[:,3]
    return model

class NeedConfirm(ValueError):
    """Request two measurements which cannot enter the fitted objective."""

def grip_samples(jaws):
    # The two 233 manual measurements are of a spacer, not powered carry widths.
    cfg=arm.REF['jaw']
    empty,manual=np.asarray(jaws[:2],float),np.asarray(jaws[2:],float)
    close,opening=cfg['targets']
    jaw_profile(empty,manual,close,opening)
    require(np.all((np.asarray(jaws)>=cfg['range'][0]) & (np.asarray(jaws)<=cfg['range'][1])),
            '静态夹爪读数超出本机模型范围，核实空夹和夹块')
    if 'manual' in cfg:
        require(abs(np.median(manual)-cfg['manual'])<=1.05 and
                abs(np.median(empty)-cfg['empty'])<=2.,
                '本机静态夹爪与存档不符，请核对空夹、方块和标定后重采 jaw')
        manual=manual+(cfg['carry']-cfg['manual'])
    jaw_profile(empty,manual,close,opening)
    return dict(empty=empty,loaded=manual,closing=close,opening=opening)

def confirm_quality(q,previous):
    j.pose_quality(q,'height',[])
    require(all(np.max(abs(np.asarray(a)[1:4]-q[1:4]))>=2. for a in previous),
            '补测与已有姿态相似，换一个距离或俯仰，不要只转底座')

def contact_review(rows,compact=False,confirm=None):
    res=j.evaluate(rows,field=True)
    method=res['selected']
    fit=res['fits'][method]
    d=np.array(fit['d'])
    err=fit['errors_mm']
    weak='验证改善不足或另一组退化'
    # Extra height touches cannot establish XY repeatability in the full survey.
    relative='高度相对退化，需独立复核'
    issues=[w for w in res['reasons'] if w not in (weak,relative)]
    def mismatch(e):
        names=(['j1','j2','j4','p1','p2','p3','p4'],['j3','p5','p6']) if compact else (
            ['j1','j2','j4','j5','j7','j8'],['j3','j6','j9'])
        groups=dict(height_train=names[0],height_check=names[1],point_train=['j10','j11','j12','j14','j15','j16'],
                    point_check=['j13','j17'],table_check=['j13','j17'])
        bad=[]
        for group,keys in groups.items():
            for name,value in zip(keys,e.get(group,())):
                limit=2. if group.startswith('point') else 1. if compact and name=='j3' else 1.5
                if not abs(value)<=limit:bad.append(f'{name}={value:.2f} mm')
        return bad
    problems=mismatch(err)
    require(not issues and not problems,'请复核 '+' / '.join(issues+problems)+'。优先重采对应编号，必要时 full')
    if compact:method='compact_'+method
    report=None
    if weak in res['reasons'] or relative in res['reasons']:
        # Only choose an unchanged prior when it clears the same absolute
        # gates and the pose checks independently. Never waive a hard failure.
        if not mismatch(res['baseline_mm']) and relative not in res['reasons']:
            d=np.zeros(4)
            err=res['baseline_mm']
            method='baseline_confirmed_on_contacts'
        else:
            if confirm is None:
                raise NeedConfirm('新拟合绝对误差合格，改善偏小或个别点回退。独立补测 v1、v2，不重新拟合')
            q=np.asarray(confirm,float)
            require(q.shape==(2,6) and np.isfinite(q).all(),'需要 v1、v2 两个独立测点')
            seen=[r['q'] for r in rows]
            for a in q:
                confirm_quality(a,seen)
                seen.append(a)
            g,mask=j.marks(q,d)
            require(not mask.any() and np.all(g['gap']>0) and np.all(g['distal']) and np.all(g['tilt']<=45)
                    and np.all(j.moving_floor(q,d)>=g['floor']+1.),'补测接触姿态异常，请复核 v1、v2')
            before=abs(arm.height(q)-[0,30])
            after=abs(arm.height(q,d)-[0,30])
            require(after[0]<=1 and after[1]<=1.5 and max(after-before)<=.5 and after.mean()<before.mean(),
                    '独立复核未通过，v1、v2 误差 mm '+str(np.round(after,2))+'，核对接触后复测或 full')
            report=dict(prior_mm=before,fit_mm=after)
            method+='_confirmed'
    res['selected_reset']=j.reset_comparison(d)
    if method=='baseline_confirmed_on_contacts':res['warnings']=[]
    res['field_decision']=method
    return d,dict(method=method,delta=d,errors_mm=err,confirmation=report,diagnostics=res)

def offsets(rows,confirm=None):
    return contact_review(rows,confirm=confirm)

def touch(q,d):
    q=np.atleast_2d(q)
    xyz=j.contact(q,d)[0]
    require(abs(xyz[2]-30)<=2.5,f'固定指接触高度 {xyz[2]:.2f} mm，请对准 30 mm 方块顶面复测')
    require(j.moving_floor(q,d)[0]>32,'活动指过低，张开并调整手腕再测')
    return xyz

def reference_point(point,d):
    coords=np.asarray([touch(q,d) for q in [point['q'],*point.get('repeat',[])]])
    if len(coords)==1:return coords[0],0.
    require(len(coords)==3,'重复对中需要三次独立触点')
    center=coords.mean(0)
    scatter=float(np.max(np.linalg.norm(coords[:,:2]-center[:2],axis=1)))
    require(scatter<=5.,f'重复对中离散 {scatter:.2f} mm，请确认方块没移动，整点重采')
    return center,scatter

def silhouette(im,wrist=False):
    uv=top.hull(im,'red',wrist)
    require(uv is not None,('腕图' if wrist else '顶图')+'需完整单个红块，不可遮挡、触边或有相近红色物')
    return uv

def wrist_matrix(T):
    out=np.eye(4)
    out[:3]=T
    out[:3,3]*=1000
    return out

def camera(q,d):
    return np.linalg.inv(arm.kinematics(np.atleast_2d(q),d)[0][0]@TIP)

def projection(T,K):
    def project(p):
        v=p@T[:3,:3].T+T[:3,3]
        return (v@K.T)[:,:2]/np.maximum(v[:,2:],5)
    return project

def wrist_fit(items,K,prior,variable=False,training=False):
    # Reference point is the fixed finger contact. No top-camera XY enters this fit.
    scales=np.array([3,3,4,2,2,2])
    if variable:scales=np.r_[scales,110. if K[0,0]>850 else 65.]
    def intrinsics(x):
        k=np.array(K,dtype=float)
        if variable:k[0,0]=k[1,1]=K[0,0]+x[6]
        return k
    def adjust(x):
        t=wrist_matrix(prior)
        t[:3,3]+=x[:3]
        t[:3,:3]=Rotation.from_rotvec(x[3:6],degrees=True).as_matrix()@t[:3,:3]
        return t
    def residual(t,r,k):
        return top.support(projection(t@r['inv'],k)(top.cube(r['xyy'])))-top.support(r['uv'])
    def fun(x):
        t=adjust(x)
        return np.r_[np.concatenate([residual(t,r,intrinsics(x)) for r in items[:4]])/4,x/scales]
    fit=least_squares(fun,np.zeros_like(scales),bounds=(-2*scales,2*scales),loss='soft_l1',max_nfev=80)
    require(fit.success and np.all(np.abs(fit.x)<1.999*scales),'腕摄拟合触及边界，请复测视角和对中')
    t=adjust(fit.x)
    k=intrinsics(fit.x)
    depth=np.array([(t@r['inv']@np.r_[r['xyy'][:2],15.,1.])[2] for r in items])
    sensitivity=None
    if variable:
        low,high=(900,1300) if K[0,0]>850 else (450,635)
        require(low<=k[0,0]<=high,'腕摄焦距超出当前假设的范围，请排查视图缩放')
        J=fit.jac[:-7]*4
        projected=J[:,-1]-J[:,:6]@np.linalg.lstsq(J[:,:6],J[:,-1],rcond=None)[0]
        sensitivity=float(1/max(np.linalg.norm(projected),1.e-8))
        require(np.ptp(depth[:4])>=40. and sensitivity<10.,
                '腕摄焦距与手眼平移耦合，请让 w1、w3 近，w2、w4 远，光轴深度拉开约 60 mm')
    train_rms=float(np.sqrt(np.mean([residual(t,r,k)**2 for r in items[:4]])))
    if training:return train_rms,k
    checks=[]
    for i,r in enumerate(items):
        m=t@r['inv']
        verts=top.cube(r['xyy'])
        require(np.min(verts@m[2,:3]+m[2,3])>25,f'腕图 {i+1} 深度异常')
        center,err=top.fit_cube(r['uv'],r['xyy'][:2],projection(m,k),4)
        delta=np.linalg.norm(center[:2]-r['xyy'][:2])
        rms=np.sqrt(np.mean(residual(t,r,k)**2))
        checks.append(dict(point=i+1,xy_mm=delta,silhouette_px=err,fixed_px=rms))
        require(delta<=4 and err<=8 and rms<=14,
                f'腕图 {i+1} 复测，平面差 {delta:.2f} mm，轮廓 {err:.1f} px，定点 {rms:.1f} px')
    t[:3,3]/=1000
    return t[:3].tolist(),dict(correction_mm_deg=fit.x[:6],checks=checks,K=k.tolist(),
        variable_focus=variable,depth_mm=depth,focus_sensitivity=sensitivity,training_rms=train_rms)

def variable_wrist(items,K,prior):
    return wrist_fit(items,K,prior,True)

def select_wrist(items,K,prior,alternatives=()):
    # Decide on the first four placements only. An unsuccessful final holdout
    # never causes the algorithm to try a different camera on the same points.
    def train(variable,k,t):
        try:return wrist_fit(items[:4],k,t,variable,training=True)
        except ValueError:return np.inf,None
    def choose(K,prior):
        fixed,_=train(False,K,prior)
        variable,k=train(True,K,prior)
        use=bool(k is not None and (not np.isfinite(fixed) or
             (abs(k[0,0]-K[0,0])>10 and variable+.45<fixed and variable<.8*fixed)))
        return variable if use else fixed, K,prior,fixed,variable,use
    trials=[choose(K,prior)]+[choose(np.asarray(z['wrist_K']),z['wrist_from_tip']) for z in alternatives]
    _,K,prior,fixed,variable,use=min(trials,key=lambda x:x[0])
    if not use and not np.isfinite(fixed):
        raise ValueError('腕摄拟合失败，确认原图无缩放。复测 w1、w3 近，w2、w4 远，光轴深度拉开约 60 mm')
    hand,rep=wrist_fit(items,K,prior,use)
    rep['training_by_prior_px']={str(round(float(k[0,0]),2)):float(score) if np.isfinite(score) else None
                                    for score,k,*_ in trials}
    rep['fitting_scores_px']=[v if np.isfinite(v) else None for v in (fixed,variable)]
    return hand,rep

def compact_offsets(rows,points,confirm=None):
    # Fit j1/j2/j4 and the first four cube contacts. Neither j3 nor p5/p6
    # participates in the objective. No XY labels from either camera.
    require(len(rows)==4 and [r['role'] for r in rows]==['fit','fit','check','fit']
            and [r['mm'] for r in rows]==[0,0,0,30],'快速标定需 3 次裸桌和 1 次 30 mm 触点')
    samples=rows+[dict(kind='height',role='fit' if i<4 else 'check',mm=30,q=p['q'])
                  for i,p in enumerate(points)]
    return contact_review(samples,True,confirm)

def verify_station(rows, points):
    """Test the unchanged joint and table priors. No parameters are fitted here."""
    require(len(rows)==2 and all(r['kind']=='height' and r['mm']==0 for r in rows)
            and len(points)==6,'Need near/far table contacts and six block contacts')
    q=np.asarray([r['q'] for r in rows]+[p['q'] for p in points],float)
    require(q.shape==(8,6) and np.isfinite(q).all(),'Invalid contact positions')
    d=np.zeros(4)
    g,mask=j.marks(q,d)
    require(not mask.any() and np.all(g['gap']>0) and np.all(g['distal']) and np.all(g['tilt']<=45)
            and np.all(j.moving_floor(q,d)>=g['floor']+1.),'Invalid contact geometry. Check poses before repeating')
    xyz=j.contact(q,d)
    require(np.ptp(np.linalg.norm(xyz[:2,:2],axis=1))>=45,'Near and far table contacts need 45 mm reach difference')
    errors=abs(xyz[:,2]-[0,0,30,30,30,30,30,30])
    require(max(errors[:2])<=1 and max(errors[2:])<=1.5,
            'Station offsets failed. Table and cube errors mm '+str(errors.round(2))+' Use collect --full')
    return d,dict(method='station_prior_checked',delta=d,errors_mm=dict(height_check=errors),
                  diagnostics=dict(selected_reset=j.reset_comparison(d),warnings=[]))

def survey(rows,jaws,points,session,*,live=False,rig=None,prior_hand=None,compact=False,prior_joints=None,confirm=None,station_prior=False):
    require(len(points)==6 and len(rows)==(2 if station_prior else 4 if compact else 17) and len(jaws)==4,'采集不完整')
    require(not live or rig is None,'实机不能传入仿真先验')
    rig=PRIORS if rig is None else rig
    if station_prior:
        require(compact and ((prior_hand is None and prior_joints is None) or
                (prior_hand is not None and prior_joints is not None and
                 prior_joints.get('method')=='station_prior_checked')),'Invalid station verification inputs')
        d,joints=verify_station(rows,points)
    elif prior_joints is not None:
        require(prior_hand is not None,'仅限同会话顶摄重测沿用关节')
        joints=prior_joints
        d=np.asarray(joints['delta'])
    else:
        d,joints=compact_offsets(rows,points,confirm) if compact else offsets(rows,confirm)
    grip=grip_samples(jaws)
    references=[reference_point(p,d) for p in points]
    xyz=np.array([r[0] for r in references])
    contours=[silhouette(p['front']) for p in points]
    s=top.TopSession({'station':'241'},np.array(rig['front_dist']),np.array(rig['front_K']))
    anchors={str(i):(xyz[i,:2],contours[i]) for i in range(4)}
    info=s.measured(session,anchors)
    require(s.model is not None,'顶摄四点拟合失败，检查对中、方块移动、角点覆盖或镜头 '+str(info))
    pose=s.model
    region=xyz[:4,:2].astype('f')
    require(len(cv2.convexHull(region))==4,'需要包围工作区的四个外角')
    T=np.c_[pose.rot,-pose.rot@pose.pos/1000]
    rect=Rectifier(np.asarray(rig['front_K']),rig['front_dist'],rig['rectified_K'])
    locator=StationLocator(np.array(rig['rectified_K']),T)
    checks={}
    wrist=[]
    for i,(p,uv,pt) in enumerate(zip(points,contours,xyz)):
        loc,err=pose.locate(uv)
        raw=np.linalg.norm(loc[:2]-pt[:2])
        img=rect(p['front']).view(FrontFrame)
        xy=locator.locate(img,'red',max_residual_px=5.)
        if xy is None: xy=locator.locate_oriented(img,'red',max_residual_px=3.)
        require(xy is not None,f'顶图 {i+1} Geometry 无法定位，请检查遮挡或边缘')
        runtime=np.linalg.norm(xy*1000-pt[:2])
        require(max(raw,runtime)<=3 and err<=3,
                f'顶图 {i+1} 复测，原图 {raw:.2f} mm，Geometry {runtime:.2f} mm，轮廓 {err:.1f} px')
        if i>=4:
            e=s.check(str(i),uv,pt[:2])
            require(e is not None and e<=3,f'验收点 {i+1} 应在四点内部且相互分开')
        checks[str(i+1)]=dict(raw_mm=raw,geometry_mm=runtime,shape_px=err,xyz_mm=pt,
                              touch_scatter_mm=references[i][1],n=1+len(p.get('repeat',[])))
        if prior_hand is None:
            wrist.append(dict(inv=camera(p['wq'],d),xyy=np.r_[pt[:2],loc[2]],uv=silhouette(p['wrist'],True)))
    if prior_hand is None:
        if compact:
            for i,p in enumerate(points,1):
                q=np.asarray(p['wq'])
                require(not j.marks(q[None],d)[1].any(),f'腕图姿态 w{i} 超出模型范围，请更换姿态')
        hand,hand_report=select_wrist(wrist,np.asarray(rig['wrist_K']),rig['wrist_from_tip'],rig.get('alternate',()))
    else:
        hand,hand_report=prior_hand
    mount=dict(state='checks_passed',station='241',session=session,view='raw',
               region_mm=region.tolist(),front_K=rig['front_K'],front_dist=rig['front_dist'],
               front_from_base=T.tolist(),error_mm={k:max(checks[k]['raw_mm'],checks[k]['geometry_mm']) for k in ('5','6')})
    mapping=dict(joint_sign=[1]*5,joint_zero_deg=(-(arm.ZERO+np.r_[0,d[:3],0])).tolist(),
                 gripper_percent=arm.REF['jaw']['range'],gripper_rad=np.radians([-10,100]).tolist())
    cam=dict(station='241',domain='measured' if live else 'offline',valid_for_hardware=live,
             tasks=['stack'],calibration_ids={'right_arm':'so101_rf'},encoder_spans={'right':list(map(int,arm.SPANS[:5]))},
             arms={'right':mapping},urdf=str(COURSE_URDF),wrist_K=hand_report['K'],wrist_from_tip=hand,
             wrist_source='measured' if live else 'synthetic',front_K=rig['front_K'],
             front_dist=rig['front_dist'],rectified_K=rig['rectified_K'])
    profile=attach_station(cam,mount,**grip,
                           table_z_mm=float(arm.REF['table']-d[3]),session=session,verified=live,low_start=True)
    return profile,dict(session=session,domain=cam['domain'],joints=joints,jaws=jaws,top=checks,
                        mount_mm=pose.pos,wrist=hand_report,holdout=[5,6],front_from_base=T)
