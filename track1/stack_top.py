"""Markerless top mapping. Stateless geometry + a resettable observation stream.

Inputs are 640x480 raw RGB, and measured right arm q at wrist exposure.
No network, hardware, policy commands, archive or fitted overhead pose dependencies.
Lengths in mm and angles in degrees. Nothing in this module authorizes motion.
"""
from collections import deque
from dataclasses import dataclass
from itertools import product
import math
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

DIRECTIONS = np.array([[math.cos(a),math.sin(a)] for a in np.arange(32)*np.pi/16]).T
VERTICES = np.array(list(product([-15.,15.],repeat=3)))
AXES = np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]])
NOMINAL = np.array([[570.2174006,0,327.459754],[0,570.179744,260.83642],[0,0,1.]])
def rz(deg):
    c,s=math.cos(math.radians(deg)),math.sin(math.radians(deg))
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])

def cube(xyy):
    return VERTICES@rz(xyy[2]).T+[xyy[0],xyy[1],15.]

def center(uv):
    return .5*(uv.max(0)+uv.min(0))

def support(uv):
    return (uv@DIRECTIONS).max(0)

def hull(rgb,color='red',wrist=False):
    """Use cube chroma only. No black line search or region tied to the robot."""
    if not isinstance(rgb,np.ndarray) or rgb.shape!=(480,640,3) or rgb.dtype!=np.uint8:
        return None
    if color not in ('red','green'):return None
    m=np.percentile(rgb[::8,::8],65,axis=(0,1))
    if min(m)<40:return None
    r,g,b=(rgb.astype('f')*190/np.maximum(m.astype('f'),1.)).transpose(2,0,1)
    mask=(r>55)&(r>1.45*g)&(r>1.40*b)&(r-g>32) if color=='red' else (
          (g>50)&(g-r>8)&(g>1.3*b)&(g-b>20))
    mask=cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_OPEN,np.ones((3,3),'uint8'))
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),'uint8'))
    good=[]
    for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h=cv2.boundingRect(c)
        if x<3 or y<3 or x+w>637 or y+h>477:continue
        if min(w,h)<(36 if wrist else 15) or max(w,h)>(410 if wrist else 105):continue
        a=cv2.contourArea(c); poly=cv2.convexHull(c);b=cv2.contourArea(poly)
        if a<.57*b or b<.42*w*h or min(w,h)<.45*max(w,h):continue
        good.append((a,poly[:,0].astype(float)))
    good.sort(key=lambda r:-r[0])
    if not good or (len(good)>1 and good[1][0]>.45*good[0][0]):return None
    return good[0][1]

def fit_cube(uv,xy,project,scale):
    target=support(uv)
    def err(q):return support(project(cube(q)))-target
    # Four starts prevent 90 degree square symmetry from trapping the fit.
    fits=[least_squares(err,np.r_[xy,yaw],loss='soft_l1',f_scale=scale,
            max_nfev=32,x_scale='jac') for yaw in (-34.,-11.,11.,34.)]
    fit=min(fits,key=lambda r:r.cost)
    q=fit.x.copy()
    q[2]=(q[2]+45)%90-45
    return q,float(np.sqrt(np.mean(fit.fun**2)))

def wrist_pose(q,profile,units):
    state=np.array(q,dtype=float)
    if state.shape!=(6,) or not np.isfinite(state).all() or not 0<=state[5]<=100:return None
    if units=='normalized':
        if abs(state[:5]).max()>100:return None
        state*=profile['normalized_to_degrees']
    elif units!='degrees':return None
    angles=state[:5]+profile['zero_deg']
    if np.any(abs(angles)>[110,100,96.84,95,163]):return None
    pose=np.eye(4)
    for a,m in zip(angles,profile['joints']):
        pose=pose@m
        pose[:3,:3]=pose[:3,:3]@rz(a)
    pose=pose@profile['optical_to_gripper']
    r=pose[:3,:3];t=pose[:3,3].copy();t[2]-=profile['table_z_mm']
    return r,t

def wrist_reference(uv,q,profile,units,max_error=12):
    """Estimate a stationary on-table cube in the base frame. No top pixels."""
    if uv is None:return None
    rt=wrist_pose(q,profile,units)
    if rt is None:return None
    r,t=rt
    f=profile['f_wrist'];c=np.array(profile['pp_wrist'])
    ray=r@np.r_[(center(uv)-c)/f,1.]
    if ray[2]>-.15 or t[2]<40:return None
    x=t+ray*(15-t[2])/ray[2]
    def project(p):
        v=(p-t)@r
        return c+f*v[:,:2]/np.maximum(v[:,2:],5.)
    point,error=fit_cube(uv,x[:2],project,4.)
    if error>max_error or not 80<point[0]<385 or abs(point[1])>200:return None
    return point,error

def combine(values):
    """Robust 2D location and circular orientation, modulo 90 degrees."""
    a=np.asarray(values,float)
    xy=np.median(a[:,:2],axis=0)
    yaw=np.angle(np.exp(4j*np.radians(a[:,2])).mean(),deg=True)/4.
    return np.r_[xy,yaw],np.percentile(np.linalg.norm(a[:,:2]-xy,axis=1),80)

def joint_reference(samples,profile):
    """Static target only. Each sample is (estimated xyy, uv, R, t)."""
    init,scatter=combine([s[0] for s in samples])
    R=np.stack([s[2] for s in samples])
    t=np.stack([s[3] for s in samples])
    edges=np.stack([support(s[1]) for s in samples])
    def cost(x):
        m=(cube(x)[None,:,:]-t[:,None,:])@R
        pred=m[:,:,:2]/np.maximum(m[:,:,2:],5)*profile['f_wrist']+profile['pp_wrist']
        return ((pred@DIRECTIONS).max(1)-edges).ravel()
    out=least_squares(cost,init,loss='soft_l1',f_scale=5.,x_scale='jac')
    return out.x,scatter,float(np.median(abs(out.fun)))

@dataclass
class Anchor:
    xyz_yaw: np.ndarray  # [x,y,yaw], cube bottom is on the table
    pixels: np.ndarray
    @property
    def xy(self):return self.xyz_yaw[:2]

class Pose:
    """Pinhole or supplied radial lens. Each fit starts without previous extrinsics."""
    def __init__(self,K=NOMINAL,dist=None):
        self.k=np.asarray(K,dtype=float)
        self.d=None if dist is None else np.asarray(dist,dtype=float)
    def rays(self,uv):
        p=np.asarray(uv,dtype=float).reshape(-1,1,2)
        return cv2.undistortPoints(p,self.k,self.d).reshape(-1,2)
    def project(self,p):
        m=(p-self.pos)@self.rot.T
        if self.d is not None:
            return cv2.projectPoints(m,np.zeros(3),np.zeros(3),self.k,self.d)[0][:,0]
        return m[:,:2]/np.maximum(m[:,2:],10.)*self.k.diagonal()[:2]+self.k[:2,2]
    def plane(self,uv,z=15.):
        p=self.rays(uv)
        d=np.column_stack([p,np.ones(len(p))])@self.rot
        return self.pos[:2]+d[:,:2]*(z-self.pos[2])/np.minimum(d[:,2:],-.1)
    def assign(self,x):
        self.pos=x[:3]
        self.rot=Rotation.from_rotvec(np.deg2rad(x[3:])).as_matrix()@AXES
    def fit(self,refs):
        pts=[cube(a.xyz_yaw) for a in refs]
        truth=np.stack([support(a.pixels) for a in refs])
        xy=np.stack([a.xy for a in refs])
        uv=np.stack([center(a.pixels) for a in refs])
        slopes=self.rays(uv)[:,::-1]
        start=420.
        # Free XY, height and mount orientation, with a weak near-overhead prior.
        init=np.r_[(xy-slopes*(start-15)).mean(0),start,0.,0.,0.]
        def residual(params):
            self.assign(params)
            delta=np.stack([support(self.project(p)) for p in pts])-truth
            return np.r_[delta.ravel(),params[3:]/[5.,5.,8.]]
        fit=least_squares(residual,init,bounds=([-np.inf,-np.inf,220.,-28,-28,-30],
                       [np.inf,np.inf,720.,28,28,30]),loss='soft_l1',f_scale=2.,x_scale='jac',max_nfev=70)
        self.assign(fit.x)
        self.rmse=float(np.sqrt(np.mean(fit.fun[:-3]**2)))
        self.ok=bool(fit.success and self.rmse<=3.5 and not fit.active_mask.any())
        return self
    def locate(self,uv):
        return fit_cube(uv,self.plane(center(uv))[0],self.project,1.5)

class MeasuredPose(Pose):
    """Four or more measured cube XY locations. Infer each unknown cube yaw.
    Raw intrinsics and distortion must correspond to the actual image mode.
    """
    def fit(self, refs):
        self.ok=False
        if len(refs)<4:return self
        xy=np.stack([r.xy for r in refs])
        area=cv2.contourArea(cv2.convexHull(xy.astype('f')))
        if area<2000 or np.linalg.svd(xy-xy.mean(0),compute_uv=False)[1]<30:return self
        uv=np.stack([center(r.pixels) for r in refs])
        init=np.r_[(xy-self.rays(uv)[:,::-1]*405).mean(0),420.,0.,0.,0.]
        lo=[-np.inf,-np.inf,220.,-28,-28,-30]
        hi=[np.inf,np.inf,720.,28,28,30]
        def cost(x):
            self.assign(x)
            p=self.project(np.column_stack([xy,np.full(len(xy),15.)]))
            return np.r_[(p-uv).ravel(),x[3:]/10]
        coarse=least_squares(cost,init,bounds=(lo,hi),loss='soft_l1',f_scale=3.)
        self.assign(coarse.x)
        if not coarse.success or np.max(abs(coarse.fun[:-3]))>9:return self
        # Never use measured rotations. Estimate orientation from the image.
        fitted=[]
        for r in refs:
            p,_=self.locate(r.pixels)
            fitted.append(Anchor(np.r_[r.xy,p[2]],r.pixels))
        return super().fit(fitted)


class TopSession:
    def __init__(self,profile,dist=None,K=NOMINAL):
        self.profile=profile
        self.k=K
        self.d=dist
        self.reset(None)
    def reset(self,session):
        self.session=session
        self.refs={}
        self.samples=deque(maxlen=14)
        self.checks={}
        self.check_points={}
        self.model=None
        self.last_time=-np.inf
        self.placement=None
        self.last=None
        self.last_wrist=None
        self.disagreement=None
    def status(self,reason,**kw):
        return dict(state=reason,n_anchors=len(self.refs),session=self.session,
                    valid_for_hardware=False,**kw)
    def register(self,session,key,anchor):
        if self.session!=session:self.reset(session)
        if session is None or key is None:return self.status('need_session_and_placement')
        if (anchor.pixels is None or len(anchor.pixels)<4 or not np.isfinite(anchor.pixels).all()
                or not np.isfinite(anchor.xyz_yaw).all() or anchor.xyz_yaw.shape!=(3,)):
            return self.status('invalid_reference')
        # Never carry the last pose through a contradicting independent reference.
        if self.model is not None and key not in self.refs:
            drift=np.linalg.norm(self.model.locate(anchor.pixels)[0][:2]-anchor.xy)
            if drift>18.:
                self.reset(session)
                self.disagreement=float(drift)
        for i,b in self.refs.items():
            if i!=key and np.linalg.norm(anchor.xy-b.xy)<6:
                return self.status('need_separated_placements')
        trial=dict(self.refs)
        trial[key]=anchor
        candidate=Pose(self.k,self.d).fit(list(trial.values()))
        self.checks.clear()
        self.check_points.clear()
        self.model=None
        if not candidate.ok:
            # A single contour may be insufficient. Retain it for the next fit,
            # but never promote or reuse an invalid pose.
            if len(trial)<=2:self.refs=trial
            return self.status('inconsistent_or_weak_views',fit_px=candidate.rmse)
        self.refs=trial
        self.model=candidate
        return self.status('estimate_only',fit_px=candidate.rmse,
                           restart_disagreement_mm=self.disagreement)
    def measured(self,session,anchors):
        """Independent alternative when no usable wrist views exist.
        anchors maps a unique placement label to (measured xy mm, contour).
        Always rebuild. A failed refit must not retain the previous mapping.
        """
        self.reset(session)
        if session is None or len(anchors)<4:return self.status('need_four_references')
        for key,(xy,pixels) in anchors.items():
            xy=np.asarray(xy,float)
            if xy.shape!=(2,) or not np.isfinite(xy).all() or pixels is None:
                return self.status('invalid_reference')
            if any(np.linalg.norm(xy-r.xy)<15 for r in self.refs.values()):
                return self.status('need_separated_placements')
            self.refs[key]=Anchor(np.r_[xy,0.],pixels)
        fit=MeasuredPose(self.k,self.d).fit(list(self.refs.values()))
        if not fit.ok:return self.status('weak_geometry_or_bad_reprojection')
        self.model=fit
        return self.status('needs_checks',fit_px=fit.rmse)
    def observe(self,session,placement,time,top_rgb,wrist_rgb,measured,units,
                *,stationary,color='red',view='raw',station='241'):
        # Target visibility and pose validity are transient. Wait for new evidence.
        if session!=self.session:self.reset(session)
        if view!='raw' or station!=self.profile['station']:
            self.reset(None)
            return self.status('wrong_camera_view_or_arm')
        if not stationary or not session or placement is None:
            self.samples.clear()
            self.last=None
            self.last_wrist=None
            return self.status('waiting_for_stationary_reference')
        if time is None or not np.isfinite(time) or time<=self.last_time:
            return self.status('stale_sample')
        if placement!=self.placement or time-self.last_time>1.:
            self.samples.clear()
            self.last=None
            self.last_wrist=None
        self.placement=placement
        self.last_time=time
        t=hull(top_rgb,color)
        if t is None:
            self.samples.clear()
            self.last=None
            self.last_wrist=None
            return self.status('need_top')
        if self.last is not None and np.linalg.norm(center(t)-self.last)>5:
            self.reset(session)
            return self.status('stationary_reference_moved')
        self.last=center(t)
        w=hull(wrist_rgb,color,True)
        if w is None:
            return self.status('need_visible_wrist')
        if self.last_wrist is not None and np.array_equal(w,self.last_wrist):
            return self.status('duplicate_wrist')
        self.last_wrist=w
        obs=wrist_reference(w,measured,self.profile,units)
        if obs is None:return self.status('unreliable_wrist_or_state')
        r,p=wrist_pose(measured,self.profile,units)
        self.samples.append((obs[0],w,r,p,t))
        if len(self.samples)<3:return self.status('collecting')
        spread=np.linalg.norm(np.ptp(np.stack([a[3] for a in self.samples]),axis=0))
        if spread<8:return self.status('need_different_wrist_poses')
        point,scatter,fit=joint_reference(self.samples,self.profile)
        if scatter>9 or fit>13:return self.status('inconsistent_wrist')
        # Use a complete view of the cube before the arm starts occluding it.
        contour=self.samples[0][-1]
        if np.max(abs(support(t)-support(contour)))>5:
            return self.status('possible_occlusion')
        result=self.register(session,placement,Anchor(point,contour))
        return dict(result,reference=point.tolist(),scatter_mm=float(scatter),wrist_px=fit)
    def locate(self,session,top_rgb,color='red',*,on_table,view='raw'):
        if session!=self.session or view!='raw':
            self.reset(None)
            return self.status('session_changed')
        if not on_table:return self.status('unknown_height')
        if self.model is None:return self.status('need_reference')
        pixels=hull(top_rgb,color)
        if pixels is None:return self.status('need_top')
        return self.locate_contour(pixels)
    def locate_contour(self,pixels):
        if self.model is None or pixels is None:return self.status('need_reference')
        xy,err=self.model.locate(pixels)
        if not np.isfinite(xy).all() or not np.isfinite(err) or err>3.5:return self.status('outline_mismatch',px=err)
        anchors=np.stack([r.xy for r in self.refs.values()])
        inside=(len(anchors)>=3 and cv2.pointPolygonTest(cv2.convexHull(anchors.astype('f')),
                tuple(xy[:2]),False)>=0)
        checked=len(self.checks)>=2 and max(self.checks.values())<=3 and inside
        return self.status('locally_checked' if checked else 'estimate_only',
                xy_mm=xy[:2].tolist(),px=err,inside=bool(inside))
    def check(self,key,pixels,xy):
        # References must be measured independently of fitting locations.
        if self.model is None or key in self.refs or key in self.checks or pixels is None:return None
        xy=np.asarray(xy,float)
        if xy.shape!=(2,) or not np.isfinite(xy).all():return None
        if any(np.linalg.norm(xy-v)<12 for v in self.check_points.values()):return None
        if any(np.linalg.norm(xy-v.xy)<8 for v in self.refs.values()):return None
        v=self.locate_contour(pixels)
        if 'xy_mm' not in v or not v['inside']:return None
        e=float(np.linalg.norm(xy-np.array(v['xy_mm'])))
        self.checks[key]=e
        self.check_points[key]=xy.copy()
        if not np.isfinite(e) or e>3.:self.model=None
        return e
