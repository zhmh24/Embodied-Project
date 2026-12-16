"""Field-only Stack table calibration. RGB only. Never opens the camera or the arm.

The tape pattern alone is symmetric. A measured right-base registration and
known image orientation are prerequisites. A new camera position is proposed
offline, then checked on every new episode against the approved station pose.
"""
import cv2
import numpy as np

from track1.stack_v2 import Rectifier, extrinsics, intrinsics
from track1.table_alignment import align_table
from track1.front_cube import FrontCubeLocator

# Inner opening, not the centers of the 18 mm tape stripes.
INNER = np.array([[.150,.101,0],[.150,.257,0],[.314,.257,0],[.314,.101,0]])
DEFAULT_RECT = np.array([[330.,0.,320.],[0.,330.,240.],[0.,0.,1.]])


def openings(gray):
    """Find the central white region. Bound the orientation and reject cropped edges."""
    h, w = gray.shape
    light = np.percentile(gray[::6, ::6], 88)
    if light < 90:
        return
    for level in (.68, .76, .57, .83):
        area = cv2.morphologyEx((gray >= level*light).astype('uint8'), cv2.MORPH_OPEN,
                                np.ones((7,7), 'uint8'))
        contours, _ = cv2.findContours(area, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x,y,a,b = cv2.boundingRect(cnt)
            if (min(x,y,w-x-a,h-y-b) < 3 or not 90 < min(a,b) or max(a,b)>390
                    or not .65 < a/b < 1.45 or cv2.contourArea(cnt)<a*b*.67
                    or abs(x+a/2-w/2)>w*.175 or abs(y+b/2-h/2)>h*.24):
                continue
            pts = cv2.approxPolyDP(cv2.convexHull(cnt), .04*cv2.arcLength(cnt,True), True).reshape(-1,2)
            if len(pts)!=4:
                continue
            top,bottom = np.split(pts[np.argsort(pts[:,1])],2)
            quad = np.r_[top[np.argsort(top[:,0])],bottom[np.argsort(-bottom[:,0])]].astype(float)
            if np.min(np.linalg.norm(quad-np.roll(quad,1,axis=0),axis=1))>.60*min(a,b):
                yield quad


def interior(gray, quad, k, dist):
    """Refine inner edges in undistorted coordinates, excluding the corners."""
    lines=[]
    for p,q in zip(quad,np.roll(quad,-1,axis=0)):
        v=q-p
        u=np.array([-v[1],v[0]])/np.linalg.norm(v)
        pts=p+np.linspace(.12,.88,35)[:,None]*v
        radius=round(np.clip(np.linalg.norm(v)*.085,10,24))
        s=np.arange(-radius,radius+1)
        grid=pts[:,None,:]+s[None,:,None]*u
        scan=cv2.remap(gray,grid.astype('float32'),None,cv2.INTER_LINEAR).astype(float)
        grad=scan[:,2:]-scan[:,:-2]
        idx=np.argmax(grad,axis=1)
        good=grad[np.arange(len(pts)),idx]>42
        if good.sum()<20:
            raise ValueError("Weak or obstructed tape boundary")
        uv=pts[good]+s[1:-1][idx[good],None]*u
        xy=cv2.undistortPoints(uv.reshape(-1,1,2),k,dist,P=k).reshape(-1,2)
        dx,dy,x,y=cv2.fitLine(xy,cv2.DIST_HUBER,0,.01,.01).ravel().astype(float)
        line=np.array([-dy,dx,dy*x-dx*y])
        if np.percentile(abs(xy@line[:2]+line[2]),75)>2.2:
            raise ValueError("Bad edge fit")
        lines.append(line)
    corners=np.cross(np.roll(lines,1,axis=0),lines)
    if np.min(abs(corners[:,2])) < .5:
        raise ValueError("Ambiguous tape intersection")
    return corners[:,:2]/corners[:,2,None]


def propose(rgb, camera, *, center_xy=(.232,.179)):
    """Return a candidate only. Check the actual base, K/D and an independent landmark."""
    k=intrinsics(camera['front_K'])
    dist=np.asarray(camera['front_dist'],dtype=float)
    if dist.shape!=(5,) or not np.isfinite(dist).all():
        raise ValueError("Expected five distortion coefficients")
    rect=intrinsics(camera.get('rectified_K',DEFAULT_RECT))
    if rgb.shape!=(480,640,3) or rgb.dtype!=np.uint8:
        raise ValueError("Use the raw 640x480 RGB frame")
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    im=Rectifier(k,dist,rect)(rgb)
    # The current policy's align_table uses fixed right-base coordinates.
    if not np.allclose(center_xy,(.232,.179),atol=1.e-6,rtol=0):
        raise ValueError("Measure the right-base tape layout first. This model assumes the course pattern.")
    fits=[]
    for quad in openings(gray):
        try:
            uv=interior(gray,quad,k,dist)
            ok,r,t=cv2.solvePnP(INNER,uv,k,None,flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok:
                continue
            pose=np.c_[cv2.Rodrigues(r)[0],t]
            ctr=-pose[:,:3].T@pose[:,3]
            residual=np.linalg.norm(cv2.projectPoints(INNER,r,t,k,None)[0].reshape(-1,2)-uv,axis=1)
            if (not .25<ctr[2]<.70 or pose[2,2]>-.8 or pose[0,1]<.78 or pose[1,0]<.78
                    or max(residual)>3.5):
                continue
            loc,record=align_table(FrontCubeLocator(rect,pose),im)
            score=record.get('after_px',record['before_px'])
            fits.append((score,loc.world_to_camera,record))
        except (ValueError,cv2.error,np.linalg.LinAlgError):
            continue
    if not fits:
        raise ValueError("No verified four-edge table. Restore the camera or measure a fresh profile.")
    _,best,report=min(fits,key=lambda f:f[0])
    check=np.array([[.164,-.06,.03],[.3,.07,.03],[.23,.18,.0]])
    def project(T):
        return FrontCubeLocator._project(check,rect,T)
    if any(np.linalg.norm(project(t)-project(best),axis=1).max()>5 for _,t,_ in fits):
        raise ValueError("Inconsistent candidate table poses")
    C=-best[:,:3].T@best[:,3]
    return dict(front_from_base=best.tolist(),rectified_K=rect.tolist()),dict(
        center_mm=(C*1000).round(2).tolist(),candidates=len(fits),**report)
