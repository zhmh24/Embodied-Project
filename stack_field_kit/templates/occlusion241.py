"""Limited recovery of one cube corner hidden by the folded gripper in a top frame."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from station241 import top

def silhouette_mask(c,q,model):
    mask=np.zeros((480,640),np.uint8)
    for m,vertices in zip(c.fold.transforms(q),(c.fold.fixed,c.fold.moving)):
        xyz=1000*(vertices@m[:3,:3].T+m[:3,3])
        high=xyz[xyz[:,2]>30.]
        if len(high)<3:continue
        if np.min((high-model.pos)@model.rot[2])<10:return None
        pixels=np.rint(model.project(high)).astype('i')
        cv2.fillConvexPoly(mask,cv2.convexHull(pixels),1)
    return mask

def recover(model,observed,seed,mask):
    if mask is None:return None
    target=top.support(observed)
    def residual(x):
        return top.support(model.project(top.cube(x)))-target
    robust=least_squares(residual,seed,loss='cauchy',f_scale=.8,max_nfev=30)
    if not robust.success:return None
    visible=robust.fun<3.
    if not 24<=visible.sum()<=30:return None
    # The segmented edge lies about half to one pixel inside the silhouette.
    fit=least_squares(lambda x:residual(x)[visible]-.75,robust.x,max_nfev=25)
    if not fit.success or np.linalg.norm(fit.x[:2]-seed[:2])>2.0:return None
    projected=model.project(top.cube(fit.x))
    if (projected.min()<4 or np.min([640,480]-projected)<4):return None
    area=cv2.contourArea(cv2.convexHull(projected.astype('f')))
    if area<225 or not .85<=cv2.contourArea(observed.astype('f'))/area<=1.05:return None
    err=residual(fit.x)
    missing=err>3.
    if not 2<=missing.sum()<=8 or np.count_nonzero(missing!=np.roll(missing,1))!=2:return None
    if (err.min()<-1.5 or err.max()>min(12.,.25*np.sqrt(area))
            or np.mean((err[~missing]-.75)**2)>1.0):return None
    ids=np.argmax(projected@top.DIRECTIONS[:,missing],axis=0)
    px=np.rint(projected[ids]).astype('i')
    if not mask[px[:,1],px[:,0]].all():return None
    return fit.x

def enable(impl,q,ctx):
    c=impl.controller
    loc=c.locator
    loc.startup_retry=None
    if not c.fold or impl.backend.phase!='ready' or c.fold.start is not None:return
    if not c.fold.valid(q):return
    def retry(model,uv,pose,color):
        if impl.backend.phase!='ready' or c.fold.start is not None:return None
        if ctx.get('checked') is not None and not ctx.get('partial'):return None
        candidate=recover(model,uv,pose,silhouette_mask(c,q,model))
        if candidate is None:return None
        prior=ctx.get('partial')
        if prior and (prior['color']!=color or np.linalg.norm(candidate[:2]-prior['xy_mm'])>2.):return None
        if not prior:
            ctx['partial']=dict(color=color,xy_mm=candidate[:2].tolist())
            c._log('startup_corner',color=color)
        return candidate[:2]*.001
    loc.startup_retry=retry
