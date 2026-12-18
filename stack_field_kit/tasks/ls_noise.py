"""Six shared Sort placements, treating manual XY as noisy measurements.

Distances in millimetres. Only invoked after the precise survey rejects.
No simulator state, seeds, images from other sessions or motion commands.
"""
import numpy as np
from scipy.optimize import least_squares
from station241 import arm, top, require
from ls_fit import contact, motion_bounds, PointError


def check_error(label, errors, worst, rms):
    errors=np.asarray(errors)
    if (not np.isfinite(errors).all() or max(errors)>worst or
            np.mean(errors**2)>rms**2):
        raise PointError(label,errors)


def spread(rows):
    # Jackknife standard error of a vector, including any unstable omissions.
    a=np.array(rows)
    return np.sqrt((len(a)-1)*np.mean(np.sum((a-a.mean(0))**2,axis=-1),axis=0))


def fit_camera(cfg,rows,pts):
    model=top.Pose(cfg['front_K'],cfg['front_dist'])
    uv=[r['uv'] for r in rows]
    center=np.array([top.center(v) for v in uv])
    rays=model.rays(center)[:,::-1]
    xy=pts[:,:2]
    # Initialize from measured pairs. The offset and heading extraction below
    # are shared by all folds, so these are conditional influence checks,
    # not six independent validation sets.
    lo=[-np.inf,-np.inf,220.,-28,-28,-30]
    hi=[np.inf,np.inf,720.,28,28,30]
    init=np.r_[(xy-rays*405).mean(0),420.,0.,0.,0.]
    def cost(x):
        model.assign(x)
        return (model.project(np.c_[xy,np.full(6,15.)])-center).ravel()
    fit=least_squares(cost,init,bounds=(lo,hi),loss='soft_l1',f_scale=3.)
    require(fit.success and not fit.active_mask.any(),'Sort camera outside bounds')
    model.assign(fit.x)
    # Estimate per-cube headings and the offset of the silhouette bbox from
    # the projected geometric centre. Keep width/shape independent of touch.
    objects=np.array([model.locate(v)[0] for v in uv])
    offsets=np.stack([top.cube(o)-[o[0],o[1],15.] for o in objects])
    target=np.stack([top.support(v) for v in uv])
    rays=model.rays(model.project(np.c_[objects[:,:2],np.full(6,15.)]))
    ray=np.c_[rays,np.ones(len(rays))]
    def predict(x):
        model.assign(x)
        d=ray@model.rot
        p=model.pos+(15.-model.pos[2])*d/d[:,2:]
        v=model.project((offsets+p[:,None]).reshape(-1,3)).reshape(6,8,2)
        ds=(v@top.DIRECTIONS).max(1)-target
        # First harmonic is a translation of the entire contour.
        shift=ds@top.DIRECTIONS.T*(2./top.DIRECTIONS.shape[1])
        dxy=(p[:,:2]-xy)/2.
        shape=(ds-shift@top.DIRECTIONS)/2.
        return p[:,:2],np.c_[dxy,shape]
    def solve(mask,start):
        def residual(x):
            _,r=predict(x)
            return np.r_[r[mask].ravel(),x[3:5]/15.]
        a=least_squares(residual,start,bounds=(lo,hi),loss='soft_l1',f_scale=1.6,
                        x_scale='jac',max_nfev=40)
        require(a.success and not a.active_mask.any(),'Sort camera resampling unstable')
        return a.x
    all_rows=np.arange(6)
    x=solve(all_rows,fit.x)
    variation=[]
    for i in all_rows:
        t=solve(all_rows!=i,x)
        variation.append(predict(t)[0])
    loc,res=predict(x)
    errors=np.linalg.norm(loc-xy,axis=1)
    omitted=np.array([a[i] for i,a in enumerate(variation)])
    leave=np.linalg.norm(omitted-xy,axis=1)
    check_error('right contact deviations mm',errors,7.,3.7)
    check_error('right leave-one-out mm',leave,9.,4.7)
    check_error('camera influence mm',spread(variation),3.5,2.6)
    model.rmse=float(np.sqrt(np.mean((res[:,2:]*2.)**2)))
    model.ok=model.rmse<1.6
    return model,dict(method='shared-six',right_omitted_mm=leave.tolist(),
                      camera_spread_mm=spread(variation).tolist(),
                      camera_folds=(np.array(variation)-loc).tolist())


def fit_left(cfg,rows,xy,extra):
    q=np.array([r['q'] for r in rows])
    require(np.min(np.ptp(xy[:4],axis=0))>=60 and np.ptp(q[:4,1:4].sum(1))>=17,
            'spread left XY and vary wrist pitch')
    station=cfg['station']
    # Nominal assembly spacing, effective yaw, and same-station deck model.
    prior=np.array([0.,5.,0.,0.,0.,358.,0.,arm.REF['table']])
    scale=[6.,6.,6.,2.,4.,4.,6.,2.5]
    # With the overhead frame locked, 233 has just one archived motion
    # constraint. Regularize the in-plane mounting translation to avoid
    # absorbing a shared hand-centering error into the left base.
    if station=='233' and extra.get('method')=='fixed-top':
        scale[4:6]=[2.5,2.5]
    history_weight={'241':1.,'233':.5}[station]
    bounds=([-14,-12,-14,-10,-25,330,-14,-15],[14,18,14,10,25,386,14,15])
    def world(x):
        return contact(q,np.r_[0.,x[:4]],x[7],x[4:7])
    def solve(target,mask,start):
        def cost(x):
            e=world(x)-np.c_[target,np.full(6,30.)]
            historical=np.minimum(motion_bounds(x)+[2.,1.],0.)/[5.,3.]
            return np.r_[(e[mask]/[2.,2.,1.]).ravel(),(x-prior)/scale,
                         historical*history_weight]
        fit=least_squares(cost,start,bounds=bounds,x_scale='jac',loss='soft_l1',
                          f_scale=1.6,max_nfev=75)
        require(fit.success and not fit.active_mask.any(),'left model at bound')
        return fit.x
    indices=np.arange(6)
    x=solve(xy,indices,prior)
    jac=np.stack([((world(x+v)-world(x-v))/.002).ravel() for v in np.eye(8)*.001],axis=1)
    singular=np.linalg.svd(jac,compute_uv=False)[-1]
    require(singular>.035,'weak left geometry, vary pitch and roll')
    target=np.c_[xy,np.full(6,30.)]
    e=world(x)-target
    check_error('left registration Z mm',abs(e[:,2]),3.,1.6)
    check_error('left registration XY mm',np.linalg.norm(e[:,:2],axis=1),7.,3.8)
    folds=np.array(extra.pop('camera_folds'))
    deviations=[]
    errors=[]
    for i in indices:
        xi=solve(xy+folds[i],indices!=i,x)
        diff=world(xi)-world(x)
        diff[:,:2]-=folds[i]
        deviations.append(diff)
        errors.append(np.linalg.norm(e[i]+diff[i]))
    check_error('left registration leave-one-out mm',errors,10.,5.6)
    check_error('left influence mm',spread(deviations),4.5,3.2)
    extra.update(left_omitted_mm=errors,left_spread_mm=spread(deviations).tolist(),
                 history_weight=history_weight)
    return x,dict(errors_mm=np.linalg.norm(e,axis=1).tolist(),min_singular=float(singular),
                  history=True,motion_floor_plane_mm=motion_bounds(x).tolist())
