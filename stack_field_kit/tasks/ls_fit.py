"""Passive registration for Lift/Sort. All input angles in degrees, distances in mm."""
import copy

import numpy as np
from scipy.optimize import least_squares

from station241 import arm, j, top, jaw_profile, require, cv2

LEFT_SPANS = {'241': [2555, 2386, 2203, 2280, 4095, 1631],
              '233': [2562, 2385, 2196, 2381, 4095, 1502]}
LEFT_233 = [[1,740,3302,-393,0],[2,848,3233,506,0],[3,855,3051,540,0],
            [4,834,3215,634,0],[5,0,4095,-459,0],[6,1392,2894,26,0]]


def task_profile(profile, task, session):
    cfg = copy.deepcopy(profile)
    require(cfg['station'] == arm.REF['station'] and task in ('lift','sort'), 'wrong station/task')
    cfg.update(task=task, tasks=[task], session=session, bases={'right':[0,0,0]},
               tables={'right':cfg['stack_station']['table_z_mm']},
               jaws={'right':cfg['jaw_profile']}, spans={'right':arm.SPANS.tolist()},
               region_mm=cfg['stack_station']['region_mm'], verified=False)
    return cfg


def contact(q, zero, table, base):
    a = np.asarray(q,float).copy()
    require(a.ndim == 2 and a.shape[1] == 6 and np.isfinite(a).all(), 'invalid contacts')
    a[:,:5] -= np.asarray(zero)+arm.ZERO
    xyz = j.contact(a, np.r_[0.,0.,0.,arm.REF['table']-table])
    return xyz @ top.rz(base[2]).T + [*base[:2],0.]


# One extreme per independent moving run, Dec 16. Only axes 2..5 matter
# for table height and the shoulder-local support plane. No Reset→Check
# samples, no seeded outcomes and no Dec 17 records used to set these.
MOTION = {
    '241': ([[46.06593,-27.20879,76.30769,6.54945],
             [35.42857,-8.83516,72.35165,-10.24176],
             [43.42857,-22.63736,78.94505,-21.23077],
             [35.86813,-9.8022,73.23077,11.64835],
             [27.25275,3.91209,67.25275,46.02198]],
            [[-89.58242,89.45055,70.50549,.04396],
             [-92.48352,92.52747,68.65934,-5.84615],
             [-93.62637,91.03297,70.24176,-1.8022],
             [-93.62637,91.03297,70.06593,-2.15385],
             [-93.53846,90.68132,70.24176,-2.15385]]),
    '233': ([[29.84615,-13.36264,80.74725,41.27473]],
            [[-91.56044,94.06593,69.84615,-.57143]]),
}


def motion_bounds(x):
    # A negative support-plane gap is inconclusive. We use it as weak,
    # one-sided evidence only, never to waive a geometric runtime check.
    floor, folded = MOTION[arm.REF['station']]
    q = np.zeros((len(floor)+len(folded),6))
    q[:,1:5] = np.array(floor+folded)-x[:4]
    q[:,:5] -= arm.ZERO
    g = arm.geometry(q, [0.,0.,0.,arm.REF['table']-x[7]])
    return np.array([g['floor'][:len(floor)].min(),g['gap'][len(floor):].min()])


class FitError(ValueError):
    """Only failed precise estimates can trigger the six-point model."""


class PointError(ValueError):
    """Largest observed residual is a retry suggestion, not a diagnosis."""
    def __init__(self, message, errors):
        self.point = int(np.argmax(errors))+1
        super().__init__(f'{message} {np.round(errors,2)}. Inspect point {self.point}.')


class FitPointError(PointError,FitError):
    """Recoverable point residual, unlike a failed height or contour check."""


def register_left(q, xy, *, history=True, use_motion=True):
    # Shoulder pan zero and base yaw are observationally equivalent. Set pan
    # to zero, solve a single effective yaw. A weak prior regularizes roll.
    target = np.c_[xy,np.full(len(xy),30.)]
    prior = np.array([0.,5.,0.,0.,0.,358.,0.,0.])
    if history:
        prior[7]=arm.REF['table']
    def residual(x):
        p = contact(q, np.r_[0.,x[:4]], x[7], x[4:7])
        return p-target
    n = len(q)-2
    def cost(x):
        base = np.r_[residual(x)[:n].ravel(), (x-prior)/[6.,6.,6.,2.,12.,12.,6.,2.5 if history else 6.]]
        if not history or not use_motion:
            return base
        # Unknown flex, mounting and incomplete contact labels. Limit
        # leverage even for a gross disagreement with the current session.
        penalty = np.minimum(motion_bounds(x)+[2.,1.],0.)/[5.,3.]
        weight = 1. if arm.REF['station']=='241' else .5
        return np.r_[base,weight*penalty]
    require(n in (4,6) and len(xy)==len(q) and np.min(np.ptp(xy[:n],axis=0))>=60 and
            np.ptp(np.sum(np.asarray(q)[:n,1:4],axis=1))>=17, 'spread left XY and vary wrist pitch')
    fit = least_squares(cost, prior, bounds=([-14,-12,-14,-10,-25,330,-14,-15],
                                           [14,18,14,10,25,386,14,15]),
                        loss='soft_l1', x_scale='jac', max_nfev=100)
    x = fit.x
    errors = np.linalg.norm(residual(x),axis=1)
    # A robust solver rescales its Jacobian according to residual size.
    # Check identifiability from physical derivatives only. Keep the
    # independent 3 mm position checks and all parameter bounds unchanged.
    jac=np.stack([((residual(x+v)[:n]-residual(x-v)[:n])/.002).ravel()
                  for v in np.eye(len(x))*.001],axis=1)
    singular = np.linalg.svd(jac,compute_uv=False)
    if not (fit.success and not fit.active_mask.any() and singular[-1]>.035):
        raise FitError(f'left registration geometry weak, min singular {singular[-1]:.4f}, '
                       f'bound {bool(fit.active_mask.any())}. Vary wrist roll and pitch at the corners.')
    if max(errors)>3:
        raise FitPointError(f'left registration (fit 1-{n}, validation {n+1}-{n+2}) mm',errors)
    return x, dict(errors_mm=errors.tolist(), min_singular=float(singular[-1]),
                   history=history and use_motion, motion_floor_plane_mm=motion_bounds(x).tolist())


def left_jaw(samples, span):
    empty, held = np.asarray(samples[:2]), np.asarray(samples[2:])
    e, w = float(np.median(empty)), float(np.median(held))
    slope = span*360/4095/100
    require(len(samples)==4 and 15 < (w-e)*slope < 38, 'left block width inconsistent')
    profile = jaw_profile(empty,held, max(e, w-6.5), min(98., w+16))
    # The measured hard stop is taken as -8 degrees. Static block readings
    # constrain the acceptance band, not the absolute motor zero.
    low = e-2/slope
    high = min(100., low+110/slope)
    require(0<=low<profile['close'] and profile['approach']<=high,'left stroke')
    return profile, dict(gripper_percent=[low, high],
                         gripper_rad=np.deg2rad([-10,-10+(high-low)*slope]).tolist())


def solve_sort(profile, right, left, jaws, left_span, *, recover=True, reuse=False):
    """Prefer the exact four-point fit, including its two untouched test points."""
    try:
        return _solve(profile,right,left,jaws,left_span,False,reuse)
    except ValueError as exc:
        if not (recover and len(left)==6 and isinstance(exc,FitError)):
            raise
        try:
            cfg,report=_solve(profile,right,left,jaws,left_span,True,reuse)
        except (ValueError,np.linalg.LinAlgError) as why:
            # Point suggestion comes from the failing fit. Keep the precise
            # diagnostic for review, never present the rough fit as a pass.
            why.args=(f'{why} Initial fit: {exc}',)
            raise why from exc
        report['first_failure']=str(exc)
        return cfg,report


def _solve(profile, right, left, jaws, left_span, noisy, reuse):
    """Rows consist of an encoder sample and an unoccluded red-block contour.
    Precise mode holds out the final two points. Recovery uses all six.
    """
    cfg = copy.deepcopy(profile)
    shared = len(left)==6
    require(cfg['task']=='sort' and ((reuse and shared and len(right)==4) or
            (not reuse and len(right)==6 and len(left) in (6,8))),'wrong contact count')
    if shared:
        require(all(np.array_equal(a['uv'],b['uv']) for a,b in zip(right,left)),
                'shared contacts require one common photo per pair')
    require(list(left_span)==LEFT_SPANS[cfg['station']], 'verify left motor ranges')
    for rows in [right,left]:
        centers = np.array([top.center(p['uv']) for p in rows])
        require(all(35<r['q'][5]<=100 for r in rows),'open the gripper for fixed finger contacts')
        for i,p in enumerate(centers):
            require(not i or np.linalg.norm(p-centers[:i],axis=1).min()>18,'use distinct locations')
    pts = contact([r['q'] for r in right], cfg['arms']['right']['joint_zero_deg'],
                  cfg['tables']['right'], cfg['bases']['right'])
    if abs(pts[:,2]-30.).max()>3:
        raise PointError('right contact Z error mm',abs(pts[:,2]-30.))
    refs = [top.Anchor(np.r_[p[:2],0.],r['uv']) for p,r in zip(pts[:4],right)]
    if reuse:
        from station241 import review_camera
        model=review_camera(cfg)
        model.ok=True
        # The right checks are independent of the saved fit. Never let the
        # left base or a new camera fit absorb a moved mount.
        extra=dict(method='fixed-top',camera_folds=np.zeros((6,6,2)))
    elif noisy:
        from ls_noise import fit_camera
        model,extra=fit_camera(cfg,right,pts)
    else:
        model = top.MeasuredPose(cfg['front_K'],cfg['front_dist']).fit(refs)
    if not model.ok:
        raise FitError('Sort top fit failed')
    def locate(rows):
        poses = [model.locate(r['uv']) for r in rows]
        if not all(err<2.5 for _,err in poses):
            raise PointError('cube shape residual px',[err for _,err in poses])
        return np.array([p[:2] for p,_ in poses])
    if reuse:
        xy=locate(left)
        centers=xy[:4]
        model.rmse=float(np.sqrt(np.mean([model.locate(r['uv'])[1]**2 for r in left])))
    else:
        centers = locate(right)
        xy = centers if shared else locate(left)
    err = np.linalg.norm(centers-pts[:,:2],axis=1)
    if reuse:
        residual=centers-pts[:,:2]
        # Four noisy touches. Test the common translation separately so a
        # coherent bias cannot hide behind the per-touch noise allowance.
        if (err.max()>7 or np.mean(err**2)>3.7**2 or
                np.linalg.norm(residual.mean(axis=0))>3.):
            raise PointError('top disagreement mm, check mount or redo',err)
        if not np.isfinite(residual).all():
            raise ValueError('invalid right reference')
    elif noisy:
        from ls_noise import check_error
        check_error('right refined contact mm',err,7.,3.7)
    elif err.max()>3:
        raise FitPointError('right fit/validation mm',err)
    for points in ([xy] if reuse else [pts[:,:2],xy]):
        hull=cv2.convexHull(points[:-2].astype('f'))
        outside = [-cv2.pointPolygonTest(hull,tuple(p),True) for p in points[-2:]]
        if max(outside)>1.:
            raise PointError('validation outside fitted area mm',np.r_[np.zeros(len(points)-2),outside])
    if reuse and not noisy:
        precise,validation=register_left([r['q'] for r in left],xy,history=True)
        # Keep the independent validation of the four-corner estimate.
        # Only then pool the two interior measurements, with influence tests.
        from ls_noise import fit_left
        try:
            refined,metrics=fit_left(cfg,left,xy,extra)
        except (ValueError,np.linalg.LinAlgError):
            refined,metrics=precise,validation
        if max(metrics['errors_mm'])<=3:
            x,report=refined,metrics
        else:
            x,report=precise,validation
        if report is not validation:
            report.update(four_corner_check=validation,refit='all six, no independent final holdout',
                          spread_mm=extra['left_spread_mm'],omitted_mm=extra['left_omitted_mm'])
    elif noisy:
        from ls_noise import fit_left
        x, report = fit_left(cfg,left,xy,extra)
    else:
        x, report = register_left([r['q'] for r in left],xy,history=shared)
    region = cv2.convexHull((xy[:4] if reuse else np.vstack([pts[:4,:2],xy[:-2]])).astype('f'))[:,0]
    if reuse:
        require(len(region)==4,'need four outer corners')
    require(cv2.contourArea(region)>10500,'cover more of the middle region')
    jaw, mapping = left_jaw(jaws,left_span[-1])
    cfg['bases']['left'] = x[4:7].tolist()
    cfg['tables']['left'] = float(x[7])
    cfg['arms']['left'] = dict(mapping,joint_zero_deg=[0.,*x[:4].tolist()],joint_sign=[1]*5)
    cfg['jaws']['left'] = jaw
    cfg['spans']['left'] = list(left_span)
    if not reuse:
        cfg['front_from_base'] = np.c_[model.rot,-model.rot@model.pos/1000].tolist()
    cfg['region_mm'] = region.tolist()
    return cfg, dict(right_mm=err.tolist(),top_px=model.rmse,left=report,
                     effective_left=x.tolist(),holdouts='six point influence check' if noisy else
                     ('before refit only' if 'refit' in report else 'last two left' if reuse else 'last two per arm'),
                     **(dict(top_source='unchanged',mean_offset_mm=residual.mean(axis=0).tolist()) if reuse else {}),
                     **({'recovery':extra} if noisy else {}))
