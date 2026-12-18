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


def register_left(q, xy):
    # Shoulder pan zero and base yaw are observationally equivalent. Set pan
    # to zero, solve a single effective yaw. A weak prior regularizes roll.
    target = np.c_[xy,np.full(len(xy),30.)]
    prior = np.array([0.,5.,0.,0.,0.,358.,0.,0.])
    def residual(x):
        p = contact(q, np.r_[0.,x[:4]], x[7], x[4:7])
        return p-target
    def cost(x):
        return np.r_[residual(x)[:6].ravel(), (x-prior)/[6.,6.,6.,2.,12.,12.,6.,6.]]
    require(len(q)==8 and np.min(np.ptp(xy[:6],axis=0))>=60 and
            np.ptp(np.sum(np.asarray(q)[:6,1:4],axis=1))>=17, 'spread left XY and vary wrist pitch')
    fit = least_squares(cost, prior, bounds=([-14,-12,-14,-10,-25,330,-14,-15],
                                           [14,18,14,10,25,386,14,15]),
                        loss='soft_l1', x_scale='jac', max_nfev=100)
    x = fit.x
    errors = np.linalg.norm(residual(x),axis=1)
    # A robust solver rescales its Jacobian according to residual size.
    # Check identifiability from physical derivatives only. Keep the
    # independent 3 mm position checks and all parameter bounds unchanged.
    jac=np.stack([((residual(x+v)[:6]-residual(x-v)[:6])/.002).ravel()
                  for v in np.eye(len(x))*.001],axis=1)
    singular = np.linalg.svd(jac,compute_uv=False)
    require(fit.success and not fit.active_mask.any() and singular[-1]>.035 and
            max(errors[:6])<=3 and max(errors[6:])<=3,
            'left registration failed (fit 1-6, validation 7-8) mm '+str(errors.round(2))
            +f', min singular {singular[-1]:.4f}, bound {bool(fit.active_mask.any())}')
    return x, dict(errors_mm=errors.tolist(), min_singular=float(singular[-1]))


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


def solve_sort(profile, right, left, jaws, left_span):
    """Rows consist of an encoder sample and an unoccluded red-block contour.
    Last two placements per arm are strictly excluded from both fits.
    """
    cfg = copy.deepcopy(profile)
    require(cfg['task']=='sort' and len(right)==6 and len(left)==8,'need 6 right + 8 left')
    require(list(left_span)==LEFT_SPANS[cfg['station']], 'verify left motor ranges')
    for rows in [right,left]:
        centers = np.array([top.center(p['uv']) for p in rows])
        require(all(35<r['q'][5]<=100 for r in rows),'open the gripper for fixed finger contacts')
        for i,p in enumerate(centers):
            require(not i or np.linalg.norm(p-centers[:i],axis=1).min()>18,'use distinct locations')
    pts = contact([r['q'] for r in right], cfg['arms']['right']['joint_zero_deg'],
                  cfg['tables']['right'], cfg['bases']['right'])
    require(abs(pts[:,2]-30.).max()<=3, 'right contact Z mismatch')
    refs = [top.Anchor(np.r_[p[:2],0.],r['uv']) for p,r in zip(pts[:4],right)]
    model = top.MeasuredPose(cfg['front_K'],cfg['front_dist']).fit(refs)
    require(model.ok,'Sort top fit failed')
    def locate(rows):
        poses = [model.locate(r['uv']) for r in rows]
        require(all(err<2.5 for _,err in poses),'cube shape residual')
        return np.array([p[:2] for p,_ in poses])
    err = np.linalg.norm(locate(right)-pts[:,:2],axis=1)
    require(err.max()<=3, 'right fit/validation mm '+str(err.round(2)))
    xy = locate(left)
    for points in [pts[:,:2],xy]:
        hull=cv2.convexHull(points[:-2].astype('f'))
        require(all(cv2.pointPolygonTest(hull,tuple(p),True)>=-1. for p in points[-2:]),
                'choose both validation points inside the fitted area')
    x, report = register_left([r['q'] for r in left],xy)
    region = cv2.convexHull(np.vstack([pts[:4,:2],xy[:6]]).astype('f'))[:,0]
    require(cv2.contourArea(region)>10500,'cover more of the middle region')
    jaw, mapping = left_jaw(jaws,left_span[-1])
    cfg['bases']['left'] = x[4:7].tolist()
    cfg['tables']['left'] = float(x[7])
    cfg['arms']['left'] = dict(mapping,joint_zero_deg=[0.,*x[:4].tolist()],joint_sign=[1]*5)
    cfg['jaws']['left'] = jaw
    cfg['spans']['left'] = list(left_span)
    cfg['front_from_base'] = np.c_[model.rot,-model.rot@model.pos/1000].tolist()
    cfg['region_mm'] = region.tolist()
    return cfg, dict(right_mm=err.tolist(),top_px=model.rmse,left=report,
                     effective_left=x.tolist(),holdouts='last two per arm')
