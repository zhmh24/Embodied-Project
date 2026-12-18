"""Estimate geometry anew from a raw Check or Run frame. Never activate a survey."""
import numpy as np
import cv2

from first_run import station_prior
from station241 import PRIORS, arm, COURSE_URDF, review_camera, top, require
from track1.field_table import DEFAULT_RECT, propose
from track1.stack_v2 import Rectifier
from track1.table_alignment import LINES, _samples, align_table
from track1.front_cube import FrontCubeLocator


def stripe_pair(dark):
    """Fit two long stripe centerlines from scan lines away from broken corners."""
    h, w = dark.shape
    points = []
    for y in range(1, h, 4):
        edges = np.flatnonzero(np.diff(np.r_[False, dark[y], False].astype('i')))
        for a,b in edges.reshape(-1,2):
            if 9 <= b-a <= 21 and 0 < a and b < w:
                points.append((.5*(a+b), y+.5))
    pts = np.asarray(points)
    lines = []
    for _ in range(2):
        require(len(pts)>=16, 'Insufficient stripe support')
        best = None
        for slope in np.linspace(-.25,.25,51):
            intercepts = pts[:,0] - slope*(pts[:,1]-h/2)
            hist = np.bincount(np.clip(np.rint(intercepts).astype(int),0,w-1),minlength=w)
            votes = np.convolve(hist,[1,1,1,1,1],mode='same')
            peak = int(np.argmax(votes))
            if best is None or votes[peak]>best[0]:
                best = votes[peak], abs(intercepts-peak)<=2.6
        mask = best[1]
        require(mask.sum()>=16 and np.ptp(pts[mask,1])>=80, 'Short stripe')
        m,c = np.polyfit(pts[mask,1],pts[mask,0],1)
        lines.append(np.array([1.,-m,-c]))
        pts = pts[abs(pts[:,0]-m*pts[:,1]-c)>10.]
    return sorted(lines,key=lambda l: -l[2]-l[1]*h/2)


def broken_outline(rgb,camera):
    # Uses the same physical registration as propose(), without needing any
    # connected white quadrilateral. Verify the candidate on all four stripes.
    k = DEFAULT_RECT
    im = Rectifier(np.asarray(camera['front_K']),camera['front_dist'],k)(rgb)
    gray = im.max(axis=2)
    dark = gray < np.clip(.61*np.percentile(gray[::8,::8],90),65.,155.)
    left,right = stripe_pair(dark)
    upper,lower = [l[[1,0,2]] for l in stripe_pair(dark.T)]
    corners = np.cross([left,right,right,left],[upper,upper,lower,lower])
    require(np.min(abs(corners[:,2]))>.5,'Degenerate stripe intersections')
    uv = corners[:,:2]/corners[:,2:]
    require(np.isfinite(uv).all() and np.all(abs(uv.mean(0)-[320,240])<[110,110])
            and np.all(np.linalg.norm(uv-np.roll(uv,1,axis=0),axis=1)>75),
            'Unexpected stripe geometry')
    world = np.array([[.141,.092,0],[.141,.266,0],[.323,.266,0],[.323,.092,0]])
    ok,r,t=cv2.solvePnP(world,uv,k,None)
    require(ok,'Stripe pose fit failed')
    rot=cv2.Rodrigues(r)[0]
    height=(-rot.T@t)[2,0]
    err=np.linalg.norm(cv2.projectPoints(world,r,t,k,None)[0][:,0]-uv,axis=1)
    require(.25<height<.70 and rot[2,2]<-.8 and rot[0,1]>.78 and rot[1,0]>.78
            and max(err)<=3.5,'Inconsistent stripe intersections')
    locator,_=align_table(FrontCubeLocator(k,np.c_[rot,t]),im)
    return locator.world_to_camera


def stripe_evidence(rgb, camera):
    # Score stripe samples excluded from the pose correction in desk millimetres.
    k = DEFAULT_RECT
    pose = np.asarray(camera['front_from_base'])
    image = Rectifier(np.asarray(camera['front_K']), camera['front_dist'], k)(rgb)
    hits = _samples(image, k, pose, wide=True)
    inverse = np.linalg.inv(k @ pose[:, [0, 1, 3]])
    errors = []
    for i, line in enumerate(LINES):
        points = hits[(hits[:, 0] == i) & (hits[:, 1] == 1), 2:]
        if len(points) < 3:
            continue
        xy = points @ inverse.T
        xy /= xy[:, 2:]
        errors.append(float(np.percentile(abs(xy @ line), 90) * 1000))
    return errors


def grid(camera):
    pose = np.asarray(camera['front_from_base'])
    return (DEFAULT_RECT @ pose[:, [0, 1, 3]])


def camera_drift_mm(previous, current):
    # Compare where rays through the working regions intersect the desk.
    xy = np.array([[x, y, 1.] for x in (.15, .314) for y in (-.083, .092, .266, .441)])
    moved = np.linalg.solve(grid(current), grid(previous) @ xy.T).T
    drift = 1000*np.linalg.norm(moved[:, :2]/moved[:, 2:] - xy[:, :2], axis=1)
    require(np.isfinite(drift).all(), 'Invalid camera projection')
    return float(np.max(drift))


def known_blocks(rgb, camera, known):
    # Explicit placement references take precedence over assuming a stable camera.
    model = review_camera(camera)
    positions = np.asarray(known, float).reshape(2, 2)
    require(np.linalg.norm(positions[0]-positions[1]) >= 60, 'Separate references by at least 60 mm')
    errors = []
    for color, xy in zip(('red','green'), positions):
        uv = top.hull(rgb, color)
        require(uv is not None, f'Need a visible {color} reference')
        point, err = model.locate(uv)
        require(err <= 3., f'Unclear {color} reference contour')
        errors.append(float(np.linalg.norm(point[:2]-xy)))
    require(max(errors) <= 3., f'Saved pose conflicts with reference centers in mm {errors}')
    return errors


def register(project, rgb, trace, known=None, previous=None):
    require(rgb.shape == (480, 640, 3) and rgb.dtype == np.uint8, 'Need raw 640x480 front RGB')
    camera = {k: PRIORS[k] for k in ('front_K', 'front_dist', 'rectified_K')}
    saved = None
    try:
        live, _ = propose(rgb, dict(camera, rectified_K=DEFAULT_RECT))
        camera['front_from_base'] = live['front_from_base']
        source = 'live_tape'
    except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
        trace.log('tape_unavailable', reason=str(exc))
        # An outline can fail while individual stripes remain visible.
        try:
            camera['front_from_base'] = broken_outline(rgb,camera)
            source = 'live_stripes'
        except (ValueError, cv2.error, np.linalg.LinAlgError) as err:
            trace.log('stripe_fit_unavailable', reason=str(err))
            # Both launchers check the device binding before passing the Check map.
            # Prefer today's successful live fit to historical station corners.
            if previous is not None and previous.get('registration_source') in ('live_tape','live_stripes'):
                camera['front_from_base'] = previous['front_from_base']
                source = 'check_view'
                trace.log('camera_fallback',source=source,origin=previous['registration_source'],live_verified=False)
            else:
                saved = station_prior(project)
                require('front_from_base' in saved, 'No live map or saved front corners. Use enhanced calibration.')
                camera['front_from_base'] = saved['front_from_base']
                camera['saved_view'] = dict(origin=saved['front_source'], station=arm.REF['station'],
                                            residual_px=saved['corner_residual_px'])
                source = 'live_stripes'
    # These residuals describe the fit, not the feasibility of a trajectory.
    # Keep the actual values, including outliers, for post-run diagnosis.
    stripes = stripe_evidence(rgb, camera)
    require(np.isfinite(stripes).all() and all(d >= 0 for d in stripes), 'Invalid stripe residual')
    good = sum(d <= 3. for d in stripes)
    errors = stripes
    if known is not None:
        errors = known_blocks(rgb, camera, known)
        source = 'known_blocks'
    elif saved is not None:
        # Corner reprojection only tests the stored geometry. It does not
        # establish that the camera is still in that position today.
        if good < 3 or good < len(stripes):
            source = 'saved_corners'
            trace.log('camera_fallback',source=source,live_verified=False,**camera['saved_view'])
            print('Using saved front camera. Current placement unverified.',flush=True)
    drift = camera_drift_mm(previous, camera) if previous is not None else None
    warnings = []
    if good < len(stripes):
        warnings.append('stripe_disagreement')
    if known is None and saved is None and good < 3:
        warnings.append('weak_stripe_support')
    if drift is not None and drift > 4:
        warnings.append('registration_drift')
    if warnings:
        camera['camera_warnings'] = warnings
        trace.log('camera_quality_warning', source=source, warnings=warnings,
                  stripe_errors_mm=stripes, drift_mm=drift)
        print('Camera estimate uncertain.', source, warnings, 'stripe mm', stripes, 'drift mm', drift, flush=True)
    camera['registration_source'] = source
    trace.log('live_registration', source=source, projection_errors_mm=errors,
              drift_mm=drift,
              saved_view=camera.get('saved_view'),
              front_from_base=camera['front_from_base'])
    return camera, source, errors


def stack_config(project, rgb, meta, trace, known, previous):
    camera, source, errors = register(project, rgb, trace, known, previous)
    prior = station_prior()
    close, opened = prior['jaw']['targets']
    width = prior['jaw']['held_width_pct']
    require(close+5 < width < opened-5, 'Station gripper prior is inconsistent')
    # Projection may come from a historical view. Keep that provenance
    # separate from any future survey of the physical setup.
    return dict(camera, domain='live_estimate', station=arm.REF['station'], tasks=['stack'],
                arms=prior['arms'], encoder_spans={'right': prior['encoder_spans']},
                calibration_ids={'right_arm':'so101_rf'}, urdf=str(COURSE_URDF),
                wrist_source='station_prior', wrist_K=PRIORS['wrist_K'],
                wrist_from_tip=PRIORS['wrist_from_tip'], stack_mode='geometry',
                visual_feedback=True, cross_view=True, auto_table=True, rigid_tracking=True,
                geometry_recovery=dict(active_view=True, grip_evidence=True, seat_confirmation=True),
                geometry_calibration=dict(front=False, multi_view=True, table_height=True),
                jaw_profile=dict(width=width, band=[width-1.05, width+1.05], close=close,
                                 approach=opened, release=opened, settle_steps=9),
                stack_field=dict(color=True, fresh_frames=True, jaw_key=arm.REF['signature'][5][1:4]),
                stack_station=dict(station=arm.REF['station'], session=meta['session'], view='raw',
                                   verified=False, low_start=True, table_z_mm=prior['table_z_mm'],
                                   region_mm=[[150,-83],[314,-83],[314,83],[150,83]],
                                   source=source, projection_errors_mm=errors))
