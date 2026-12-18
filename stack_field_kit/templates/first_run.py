"""Read-only Stack geometry from station priors, raw pixels and measured joints."""
import json
from station241 import (HERE, arm, PRIORS, COURSE_URDF, StationLocator, FrontFrame,
                        review_camera, require, cv2, np, j)
from track1.field_table import INNER, DEFAULT_RECT, propose
from track1.stack_v2 import ConsoleStack
from track1.stack_startup import FoldedStart
from track1.console_policy import ArmMap
from track1.arm_spec import TARGET_DELTA_LIMIT
from track1.kinematics import UrdfKinematics
from joint_units import SINGLE_LIMITS_DEG


def from_corners(observed):
    # camera_views.json orders the raw points TL TR BL BR.
    pts=np.asarray(observed,dtype=float)
    require(pts.shape==(4,2) and np.isfinite(pts).all() and
            np.all((pts>=0)&(pts<[640,480])),'Invalid observed corner coordinates')
    pts=pts[[0,1,3,2]]
    require(cv2.isContourConvex(pts.astype('f')) and cv2.contourArea(pts.astype('f'),oriented=True)>0,
            'Invalid tape corner order')
    k=np.asarray(PRIORS['front_K'])
    uv=cv2.undistortPoints(pts.reshape(-1,1,2),k,np.asarray(PRIORS['front_dist']),P=k).reshape(4,2)
    ok,r,t=cv2.solvePnP(INNER,uv,k,None,flags=cv2.SOLVEPNP_ITERATIVE)
    require(ok,'Front camera pose fit failed')
    rot=cv2.Rodrigues(r)[0]
    center=(-rot.T@t).ravel()
    err=np.linalg.norm(cv2.projectPoints(INNER,r,t,k,None)[0].reshape(4,2)-uv,axis=1)
    require(.25<center[2]<.70 and rot[2,2]<-.8 and rot[0,1]>.78 and rot[1,0]>.78
            and max(err)<=3.5,'Saved corners inconsistent with expected camera and tape geometry')
    return np.c_[rot,t],err


def station_prior(project=None):
    ref=arm.REF
    init=json.loads((HERE/'initial.json').read_bytes())
    require(init['station']==ref['station'],'Wrong station prior')
    spec=dict(joint_sign=[1]*5,joint_zero_deg=-arm.ZERO,
              gripper_percent=ref['jaw']['range'],gripper_rad=np.radians([-10.,100.]))
    result=dict(station=ref['station'],domain='estimate',valid_for_hardware=False,offline_only=True,
                table_z_mm=ref['table'],arms=dict(right=spec),encoder_spans=arm.SPANS[:5],
                jaw=dict(held_width_pct=init['held_width_pct'],targets=ref['jaw']['targets'],
                         source=init['jaw_source']),**PRIORS)
    sources=[]
    if project is not None:
        path=project/'calibration'/'camera_views.json'
        if path.is_file():
            try:
                view=json.loads(path.read_text(encoding='utf-8-sig'))
                if isinstance(view,dict) and 'station' in view:
                    require(str(view['station'])==ref['station'],'Different station in camera_views.json')
                sources.append((str(path),view['front']['observed']))
            except (ValueError,KeyError,TypeError,OSError) as exc:
                result['views_error']=str(exc)
    if init['observed'] is not None:sources.append((init['source'],init['observed']))
    for source,points in sources:
        try:
            t,err=from_corners(points)
        except (ValueError,TypeError,cv2.error) as exc:
            result.setdefault('rejected',[]).append([source,str(exc)])
            continue
        result.update(front_from_base=t,front_source=source,corner_residual_px=err)
        break
    return result


class PreviewStack(ConsoleStack):
    def _tip_transform(self,angles):
        pose=super()._tip_transform(angles)
        pose[2,3]+=self.station_z
        return pose


def preview(project,record):
    cfg=station_prior(project)
    rgb=record['images']['front']
    q=np.asarray(record['raw'],float)*arm.SCALE
    require(q.shape==(6,) and np.isfinite(q).all(),'Invalid joint state')
    cfg.update(observed_degrees_and_jaw_pct=q,binding=record['binding'],
               fixed_finger_mm=j.contact(q)[0],moving_finger_z_mm=float(j.moving_floor(q)[0]))
    try:
        # Tape alignment expects a stripe 9–21 px wide. Use its own 330 px
        # focal length for fitting, then project cubes with the station lens.
        live,_=propose(rgb,dict(PRIORS,rectified_K=DEFAULT_RECT))
    except (ValueError,cv2.error,np.linalg.LinAlgError) as exc:
        cfg['live_pose_error']=str(exc)
    else:
        # Both sources assume the nominal tape-to-base registration.
        if 'front_from_base' in cfg:
            cfg['saved_pose']=dict(transform=cfg['front_from_base'],source=cfg['front_source'],
                                   residual_px=cfg.pop('corner_residual_px'))
        cfg.update(front_from_base=live['front_from_base'],front_source='live tape, assumed course registration')
    canvas=rgb[:,:,::-1].copy()
    if 'front_from_base' in cfg:
        project_scene(cfg,rgb,canvas,q)
    cv2.rectangle(canvas,(0,0),(640,26),(32,32,32),-1)
    cv2.putText(canvas,'ESTIMATE ONLY   |   NO MOTION',(10,19),0,.58,(0,195,255),2)
    return cfg,canvas


def project_scene(cfg,rgb,canvas,q):
    pose=review_camera(cfg)
    cfg['camera_center_mm']=pose.pos
    uv=pose.project(INNER*1000)
    cv2.polylines(canvas,[np.rint(uv).astype('i')],True,(255,255,0),2)
    model=PreviewStack(COURSE_URDF,cfg,arm.SCALE,SINGLE_LIMITS_DEG)
    model.station_z=-cfg['table_z_mm']/1000.
    locator=StationLocator(model.locator.intrinsics,model.locator.world_to_camera)
    im=model.rectify['front'](rgb).view(FrontFrame)
    seen=cfg['object_xy_mm']={}
    for color in ('red','green'):
        xy=locator.locate(im,color,max_residual_px=5.)
        if xy is None:xy=locator.locate_oriented(im,color,max_residual_px=3.)
        if xy is None or not np.isfinite(xy).all():continue
        seen[color]=np.asarray(xy[:2])*1000
        u,v=np.rint(pose.project(np.array([[*seen[color],15.]]))[0]).astype(int)
        cv2.drawMarker(canvas,(u,v),(0,210,255),cv2.MARKER_CROSS,18,2)
        cv2.putText(canvas,color,(u-16,v-15),0,.5,(0,210,255),2)
    if len(seen)!=2:
        cfg['pickup_preview']=dict(status='Missing red or green position')
        return
    mapper=ArmMap(cfg['arms']['right'])
    probe=FoldedStart(model,COURSE_URDF,mapper)
    angles=np.r_[mapper.to_model(q)[:5],q[5]]
    centers=np.asarray([seen['red'],seen['green']])/1000
    cfg['initial_gap_mm']=1000*probe.clearance(angles,centers)
    model.locator=locator
    model.rigid_tracking=True
    try:
        cfg['pickup_preview']=pickup_preview(model,probe,angles,centers,im,cfg['jaw'])
    except (ValueError,RuntimeError,cv2.error,np.linalg.LinAlgError) as exc:
        cfg['pickup_preview']=dict(status='Planning error: '+str(exc))
    if np.isfinite(probe.minimum).all():cfg['arc_gap_mm']=probe.minimum*1000
    # Never export a trajectory or a readiness flag from the preview.


def pickup_preview(model,probe,q,centers,im,jaw):
    """Evaluate nominal geometry without a controller, motor bus or command output.

    No closed-loop corrections or payload dynamics. Sample joint interpolation
    including the finger opening, and report minima without certifying motion.
    """
    if not probe.valid(q):
        return dict(status='Start outside estimated joint limits')
    if np.linalg.norm(centers[0]-centers[1])<.045:
        return dict(status='Cube separation below 45 mm')
    folded=UrdfKinematics(COURSE_URDF).transform(q[:5])[2,3]<=.030
    if folded and not probe.plan(q,centers):
        return dict(status='Unfolding path rejected by geometry check')
    start=probe.path[-1] if folded else q
    red,yaw=model._initial_pose(im,centers[0])
    if red is None:
        return dict(status='No refined pickup pose')
    approach,lift=model._plan_pickup(red,yaw)
    if not approach or not lift:
        return dict(status='No feasible pickup and lift waypoints')
    limit=np.r_[TARGET_DELTA_LIMIT[:5],1.5]
    state=start.copy()
    metrics={'unfold':float(probe.minimum[0]*1000)} if folded else {}
    close,opening=jaw['targets']
    for waypoint in (*approach,*lift):
        target=waypoint.target.copy()
        target[5]=close if waypoint.phase in ('close','lift') else opening
        if not probe.valid(target):
            return dict(status='Waypoint outside joint limits: '+waypoint.phase)
        for _ in range(waypoint.steps):
            next_state=state+np.clip(target-state,-limit,limit)
            for sample in (state,(state+next_state)/2,next_state):
                floor=1000*probe.floor_height(sample)
                metrics[waypoint.phase]=min(metrics.get(waypoint.phase,np.inf),float(floor))
            state=next_state
            if np.allclose(state,target,rtol=0,atol=1e-10):break
        if not np.allclose(state,target,rtol=0,atol=1e-6):
            return dict(status='Target not reached in nominal step budget: '+waypoint.phase)
    low=min(metrics.values())
    return dict(status='Predicted table contact' if low<=0 else 'Nominal geometry only',
                min_finger_height_mm=metrics,
                limitations='Sampled finger positions only. No tracking, load, feedback or calibration error modeled.')
