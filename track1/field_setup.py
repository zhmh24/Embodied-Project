"""Offline station preflight. Reads measurements only. Never opens cameras or motors."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares

from track1.arm_spec import JOINT_NAMES
from track1.field_table import propose
from track1.kinematics import UrdfKinematics
from track1.stack_field import jaw_key, jaw_profile
from track1.stack_v2 import extrinsics, intrinsics, matrix


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def keep(path, payload):
    with Path(path).open('x',encoding='utf-8') as fp:
        json.dump(payload,fp,indent=2,ensure_ascii=False,allow_nan=False)


def check_points(camera,points):
    """Validate additional surveyed points, including the working height."""
    a=np.asarray(points,float)
    if (a.ndim!=2 or a.shape[1]!=5 or len(a)<4 or not np.isfinite(a).all()
            or np.linalg.matrix_rank(a[:,:2]-a[:,:2].mean(0))<2
            or min(np.ptp(a[:,:2],axis=0))<.07 or np.ptp(a[:,2])<.025
            or not np.any(a[:,1]<.08) or not np.any(a[:,2]>=.025)
            or len(np.unique(a[:,:3],axis=0))!=len(a)
            or np.any(a[:,3:]<0) or np.any(a[:,3:]>[639,479])):
        raise ValueError("Need four separate surveyed [x_m,y_m,z_m,u,v] points across XY and height")
    k=intrinsics(camera['front_K'])
    dist=matrix(camera['front_dist'],(5,))
    pose=extrinsics(camera['front_from_base'])
    uv=cv2.undistortPoints(a[:,3:].copy().reshape(-1,1,2),k,dist).reshape(-1,2)
    c=-pose[:,:3].T@pose[:,3]
    rays=np.c_[uv,np.ones(len(a))]@pose[:,:3]
    if np.any(rays[:,2]>=-.1) or np.any(a[:,2]>=c[2]):
        raise ValueError("Invalid reference heights or rays")
    points3=c+((a[:,2]-c[2])/rays[:,2])[:,None]*rays
    errors=1000*np.linalg.norm(points3[:,:2]-a[:,:2],axis=1)
    if not np.isfinite(errors).all() or max(errors)>3 or np.median(errors)>2:
        raise ValueError(f"Unconfirmed table-to-base registration. Errors mm {errors.round(2)}")
    return errors.tolist()


def fit_offsets(urdf, calibration, measurements):
    """Estimate five zero angles from known, off-axis tool points measured in base_link."""
    fk=UrdfKinematics(urdf)
    spans=[]
    for n in JOINT_NAMES[:5]:
        lo,hi=calibration[n]['range_min'],calibration[n]['range_max']
        if type(lo) is not int or type(hi) is not int or not 0<=lo<hi<=4095:
            raise ValueError("Invalid encoder limits")
        spans.append(hi-lo)
    signs=matrix(measurements['joint_sign'],(5,))
    if not np.isin(signs,[-1,1]).all():
        raise ValueError("Supply independently checked axis directions")
    def parse(group,n):
        rows=measurements[group]
        if len(rows)<n:
            raise ValueError("Too few distinct static poses")
        values=[]
        for row in rows:
            q=matrix(row['normalized5'],(5,))
            if np.max(abs(q))>100:raise ValueError("Expected normalized arm readings")
            # Use encoder samples, not command targets. The gripper width is not a revolute joint zero.
            ticks=np.rint((q+100)*np.array(spans)/200)
            degrees=(ticks-np.array(spans)/2)*360/4095
            values.append((degrees,matrix(row['point_tip_mm'],(3,)),matrix(row['point_base_mm'],(3,))))
        return values
    fit,check=parse('fit',6),parse('check',3)
    q=np.array([v[0] for v in fit+check])
    if np.any(np.linalg.norm(q[:,None]-q[None],axis=2)+np.eye(len(q))*100<2):
        raise ValueError("Use different joint poses in fit and check")
    def residual(z,rows,verify=False):
        errors=[]
        for q,local,observed in rows:
            angles=np.deg2rad((q-z)*signs)
            t=fk.transform(angles)
            if verify and (np.any(angles<fk.limits[:5,0]) or np.any(angles>fk.limits[:5,1])
                           or t[2,3]<=0):
                raise ValueError("Invalid pose or tip height")
            errors.extend(t[:3,:3]@local+1000*t[:3,3]-observed)
        return np.array(errors)
    result=least_squares(residual,np.zeros(5),args=(fit,),loss='soft_l1',bounds=(-20,20))
    singular=np.linalg.svd(result.jac,compute_uv=False)
    if (not result.success or np.max(abs(result.x))>19.5 or singular[-1]<.15
            or singular[0]/singular[-1]>100):
        raise ValueError("Weakly constrained joint zeros. Vary pose and use off-axis tool points")
    def distances(rows):
        return np.linalg.norm(residual(result.x,rows,True).reshape(-1,3),axis=1)
    train,test=distances(fit),distances(check)
    if max(train)>3 or max(test)>3 or np.median(test)>2:
        raise ValueError(f"Pose check failed, held-out errors mm {test.round(2)}")
    return dict(joint_zero_deg=result.x.tolist(),joint_sign=signs.tolist(),
                fit_mm=train.tolist(),check_mm=test.tolist(),encoder_spans=spans,
                jacobian_singular=singular.tolist())


def complete_map(offsets, cal_path, urdf_path, jaw):
    """Attach independently surveyed aperture endpoints, with an intermediate check."""
    from track1.console_policy import ArmMap
    if (jaw.get('calibration_id')!=cal_path.stem
            or jaw_key(load(cal_path)['gripper'])!=jaw.get('jaw_key')):
        raise ValueError("Jaw measurements came from a different follower")
    pct=matrix(jaw['gripper_percent'],(2,))
    rad=matrix(jaw['gripper_rad'],(2,))
    spec={k:offsets[k] for k in ('joint_sign','joint_zero_deg')}
    spec.update(gripper_percent=pct.tolist(),gripper_rad=rad.tolist())
    ArmMap(spec)
    p,r=matrix(jaw['check_percent_rad'],(2,))
    if not pct[0]<p<pct[1] or not rad[0]<r<rad[1] or abs(np.interp(r,rad,pct)-p)>2:
        raise ValueError("Independent intermediate jaw check failed")
    digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(arms=dict(right=spec),encoder_spans=offsets['encoder_spans'],
                calibration_id=cal_path.stem,calibration_sha256=digest(cal_path),
                urdf_sha256=digest(urdf_path),audit=offsets)


def prepare_station(rgb,camera,calibration,measurements):
    if camera.get('offline_only') or camera.get('domain')=='offline':
        raise ValueError("Never promote an offline camera fixture")
    key=jaw_key(calibration['gripper'])
    if key!=measurements['jaw_key']:
        raise ValueError("Wrong gripper calibration for these measurements")
    jaw=jaw_profile(measurements['empty_pct'],measurements['carry_pct'],
                    measurements['close_target_pct'],measurements['open_target_pct'])
    updated,audit=propose(rgb,camera)
    cfg=dict(camera,**updated)
    cfg.pop('recorded_view',None)
    if np.any(cfg.get('correction_mm',[0,0])):
        raise ValueError("Remove fixed offsets before remeasuring")
    audit['check_xy_mm']=check_points(cfg,measurements['check'])
    cfg.update(stack_field=dict(color=True,fresh_frames=True,jaw_key=key),
               jaw_profile=jaw,auto_table=True,stack_mode='geometry',rigid_tracking=True,
               visual_feedback=True,cross_view=True)
    return cfg,audit


def forms(path, cal_path):
    """Create empty measurement worksheets with only the selected device ID."""
    key=jaw_key(load(cal_path)['gripper'])
    path.mkdir(parents=True,exist_ok=False)
    row=dict(normalized5=[None]*5,point_tip_mm=[None]*3,point_base_mm=[None]*3)
    keep(path/'poses.json',dict(joint_sign=[None]*5,fit=[row]*6,check=[row]*3))
    keep(path/'jaw.json',dict(calibration_id=cal_path.stem,jaw_key=key,
         gripper_percent=[None]*2,gripper_rad=[None]*2,check_percent_rad=[None]*2))
    keep(path/'survey.json',dict(jaw_key=key,empty_pct=[None]*3,carry_pct=[None]*3,
         close_target_pct=None,open_target_pct=None,check=[[None]*5]*4))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    commands=p.add_subparsers(dest='action',required=True)
    form=commands.add_parser('forms')
    form.add_argument('--right-cal',required=True,type=Path)
    form.add_argument('--out',required=True,type=Path)
    for name in ('propose','station','zeros'):
        s=commands.add_parser(name)
        s.add_argument('--out',required=True,type=Path)
        if name!='zeros':
            s.add_argument('--image',required=True,type=Path)
            s.add_argument('--camera',required=True,type=Path)
        else:
            s.add_argument('--urdf',required=True,type=Path)
            s.add_argument('--jaw-map',type=Path,help='Independent aperture endpoints and check for a full right map')
        if name!='propose':
            s.add_argument('--measurements',required=True,type=Path)
            s.add_argument('--right-cal',required=True,type=Path)
    args=p.parse_args()
    if args.action=='forms':
        return forms(args.out,args.right_cal)
    if args.action=='zeros':
        result=fit_offsets(args.urdf,load(args.right_cal),load(args.measurements))
        print("Held-out XYZ errors mm",result['check_mm'])
        if args.jaw_map:
            result=complete_map(result,args.right_cal,args.urdf,load(args.jaw_map))
    else:
        rgb=cv2.imdecode(np.fromfile(args.image,dtype=np.uint8),cv2.IMREAD_COLOR)
        if rgb is None:raise ValueError("Cannot read the raw front image")
        rgb=rgb[:,:,::-1].copy()
        camera=load(args.camera)
        if args.action=='propose':
            result,report=propose(rgb,camera)
            result.update(domain='offline',offline_only=True,audit=report)
        else:
            result,report=prepare_station(rgb,camera,load(args.right_cal),load(args.measurements))
        print("Station check",report)
    keep(args.out,result)


if __name__=='__main__':
    main()
