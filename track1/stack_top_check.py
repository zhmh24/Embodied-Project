"""Evaluate six captures without moving a robot. No top pose is reused across runs."""
from pathlib import Path
import argparse, csv, json
import hashlib
import numpy as np
import cv2
from track1.stack_top import TopSession, hull

def load_rgb(p):
    if not p.is_file():return None
    bgr=cv2.imread(str(p))
    return None if bgr is None else bgr[:,:,::-1]

def check_csv(path,config,query=None):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    if len(rows)<6 or len({r['session'] for r in rows})!=1 or not rows[0]['session'].strip():
        return dict(state='need_one_mount_and_six_points')
    session=rows[0]['session']
    anchors={};checks={};used=set();fingerprints=set()
    for row in rows:
        path_img=(Path(path).parent/row['file']).resolve()
        if (path_img in used or row['view']!='raw' or row['station']!=config['station']
                or row['color'] not in ('red','green')
                or row['kind'] not in ('fit','check')):
            return dict(state='check_session_or_duplicate',file=path_img.name)
        used.add(path_img)
        rgb=load_rgb(path_img)
        if rgb is None:return dict(state='missing_frame',file=path_img.name)
        digest=hashlib.sha256(rgb.tobytes()).digest()
        if digest in fingerprints:return dict(state='duplicate_pixels',file=path_img.name)
        fingerprints.add(digest)
        pixels=hull(rgb,row['color'])
        if pixels is None:return dict(state='need_visible_cube',file=path_img.name)
        xy=np.array([float(row['x_mm']),float(row['y_mm'])])
        out=checks if row['kind']=='check' else anchors
        out[row['file']]=(xy,pixels)
    if len(checks)<2:return dict(state='need_two_independent_checks')
    stream=TopSession(config,config.get('front_dist'),config['front_K'])
    status=stream.measured(session,anchors)
    if stream.model is None:return status
    errors={}
    for key,(xy,pixels) in checks.items():
        error=stream.check(key,pixels,xy)
        errors[key]=error
        if error is None or not np.isfinite(error) or stream.model is None:
            return stream.status('check_failed_or_outside',error_mm=errors)
    result=stream.status('checks_passed',error_mm=errors,fit_px=stream.model.rmse,
          model_height_mm=float(stream.model.pos[2]),target_scope='resting cubes inside measured region only')
    r=stream.model.rot
    result.update(station=config['station'],view='raw',front_K=config['front_K'],
                  front_dist=config.get('front_dist'),region_mm=[a.xy.tolist() for a in stream.refs.values()],
                  front_from_base=np.column_stack([r,-r@stream.model.pos/1000]).tolist())
    if query is not None:
        image=load_rgb(Path(query))
        result['query']={color:stream.locate(session,image,color,on_table=True) for color in ('red','green')}
    return result
def prepare(camera, result, survey):
    """Export a camera input for v2_lab setup. It will still check the arm map."""
    from track1.stack_station import attach_station, JAW
    if (survey["jaw_key"] != JAW or survey.get("station") != "241"
            or survey.get("independently_measured") is not True):
        raise ValueError("Need measured 241 jaw and table values")
    return attach_station(camera,result,session=survey["session"],empty=survey["empty_pct"],
                          loaded=survey["carry_pct"],closing=survey["close_target_pct"],
                          opening=survey["open_target_pct"],table_z_mm=survey["table_z_mm"],
                          verified=True,low_start=survey.get("low_start",False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',type=Path)
    parser.add_argument('--query',type=Path)
    parser.add_argument('camera',type=Path,help='raw camera JSON with station, front_K and optional front_dist')
    parser.add_argument('--survey',type=Path)
    parser.add_argument('--out',type=Path,help='write a new station camera file only after all checks')
    args=parser.parse_args()
    try:
        camera=json.loads(args.camera.read_text(encoding='utf-8-sig'))
        res=check_csv(args.csv,camera,args.query)
        if args.out and res["state"]=="checks_passed":
            if not args.survey:
                raise ValueError("Supply a measured --survey to create the camera profile")
            cfg=prepare(camera,res,json.loads(args.survey.read_text(encoding='utf-8-sig')))
            payload=json.dumps(cfg,indent=2,allow_nan=False)
            with args.out.open("x",encoding="utf-8") as fp:
                fp.write(payload)
            res["camera_profile"]=str(args.out)
    except (ValueError, KeyError, OSError, TypeError, cv2.error) as err:
        res={'state':'invalid_recording','detail':str(err)}
    print(json.dumps(dict(res,valid_for_hardware=False),indent=2,ensure_ascii=False))
