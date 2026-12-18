"""Fresh-session trial using the lab controller and synthetic sensors only."""
import json
import shutil
from unittest.mock import patch


def scene(x=232., tape=True, blocks=True):
    import numpy as np
    from station241 import top, review_camera, PRIORS
    from track1.table_alignment import LINES
    from rehearse241 import draw
    cam = dict(PRIORS,front_from_base=np.c_[top.AXES,-top.AXES@[x,179.,420.]/1000])
    pose = review_camera(cam)
    y,u = np.mgrid[0:480,0:640]
    uv = np.stack([u,y],axis=-1).reshape(-1,2)
    rays = np.c_[pose.rays(uv),np.ones(len(uv))] @ pose.rot
    xy = pose.pos[:2]/1000-.42*rays[:,:2]/rays[:,2:]
    dark = (abs(xy@LINES[:,:2].T+LINES[:,2])<.009).any(axis=1) & bool(tape)
    if tape == 2:
        # Cut the intersections so the central rectangle is open at every corner.
        bands=abs(xy@LINES[:,:2].T+LINES[:,2])<.025
        dark &= ~(bands[:,:2].any(axis=1)&bands[:,2:].any(axis=1))
    image = np.repeat(np.where(dark,18,216).astype('uint8').reshape(480,640,1),3,axis=2)
    if blocks:
        for a,b,color in [(202.,34.,(200,25,25)),(248.,-10.,(25,180,25))]:
            draw(pose.project(top.cube([a,b,0.])),color,image)
    return image,pose


def exercise(c,mod,b,project,root,frames,q,scale,wrist,log):
    import numpy as np
    from track1.field_table import INNER
    from live_start import register
    from motion_feedback import Attempt
    front,pose = scene()
    start = q.copy()
    writes = []
    rng = np.random.default_rng(32)
    class EndTrial(Exception): pass
    def send(robot,target):
        assert target.shape==(6,) and np.isfinite(target).all()
        if len(writes)>=14 and (c.policy.policy.impl.phase=='approach' or len(writes)==70):
            raise EndTrial()
        writes.append(target.copy())
        q[:] = target*scale
        for k,base in [('front',front),('wrist',wrist)]:
            frames[k] = (base+rng.integers(-1,2,base.shape,dtype=np.int16)).clip(0,255).astype('uint8')
        return dict(zip((k+'.pos' for k in b.arm.ORDER),target))
    c.enable_hold = lambda *a: None
    c.gate.latched.wait = lambda *a: False
    c.send = send
    def rejected(op, reason):
        n = len(writes)
        try:c.execute(op,'stack')
        except (RuntimeError,ValueError) as exc:
            assert reason in str(exc),str(exc)
        else:raise AssertionError(op+' should be blocked')
        assert len(writes)==n
    def trial():
        frames.update(front=front,wrist=wrist)
        q[:] = start
        assert 'Live estimate ready' in c.execute('check','stack')
        assert c.field_ready and (root/'last_check.png').is_file()
        assert b.read(root/'state.json')['current'] is None
        assert not any((root/name).exists() for name in ['progress.json','candidate.json'])
        assert not list((root/'frames').iterdir()) and not list((root/'versions').iterdir())
    with b.mirror(mod,root,b.CTX):
        trial()
        assert not writes
        try:c.execute('run','stack')
        except EndTrial:pass
        assert 14 <= len(writes)<=70
        travel = np.max(abs((np.array(writes)*scale-start)[:,:5]))
        assert travel>.2,travel
        rows = [json.loads(x) for x in (root/'events.jsonl').read_text(encoding='utf8').splitlines()]
        end = rows[-1]
        assert end['motion']=='encoder_change' and end['phase']=='approach',end
        print('PASS first movement',end['phase'],travel,'degrees, 0 samples')
        rejected('run','Check')
        opened,_ = scene(tape=2)
        frames['front'] = opened
        q[:] = start
        assert 'Live estimate ready' in c.execute('check','stack')
        assert c.field_ready[4]['stack_station']['source']=='live_stripes'
        print('PASS open corners with no saved camera file')
        trial()
        frames['front'] = scene(244.)[0]
        rejected('run','registration changed')
        frames['front'] = scene(blocks=False)[0]
        rejected('check','红绿块')
        bare = scene(tape=False)[0]
        frames['front'] = bare
        rejected('check','camera' if b.arm.REF['station']=='241' else 'map')
        path=project/'calibration'/'camera_views.json'
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(dict(front=dict(observed=pose.project(INNER*1000)[[0,1,3,2]].tolist()))))
        obs = Attempt(root,'reference_test','stack')
        _,source,errors=register(project,bare,obs,[202,34,248,-10])
        assert source=='known_blocks' and max(errors)<=3
        try:register(project,bare,obs,[222,34,248,-10])
        except ValueError:pass
        else:raise AssertionError('Incorrect reference accepted')
        trial()
        b.atomic(root/'progress.json',{'in_progress':True})
        rejected('run','Check')
    if log:shutil.copyfile(root/'events.jsonl',log)
    print('PASS repeated Run, camera shift, missing blocks, lost map, references, survey handoff')
