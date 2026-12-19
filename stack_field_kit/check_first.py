"""Fresh-session trial using the lab controller and synthetic sensors only."""
import json
import shutil
from unittest.mock import patch


def check_motion_retries():
    """Isolate planner choices with synthetic geometry, never send targets."""
    from types import SimpleNamespace
    import numpy as np
    from track1.stack_startup import FoldedStart
    from track1.stack_station import StationStack
    start=np.r_[np.deg2rad([0,-90,85,67,0]),0.]
    centers=np.array([[.20,.03],[.25,-.01]])
    for needed,blocked,expected in [(14,17,16),(13,15,14),(14.8,15.5,15),(17,22,18),(13.9,10,None)]:
        fold=object.__new__(FoldedStart)
        fold.start=fold.blocked=None
        fold.arm=SimpleNamespace(offset=np.zeros(6),scale=np.ones(6))
        def angle(q):return np.rad2deg(start[2]-q[2])
        def tip(q):
            t=np.eye(4)
            t[2,3]=.065+.002*(angle(q)-needed)
            return t
        fold.policy=SimpleNamespace(estimated=True,upper=np.ones(5)*2,_tip_transform=tip)
        fold.valid=lambda q:True
        fold.clearance=lambda q,xy:np.array([.01,.01,.01 if angle(q)<blocked else .002])
        assert fold.plan(start,centers)==(expected is not None)
        if expected:
            assert fold.closest_rejected is None
            assert fold.arc_degrees==expected and np.all(fold.minimum>=[.005,.0008,.008])
            if expected==15:
                assert fold.clearance_warnings[0]['degrees']==16
                assert fold.clearance_warnings[0]['minimum_mm'][2]==2.
        else:
            assert fold.start is None and fold.clearance_warnings
            assert needed<=fold.closest_rejected['degrees']<=14
    # A longer arc comes closer to the block. The report should choose the
    # shortest qualifying endpoint, not the first or last rejected sample.
    needed=14.5
    fold.clearance=lambda q,xy:np.array([.01,.01,.010-.0002*angle(q)])
    assert not fold.plan(start,centers) and fold.start is None
    best=fold.closest_rejected
    assert needed<=best['degrees']<needed+.09 and best['obstacle']=='blocks'
    assert np.isclose(best['gap_mm'],10-.2*best['degrees']) and np.isclose(best['fraction'],best['gap_mm']/8)
    from live241 import report_blocked_arc
    import bridge241
    from unittest.mock import Mock
    with patch.dict(bridge241.CTX,{'trace':Mock()},clear=True):
        try:report_blocked_arc(fold)
        except ValueError as exc:
            assert 'STOP' in str(exc) and f"{best['degrees']:.3f} deg" in str(exc) and 'blocks' in str(exc)
        else:raise AssertionError('Rejected path allowed')
        assert bridge241.CTX['trace'].log.call_args.args[0]=='no_clear_path'
    fold.clearance=lambda q,xy:np.array([.004,.01,.01])
    assert not fold.plan(start,centers) and fold.closest_rejected is None
    assert fold.start is None and not hasattr(fold,'path')
    # The 14 degree path is too short and the 15 degree path approaches
    # a block. The actual height threshold lies between the two endpoints.
    fold.clearance=lambda q,xy:np.array([.01,.01,.01 if angle(q)<14.8 else .002])
    assert fold.plan(start,centers) and 14.5<=fold.arc_degrees<14.8
    assert np.all(fold.minimum>=fold.MIN_GAPS)
    # An encoder deviation moves the arm off the planned arc. Both endpoints
    # still pass, but the measured-to-command segment crosses a thin obstacle.
    fold.index=fold.wait=0
    measured=start.copy()
    measured[0]+=.010
    fold.clearance=lambda q,xy:np.array([.01,.01,.002 if .004<q[0]<.006 else .010])
    assert np.all(fold.clearance(measured,centers)>=fold.MIN_GAPS)
    assert np.all(fold.clearance(fold.path[1],centers)>=fold.MIN_GAPS)
    np.testing.assert_array_equal(fold.advance(measured),measured)
    assert fold.blocked=='fold_next_segment' and fold.index==0 and fold.segment_stop['index']==1
    assert fold.segment_stop['gap_mm'][2]==2.
    print('PASS height-limited endpoint and next segment hold')
    # One inconsistent image interleaved with matching frames.
    c=object.__new__(StationStack)
    c.estimated=True
    c.reobserve_fold=True
    c.frame_gate=c.last_xy=None
    c.recent_centers=[]
    c.clock=c.next_arc_check=0
    c.status=lambda *a:None
    c._log=lambda *a,**kw:None
    c.start_centers=lambda xy:xy
    planned=[]
    c.fold=SimpleNamespace(start=None,valid=lambda q:True,minimum=np.ones(3),
                           arc_degrees=16,plan=lambda q,xy:planned.append(xy) or True,advance=lambda q:q)
    for shift in [0,.006,0,-.006,0]:
        c.startup(start,centers+shift,None)
    assert len(planned)==1 and np.array_equal(planned[0],centers)
    print('PASS alternative elbow arcs, rejected obstruction and frame consensus')


def scene(x=232., tape=True, blocks=True, centers=((202.,34.),(248.,-10.))):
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
        for (a,b),color in zip(centers,[(200,25,25),(25,180,25)]):
            draw(pose.project(top.cube([a,b,0.])),color,image)
    return image,pose


def exercise(c,mod,b,project,root,frames,q,scale,wrist,log):
    import numpy as np
    from track1.field_table import INNER
    from live_start import register
    from motion_feedback import Attempt
    from live241 import clearance_warning
    with patch.dict(b.CTX,{'trace':Attempt(root,'test_clearance','stack')},clear=True):
        clearance_warning('home',[4,2,9],[5,0,3])
        clearance_warning('home',[0,2,9],[5,0,3])
        clearance_warning('home',[6,2,9],[5,0,3])
        assert [r['reason'] for r in b.CTX['clearance_warnings']]==['below_margin','separation_unconfirmed']
    check_motion_retries()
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
        get=c.frames.get
        reads=[]
        def transient(key):
            if key=='front' and not reads:
                reads.append(key)
                return None
            return get(key)
        with patch.object(c.frames,'get',side_effect=transient):
            trial()
        assert reads and not writes
        try:c.execute('run','stack')
        except EndTrial:pass
        assert 14 <= len(writes)<=70
        travel = np.max(abs((np.array(writes)*scale-start)[:,:5]))
        assert travel>.2,travel
        rows = [json.loads(x) for x in (root/'events.jsonl').read_text(encoding='utf8').splitlines()]
        end = rows[-1]
        assert any(r['event']=='image_retry' and r['reason']=='missing_frame' for r in rows)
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
        # The camera moved but the new live fit still finds both reviewed targets.
        original = front
        front = scene(244.)[0]
        frames['front'] = front
        writes.clear()
        try:c.execute('run','stack')
        except EndTrial:pass
        drift_rows = [json.loads(x) for x in (root/'events.jsonl').read_text(encoding='utf8').splitlines()]
        assert drift_rows[-1]['motion']=='encoder_change' and drift_rows[-1]['phase']=='approach'
        assert any(r['event']=='camera_quality_warning' and r['id']==drift_rows[-1]['id']
                   and r['drift_mm']>4 and 'registration_drift' in r['warnings'] for r in drift_rows)
        front = original
        trial()
        moved = scene(240.,tape=True,blocks=False)[0]
        mask = (front.max(axis=2)!=front.min(axis=2))
        moved[mask] = front[mask]
        front = moved
        frames['front'] = front
        writes.clear()
        try:c.execute('run','stack')
        except EndTrial:pass
        replanned = [json.loads(x) for x in (root/'events.jsonl').read_text(encoding='utf8').splitlines()]
        assert replanned[-1]['motion']=='encoder_change' and replanned[-1]['phase']=='approach'
        assert any(r['event']=='pickup_replanned' and r['id']==replanned[-1]['id']
                   and max(r['shift_mm'])>4 for r in replanned)
        front=original
        q[:] = start
        print('PASS camera drift warning, current targets passed new preflight')
        frames['front'] = scene(blocks=False)[0]
        rejected('check','红绿块')
        bare = scene(tape=False)[0]
        previous,_,_=register(project,front,Attempt(root,'good_view','stack'))
        reused,source,_=register(project,bare,Attempt(root,'lost_tape','stack'),previous=previous)
        assert source=='check_view'
        np.testing.assert_allclose(reused['front_from_base'],previous['front_from_base'])
        frames['front'] = bare
        if b.arm.REF['station']=='233':
            rejected('check','map')
        else:
            # Project the same targets with the actual packaged hz01 estimate.
            from first_run import station_prior
            from station241 import review_camera, top
            from rehearse241 import draw
            saved = review_camera(station_prior(project))
            frames['front'] = np.full_like(front,216)
            for x,y,color in [(202.,34.,(200,25,25)),(248.,-10.,(25,180,25))]:
                draw(saved.project(top.cube([x,y,0.])),color,frames['front'])
            assert 'Saved camera ready' in c.execute('check','stack')
            original=front
            front=frames['front']
            writes.clear()
            try:c.execute('run','stack')
            except EndTrial:pass
            assert len(writes)>=14
            front=original
            q[:] = start
            print('PASS historical hz01 corners with no local camera file')
        path=project/'calibration'/'camera_views.json'
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(dict(front=dict(observed=pose.project(INNER*1000)[[0,1,3,2]].tolist()))))
        obs = Attempt(root,'reference_test','stack')
        with patch('live_start.stripe_evidence',return_value=[float('nan')]):
            try:register(project,bare,obs)
            except ValueError as exc:assert 'Invalid stripe' in str(exc)
            else:raise AssertionError('Nonfinite residual accepted')
        original = front
        front = bare
        # Dim cubes below the normal absolute RGB thresholds.
        front = front.copy()
        front[front[:,:,0]==200] = (50,21,21)
        front[front[:,:,1]==180] = (19,50,19)
        frames.update(front=front,wrist=wrist)
        writes.clear()
        q[:] = start
        with patch('live_start.stripe_evidence',return_value=[5.]):
            result = c.execute('check','stack')
            assert 'Saved camera ready' in result and 'Camera fit uncertain' in result
            assert c.field_ready[4]['stack_station']['source']=='saved_corners'
            assert c.field_ready[4]['stack_station']['projection_errors_mm']==[5.]
            try:c.execute('run','stack')
            except EndTrial:pass
        events = [json.loads(x) for x in (root/'events.jsonl').read_text(encoding='utf8').splitlines()]
        assert events[-1]['motion']=='encoder_change' and events[-1]['phase']=='approach'
        assert any(r['event']=='camera_quality_warning' and r['id']==events[-1]['id']
                   and r['stripe_errors_mm']==[5.] for r in events)
        assert any(r['event']=='camera_fallback' and r['op']=='run' and not r['live_verified']
                   and r['origin']==str(path) for r in events)
        first=b.read(root/'first_run_camera.json')
        assert first['source']=='live_tape' and first['run_id']==end['id']
        print('PASS dim cubes and saved camera approach without tape, first Run preserved')
        front=original
        _,source,errors=register(project,bare,obs,[202,34,248,-10])
        assert source=='known_blocks' and max(errors)<=3
        try:register(project,bare,obs,[222,34,248,-10])
        except ValueError:pass
        else:raise AssertionError('Incorrect reference accepted')
        q[:]=start
        frames.update(front=scene(centers=((162,5),(230,60)))[0],wrist=wrist)
        rejected('check','Block clearance')
        hint=b.read(root/'last_check.json')['placement_hint']
        assert hint and hint['gap_mm'][2]>=10 and not c.field_ready
        if log:shutil.copyfile(root/'last_check.png',log.with_suffix('.png'))
        frames['front']=scene(centers=hint['suggested_mm'])[0]
        assert 'Live estimate ready' in c.execute('check','stack')
        assert not b.read(root/'last_check.json')['placement_hint']
        print('PASS blocked layout, placement guidance and fresh Check')
        from track1.stack_startup import FoldedStart
        for gap, label in [([-.002,.01,.02],'Home table gap'),([.01,-.002,.02],'Home shoulder gap')]:
            with patch.object(FoldedStart,'clearance',return_value=np.array(gap)):
                rejected('check',label)
            assert not c.field_ready and not b.read(root/'last_check.json')['placement_hint']
        print('PASS table and shoulder failures are distinguished from misplaced blocks')
        if b.arm.REF['station']=='241':
            q[:] = b.read(b.HERE/'reset_reference.json')['degrees'][9]
            rejected('check','Home')
            events = [json.loads(line) for line in (root/'events.jsonl').read_text(encoding='utf8').splitlines()]
            row = next(r for r in reversed(events) if r['event']=='joint_limit')
            assert row['joint']=='shoulder_lift' and row['source']=='measured'
            assert row['arm']=='right_arm' and abs(row['excess_deg']-3.912)<.002
            print('PASS archived Stack joint rejection logged without writes')
        trial()
        b.atomic(root/'progress.json',{'in_progress':True})
        rejected('run','Check')
    if log:shutil.copyfile(root/'events.jsonl',log)
    print('PASS repeated Run, camera shift, missing blocks, lost map, references, survey handoff')
