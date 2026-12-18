"""Offline smoke test using local copies of the desktop console and its adapter.

No serial devices, display or camera access. Use a fresh process per kit.
"""
import argparse
from pathlib import Path
import shutil
import sys
import tempfile
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


def stub(name, **items):
    module = ModuleType(name)
    vars(module).update(items)
    sys.modules[name] = module


def check_live_tape(project,record):
    from first_run import station_prior, preview, cv2, np
    from station241 import top, review_camera
    from track1.table_alignment import LINES
    from track1.field_table import INNER
    from rehearse241 import draw
    # Draw a different mount from the saved hint. No pose is passed to the estimator.
    cam=station_prior()
    truth=np.array([232.,179.,420.])
    cam['front_from_base']=np.c_[top.AXES,-top.AXES@truth/1000]
    pose=review_camera(cam)
    y,x=np.mgrid[0:480,0:640]
    uv=np.stack([x,y],axis=-1).reshape(-1,2)
    rays=np.c_[pose.rays(uv),np.ones(len(uv))]@pose.rot
    xy=pose.pos[:2]/1000-.42*rays[:,:2]/rays[:,2:]
    tape=(abs(xy@LINES[:,:2].T+LINES[:,2])<.009).any(axis=1)
    img=np.repeat(np.where(tape,18,216).astype('uint8').reshape(480,640,1),3,axis=2)
    for x,y,color in [(202.,34.,(200,25,25)),(248.,-10.,(25,180,25))]:
        draw(pose.project(top.cube([x,y,0.])),color,img)
    # Simulate a readable but stale camera_views.json on this PC.
    path=project/'calibration'/'camera_views.json'
    path.parent.mkdir()
    observed=pose.project(INNER*1000)[[0,1,3,2]]+[16.,4.]
    import json
    path.write_text(json.dumps(dict(front=dict(observed=observed.tolist()))))
    cfg,_=preview(project,dict(record,images={'front':img}))
    assert cfg['front_source'].startswith('live tape'),cfg.get('live_pose_error')
    assert cfg['saved_pose']['source']==str(path)
    assert np.linalg.norm(cfg['camera_center_mm']-truth)<6,cfg['camera_center_mm']
    assert set(cfg['object_xy_mm'])=={'red','green'}
    plan=cfg['pickup_preview']
    print('Estimated pickup',plan)
    heights=plan.get('min_finger_height_mm',{})
    assert set(heights)-{'unfold'}=={'approach','descend','close','lift'},plan
    assert np.isfinite(list(heights.values())).all()
    assert ('unfold' in heights)==('arc_gap_mm' in cfg)
    if 'unfold' in heights:assert np.isclose(heights['unfold'],cfg['arc_gap_mm'][0])
    assert not cfg['valid_for_hardware'] and not any(k in plan for k in ('actions','targets','ready'))
    invalid=dict(record,images={'front':img},raw=np.array(record['raw']).copy())
    invalid['raw'][0]=150.
    rejected,_=preview(project,invalid)
    assert rejected['pickup_preview']['status']=='Start outside estimated joint limits'
    for name,target in [('red',[202.,34.]),('green',[248.,-10.])]:
        assert np.linalg.norm(cfg['object_xy_mm'][name]-target)<3,cfg['object_xy_mm']
    path.write_text('{"front":{"observed":[[1,2]]}}')
    assert 'rejected' in station_prior(project)
    path.unlink()
    print('PASS | live tape over stale file, camera center mm',cfg['camera_center_mm'])


def trial(kit, console, adapter, project, quick=False, station_prior=False, upgrade=False, log=None, first=False):
    sys.path.insert(0, str(kit))
    import field as f
    import field_units
    from rehearse241 import simulate, quant
    b, arm, np = f.b, f.arm, f.np
    scripts = project/'scripts'
    scripts.mkdir()
    shutil.copyfile(console, scripts/'robot_console.py')
    shutil.copyfile(adapter, scripts/'policy_adapter.py')
    limits = np.array([[-110,110],[-100,100],[-97,97],[-95,95],[-158,163],[-10,100]], float)
    stub('student')
    stub('student.policy', SINGLE_LIMITS_DEG=limits, _clip=None, Policy=None)
    stub('camera_monitor', CAMERAS=[(k,0,0) for k in ('left','front','right')], capture=None)
    stub('camera_views', CameraViews=None)
    stub('front_lighting', match_front_lighting=None)
    stub('lift_loop', JOINTS=arm.ORDER, PROMPT='lift', RATE=30, run_lift=None)
    stub('setup_left_follower', LEFT_ID='so101_lf')
    stub('arm_port_finder', ArmPortFinder=None)
    sys.argv = [str(kit/'field.py'), 'doctor', '--project', str(project)]
    f.main()
    # Exercise the real argument parser, submission resolution and controller
    # setup without constructing any GUI widgets or opening camera workers.
    desktop = b.load_console(project)
    selected = []
    class Window:
        def __init__(self, root, controller):
            self.task = SimpleNamespace(set=selected.append)
            self.port_finder = None
            self.cameras = SimpleNamespace(close=lambda: None)
            assert controller.normalized and not controller.match_lighting
            assert controller.submission == b.POLICY
            assert controller.arms['left_arm'][0] == ''
        def select_task(self): pass
    with patch.object(b, 'load_console', return_value=desktop), patch.object(desktop, 'Console', Window), \
            patch.object(desktop.tk, 'Tk', return_value=SimpleNamespace(mainloop=lambda: None)):
        b.console(project/'startup',project,[])
    assert selected == ['stack']
    mod = b.load_console(project)
    root = project/'offline'
    meta = b.new_session(root, offline=not first)
    b.install(mod,root,meta,first_attempt=first)
    fields = ('id','range_min','range_max','homing_offset','drive_mode')
    signature = arm.REF['signature']
    calibration = {k: SimpleNamespace(**dict(zip(fields,v))) for k,v in zip(arm.ORDER,signature)}
    scale = mod.normalized_scale([v[2]-v[1] for v in signature[:5]])
    np.testing.assert_allclose(scale,arm.SCALE)
    q = np.arange(6.)+1.
    np.testing.assert_allclose(field_units.normalized_to_degrees(q,scale),q*scale)
    np.testing.assert_allclose(field_units.degrees_to_normalized(q*scale,scale),q)
    delta=[0.,0.,0.,0.] if station_prior else [.4,-.7,-.4,-1.6]
    rows,jaws,points,rig,img = simulate(400,delta)
    frames = {}
    class Feed:
        def get(self, key):
            return time.monotonic(), frames[key][:,:,::-1].copy()
    c = mod.Controller({'right_arm':('fake','so101_rf')},Feed(),submission=b.POLICY,
                       simulation=object(),normalized=True,match_lighting=False)
    c.camera_ports = dict(front='front', right_wrist='wrist')
    def connect(sides, robots, *, normalized):
        assert normalized and list(sides)==['right_arm']
        c.scales = {'right_arm':scale}
        robots['right_arm'] = SimpleNamespace(
            calibration=calibration, bus=SimpleNamespace(disconnect=lambda **kw: None),
            get_observation=lambda:dict(zip((k+'.pos' for k in arm.ORDER),q/scale)))
    c.open_robots = connect
    if first:
        from check_first import exercise
        # Feed the live code path through fake open_robots. Never touch a device.
        c.simulation=None
        q = quant(np.array(arm.REF['demo_initial']))
        exercise(c,mod,b,project,root,frames,q,scale,points[-1]['wrist'],log)
        return
    def blocked():
        try:
            c.execute('run','stack')
        except ValueError as exc:
            assert 'Check' in str(exc), str(exc)
            return
        raise AssertionError('Run was allowed without a recent Check')
    blocked()
    q = quant(np.array(arm.REF['demo_initial'])-np.r_[0.,delta[:3],0.,0.])
    frames.update(front=img,wrist=points[-1]['wrist'])
    def attempt():
        try:
            c.execute('check','stack')
        except RuntimeError as exc:
            if 'No active Stack calibration' not in str(exc): raise
        else:
            raise AssertionError('Uncalibrated attempt should not authorize motion')
        return {r['name']:r['status'] for r in b.read(root/'check_report.json')['rows']}
    results=attempt()
    assert results['Driver signature and scales']=='PASS'
    assert results['Stack policy preflight']=='UNCHECKED'
    assert results['Table and joint offsets']=='ESTIMATED'
    draft=b.read(root/'estimate.json')
    assert not draft['valid_for_hardware'] and draft['domain']=='estimate'
    assert (root/'estimate.png').is_file() and not (root/'candidate.json').exists()
    if arm.REF['station']=='241':
        assert max(draft['corner_residual_px'])<2.4
        assert abs(draft['camera_center_mm'][2]-386.64)<.1
    else:
        assert 'front_from_base' not in draft
    assert not (root/'progress.json').exists() and not (root/'last.json').exists()
    assert not list((root/'frames').iterdir())
    check_live_tape(project,dict(raw=q/scale,binding=['test']))
    blocked()
    with patch.object(c,'match_lighting',True):
        try:
            c.execute('check','stack')
        except ValueError as exc:
            assert 'Normalized' in str(exc)
        else:
            raise AssertionError('Lighting correction should block Check')
    assert b.read(root/'check_report.json')['rows'][0]['status']=='FAIL'
    # An unset driver calibration is a separate fault from missing measurements.
    motor=calibration[arm.ORDER[0]]
    with patch.object(motor,'homing_offset',motor.homing_offset+1):
        try:
            c.execute('check','stack')
        except ValueError as exc:
            assert '标定' in str(exc)
        else:
            raise AssertionError('Incorrect driver accepted')
    failure=b.read(root/'check_report.json')
    assert '标定' in failure['error'] and failure['rows'][1]['status']=='FAIL'
    blocked()
    args = SimpleNamespace(mode='collect',quick=quick,station_prior=station_prior,full=False,top=False,
                           repeat=False,levels=None,redo=None)
    seen = []
    def sample(folder,key,label):
        nonlocal q
        assert folder == root and key not in seen
        if len(seen)==5 and not (root/'paused').exists():
            (root/'paused').touch()
            raise KeyboardInterrupt()
        seen.append(key)
        i = int(key[1:])-1
        p = points[i%6]
        frames.update(front=p['front'],wrist=p['wrist'])
        q = np.array(rows[i]['q'])
        if key.startswith('v'): q = np.array(rows[[9,4][i]]['q'])
        if key.startswith('a'): q[5] = jaws[i]
        if key.startswith('p'): q = p['q']
        if key.startswith('w'): q = p['wq']
        try:
            c.execute('check','stack')
        except RuntimeError as exc:
            if 'sample saved.' not in str(exc): raise
        else:
            raise AssertionError('Survey check should report sample saved')
        return b.read(root/'frames'/(b.read(root/'last.json')['id']+'.json'))
    with patch.object(f,'wait',sample):
        try:
            f.guide(root,meta,args)
        except KeyboardInterrupt:
            assert len(b.read(root/'progress.json')['samples']) == 5
        try:
            f.fit_saved(root,meta)
        except ValueError as exc:
            assert 'collect' in str(exc)
        else:
            raise AssertionError('Incomplete data accepted')
        f.guide(root,meta,args)
        assert len(seen)==(18 if station_prior else 20 if quick else 39) and not (root/'candidate.json').exists()
        # A later preview must not replace the projection used by the first Run.
        b.atomic(root/'first_run_camera.json',dict(session=meta['session'],
                 binding=b.read(root/'progress.json')['binding'],run_id='fixture',source='saved_corners',
                 **{k:rig[k] for k in ('front_K','front_dist','front_from_base')}))
        if upgrade:
            args.station_prior=False
            args.full=True
            f.guide(root,meta,args)
            assert len(seen)==33 and set(seen[-15:])=={f'j{i}' for i in range(3,18)}
        blocked()
        try:
            version = f.fit_saved(root,meta)
        except f.NeedConfirm:
            f.guide(root,meta,args)
            assert seen[-2:]==['v1','v2']
            version = f.fit_saved(root,meta)
    data = b.read(root/'progress.json')
    report=b.read(root/'versions'/version['id']/'report.json')
    assert report['initial_front_run_id']=='fixture' and report['initial_front_source']=='saved_corners'
    assert len(report['initial_front_error_mm'])==6 and max(report['initial_front_error_mm'])<3
    assert b.read(root/'state.json')['current'] is None
    if station_prior:
        from station241 import verify_station
        shifted,_,bad_points,_,_=simulate(400,[0.,0.,0.,3.])
        try:
            verify_station(shifted[:2],bad_points)
        except ValueError as exc:
            assert 'offsets failed' in str(exc)
        else:
            raise AssertionError('Incorrect table height accepted')
    q = quant(np.array(arm.REF['demo_initial'])-np.r_[0.,delta[:3],0.,0.])
    frames.update(front=img,wrist=points[-1]['wrist'])
    assert attempt()['Front camera to base']=='PENDING'
    blocked()
    b.switch(root,'activate',meta,version['id'])
    blocked()
    print(c.execute('check','stack'))
    assert c.field_ready and (root/'last_check.png').is_file()
    assert b.read(root/'check_report.json')['rows'][-1]['status']=='PASS'
    import json
    events=root/'events.jsonl'
    def logged():
        return [json.loads(line) for line in events.read_text(encoding='utf8').splitlines()]
    assert any(row.get('issue')=='no_active_profile' for row in logged())
    assert any(row.get('issue')=='activation_pending' for row in logged())
    assert any('标定' in row.get('error','') for row in logged())
    c.field_ready=(c.field_ready[0],time.monotonic()-121,c.field_ready[2])
    blocked()
    assert logged()[-1]['issue']=='check_expired'
    c.execute('check','stack')
    # Editing the informational report must not create or revoke a token.
    (root/'check_report.json').unlink()
    targets = []
    noise = np.random.default_rng(241)
    class EndTrial(Exception): pass
    def collect(robot,target):
        assert target.shape==(6,) and np.isfinite(target).all()
        targets.append(target.copy())
        if len(targets)==8: raise EndTrial()
        # New virtual exposures after each control tick, with small sensor noise.
        for k,base in [('front',img), ('wrist',points[-1]['wrist'])]:
            frames[k] = (base + noise.integers(-1,2,base.shape,dtype=np.int16)).clip(0,255).astype('uint8')
        return dict(zip((k+'.pos' for k in arm.ORDER),target))
    c.enable_hold = lambda *args: None
    c.send = collect
    initial_handlers=list(mod.RUN_LOG.handlers)
    with b.mirror(mod,root,b.CTX):
        try:
            c.execute('run','stack')
        except EndTrial:
            pass
    assert mod.RUN_LOG.handlers==initial_handlers
    assert len(targets)==8 and np.max(abs(np.array(targets)-q/scale)) > 0.1
    summary=logged()[-1]
    assert summary['driver_returns']==7 and summary['post_send_reads']==7,summary
    assert summary['motion']=='target_changed_no_encoder_change',summary
    original=[r['data']['event'] for r in logged() if r['event']=='console' and r['id']==summary['id']]
    assert original.count('command_sent')==7 and 'measured' in original and 'policy_targets' in original,original
    blocked()
    assert logged()[-1]['issue']=='check_required'
    if arm.REF['station']=='233':
        # Frozen synthetic feed during a low start. Use a short mock deadline.
        frames.update(front=img,wrist=points[-1]['wrist'])
        c.execute('check','stack')
        c.send=lambda robot,target:dict(zip((k+'.pos' for k in arm.ORDER),target))
        with b.mirror(mod,root,b.CTX),patch.object(mod,'TASK_RUN_SECONDS',1.2):
            c.execute('run','stack')
        end=logged()[-1]
        assert end['motion']=='hold' and end['reason']=='invalid_or_frozen_view',end
    if log:shutil.copyfile(events,log)
    print('PASS | parsed UTF-8 JSONL, expiry, driver feedback, unverified calibration')
    print('PASS | diagnostic Check,',len(data['samples']),'samples, activation, Check, eight offline Run targets, stale Run blocked.')
    print('Largest change from initial state (native units):',np.max(abs(np.array(targets)-q/scale)))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick',action='store_true')
    parser.add_argument('--station-prior',action='store_true')
    parser.add_argument('--upgrade',action='store_true')
    parser.add_argument('--first',action='store_true')
    parser.add_argument('--log',type=Path,help='Save simulated events for review')
    for key in ('kit','console','adapter'):
        parser.add_argument('--'+key,type=Path,required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        trial(args.kit.resolve(),args.console,args.adapter,Path(folder),args.quick,
              args.station_prior or args.upgrade,args.upgrade,args.log,args.first)
