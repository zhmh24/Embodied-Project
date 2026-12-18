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


def trial(kit, console, adapter, project, quick=False):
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
    meta = b.new_session(root, offline=True)
    b.install(mod,root,meta)
    fields = ('id','range_min','range_max','homing_offset','drive_mode')
    signature = arm.REF['signature']
    calibration = {k: SimpleNamespace(**dict(zip(fields,v))) for k,v in zip(arm.ORDER,signature)}
    scale = mod.normalized_scale([v[2]-v[1] for v in signature[:5]])
    np.testing.assert_allclose(scale,arm.SCALE)
    q = np.arange(6.)+1.
    np.testing.assert_allclose(field_units.normalized_to_degrees(q,scale),q*scale)
    np.testing.assert_allclose(field_units.degrees_to_normalized(q*scale,scale),q)
    rows,jaws,points,_,img = simulate(400,[.4,-.7,-.4,-1.6])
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
    def blocked():
        try:
            c.execute('run','stack')
        except ValueError as exc:
            assert 'Check' in str(exc), str(exc)
            return
        raise AssertionError('Run was allowed without a recent Check')
    blocked()
    q = quant(np.array(arm.REF['demo_initial'])-np.array([0,.4,-.7,-.4,0,0]))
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
    assert results['Front camera to base']=='MISSING' and results['Stack policy preflight']=='UNCHECKED'
    assert not (root/'progress.json').exists() and not (root/'last.json').exists()
    assert not list((root/'frames').iterdir())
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
    args = SimpleNamespace(mode='collect',quick=quick,full=False,top=False,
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
        assert len(seen)==(20 if quick else 39) and not (root/'candidate.json').exists()
        blocked()
        try:
            version = f.fit_saved(root,meta)
        except f.NeedConfirm:
            f.guide(root,meta,args)
            assert seen[-2:]==['v1','v2']
            version = f.fit_saved(root,meta)
    data = b.read(root/'progress.json')
    assert b.read(root/'state.json')['current'] is None
    q = quant(np.array(arm.REF['demo_initial'])-np.array([0,.4,-.7,-.4,0,0]))
    frames.update(front=img,wrist=points[-1]['wrist'])
    assert attempt()['Front camera to base']=='PENDING'
    blocked()
    b.switch(root,'activate',meta,version['id'])
    blocked()
    print(c.execute('check','stack'))
    assert c.field_ready and (root/'last_check.png').is_file()
    assert b.read(root/'check_report.json')['rows'][-1]['status']=='PASS'
    # Editing the informational report must not create or revoke a token.
    (root/'check_report.json').unlink()
    targets = []
    noise = np.random.default_rng(241)
    class EndTrial(Exception): pass
    def collect(side,robot,target):
        assert side=='right_arm' and target.shape==(6,) and np.isfinite(target).all()
        targets.append(target.copy())
        if len(targets)==8: raise EndTrial()
        # New virtual exposures after each control tick, with small sensor noise.
        for k,base in [('front',img), ('wrist',points[-1]['wrist'])]:
            frames[k] = (base + noise.integers(-1,2,base.shape,dtype=np.int16)).clip(0,255).astype('uint8')
    c.enable_hold = lambda *args: None
    c.send_policy_target = collect
    try:
        c.execute('run','stack')
    except EndTrial:
        pass
    assert len(targets)==8 and np.max(abs(np.array(targets)-q/scale)) > 0.1
    blocked()
    print('PASS | diagnostic Check,',len(data['samples']),'samples, activation, Check, eight offline Run targets, stale Run blocked.')
    print('Largest change from initial state (native units):',np.max(abs(np.array(targets)-q/scale)))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick',action='store_true')
    for key in ('kit','console','adapter'):
        parser.add_argument('--'+key,type=Path,required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        trial(args.kit.resolve(),args.console,args.adapter,Path(folder),args.quick)
