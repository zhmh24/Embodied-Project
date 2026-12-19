"""Exercise packaged Lift/Sort against the lab console and adapter with fake devices."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

from check_lab import stub


def shared_camera(bench, project, controller, task, rgb, run, first=False):
    """Temporary fixture only. Verify reuse, raw tape alignment and a changed camera."""
    import numpy as np
    from station241 import PRIORS, top, review_camera
    from track1.table_alignment import LINES
    from rehearse241 import draw
    b = bench.b
    folder = project/'fixture'
    cfg = dict(PRIORS, front_from_base=np.c_[top.AXES, -top.AXES@[.232,.179,.420]].tolist())
    pose = review_camera(cfg)
    y,x = np.mgrid[0:480,0:640]
    uv = np.stack([x,y],axis=-1).reshape(-1,2)
    rays = np.c_[pose.rays(uv),np.ones(len(uv))]@pose.rot
    xy = pose.pos[:2]/1000-.42*rays[:,:2]/rays[:,2:]
    stripes = abs(xy@LINES[:,:2].T+LINES[:,2])<.009
    tape = stripes.any(axis=1)
    image = np.repeat(np.where(tape,18,216).astype('uint8').reshape(480,640,1),3,axis=2)
    draw(pose.project(top.cube([230.,140. if task=='sort' else 0.,0.])),(210,25,25),image)
    if task=='sort':
        draw(pose.project(top.cube([230.,218.,0.])),(25,180,25),image)
    if first:
        rgb[:] = image
        get=controller.frames.get
        reads=[]
        def missing_once(key):
            if not reads:
                reads.append(key)
                return None
            return get(key)
        with patch.object(controller.frames,'get',side_effect=missing_once):
            assert 'passed' in controller.execute('check',task)
        assert reads
        run()
        # Isolate the fallback from motion. Simulate an empty first IK plan.
        policy=controller.policy.policy
        with patch.object(policy,'trace') as trace, patch('lift_sort_v2_policy.DummyPolicy._path',
                                                        side_effect=[iter(()),iter(['alt'])]) as plan:
            assert list(policy._path(None,'red','right',np.array([.23,.05]),np.array([1,0,0])))==['alt']
            assert plan.call_args.args[-1] is None
            trace.log.assert_called_once_with('pickup_axis_retry',side='right',color='red')
        with patch('lift_sort_v2_policy.DummyPolicy._path',return_value=iter(['started'])) as plan:
            assert list(policy._path(None,'red','right',np.array([.23,.05]),np.array([1,0,0])))==['started']
            assert plan.call_count==1
        from track1.field_table import INNER
        path = project/'calibration'/'camera_views.json'
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(dict(front=dict(observed=pose.project(INNER*1000)[[0,1,3,2]].tolist()))))
        rgb[:] = image
        rgb[tape.reshape(480,640)] = 216
        rgb[rgb[:,:,0]==210] = (50,21,21)
        rgb[rgb[:,:,1]==180] = (19,50,19)
        with patch('live_start.stripe_evidence',return_value=[5.]):
            message = controller.execute('check',task)
            assert 'unverified' in message and 'Camera fit uncertain' in message
            run()
        return
    meta = b.new_session(folder)
    cfg.update(station=meta['station'],domain=meta['domain'],valid_for_hardware=True,
               urdf=str(b.COURSE_URDF), offline_only=False, visual_feedback=True, auto_table=True,
               stack_station=dict(station=meta['station'], session=meta['session'], verified=True,
                                  view='raw',check_mm=[1.1,1.4]))
    uid = b.key()
    files = folder/'versions'/uid
    files.mkdir()
    b.atomic(files/'profile.json',cfg)
    b.atomic(files/'report.json',{})
    version = dict(id=uid, sha=b.digest(files/'profile.json'), report=b.digest(files/'report.json'),
                   binding=[*controller.arms['right_arm'],str(controller.camera_ports['front']),'wrist'])
    b.atomic(folder/'state.json',dict(current=version))
    args = SimpleNamespace(stack='fixture',task=task)
    with patch.object(bench,'session',return_value=folder):
        camera,_,backup = bench.camera(args,controller)
        assert 'stack_station' not in camera and camera['auto_table']
        assert backup['check_mm']==[1.1,1.4]
        with patch.dict(controller.camera_ports,front='different'):
            try:
                bench.camera(args,controller)
            except ValueError as exc:
                assert 'binding' in str(exc)
            else:
                raise AssertionError('Changed camera accepted')
        rgb[:] = image
        original = bench.camera
        with patch.object(bench,'camera',side_effect=lambda a,c:original(args,c)):
            assert 'passed' in controller.execute('check',task)
            run()
            assert 'count' in controller.policy.policy.table_fit
            # Remove only the dark tape. Keep camera, cubes and state identical.
            bare = image.copy()
            bare[tape.reshape(480,640)] = 216
            rgb[:] = bare
            with patch.object(bench,'camera',return_value=(camera,files/'profile.json',None)):
                try:
                    controller.execute('check',task)
                except ValueError as exc:
                    assert 'Insufficient tape' in str(exc)
                else:
                    raise AssertionError('Used a backup without measured evidence')
            # Hide one stripe, then displace the others by 10 mm.
            partial = stripes[:, :3].any(axis=1).reshape(480,640)
            rgb[partial] = 18
            assert 'passed' in controller.execute('check',task)
            assert controller.policy.policy.table_fit['source']=='stack_block_calibration'
            rgb[:] = bare
            moved = (abs(xy@LINES[:3,:2].T+LINES[:3,2]-.010)<.009).any(axis=1)
            rgb[moved.reshape(480,640)] = 18
            try:
                controller.execute('check',task)
            except ValueError as exc:
                assert 'conflicts with Stack camera' in str(exc), str(exc)
            else:
                raise AssertionError('Ignored conflicting stripe evidence')
            # A crooked fourth edge is different from a camera shift.
            crooked = abs(xy @ LINES[3,:2] + LINES[3,2] - .009 - .035*(xy[:,0]-.23)) < .009
            rgb[:] = bare
            rgb[partial | crooked.reshape(480,640)] = 18
            assert 'passed' in controller.execute('check',task)
            assert controller.policy.policy.table_fit['supported']==[True,True,True,False]
            run()
            rgb[:] = bare
            assert 'passed' in controller.execute('check',task)
            run()
            assert controller.policy.policy.table_fit['source']=='stack_block_calibration'


def trial(kit, console, adapter, project, task, log, first_attempt=False):
    sys.path.insert(0, str(kit))
    import bench
    import numpy as np
    from track1.arm_spec import JOINT_NAMES
    from track1.stack_v2 import ConsoleLocator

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
    stub('setup_left_follower', LEFT_ID='so101_lf')
    stub('arm_port_finder', ArmPortFinder=None)

    def lift_loop(observe, action, send, wait, *, seconds):
        for _ in range(1400):
            send(action(observe()))
            if c.policy.policy.done:
                return
        raise AssertionError('Mock Lift timeout')

    stub('lift_loop', JOINTS=list(JOINT_NAMES), PROMPT='lift the cube', RATE=30, run_lift=lift_loop)
    desktop = bench.b.load_console(project)
    selected = []
    dual = task == 'sort'
    sides = list(desktop.TASKS[task].homes)
    scales = {'right_arm':desktop.normalized_scale(bench.field.arm.SPANS[:5])}
    if dual:
        scales['left_arm'] = desktop.normalized_scale([2555,2386,2203,2280,4095])
    camera = project/'measured-format.json'
    k = np.array([[600,0,320],[0,600,240],[0,0,1.]])
    t = np.array([[1,0,0,-.23],[0,-1,0,.179 if dual else 0],[0,0,-1,.5]])
    cfg = dict(front_K=k.tolist(), front_from_base=t.tolist(), visual_feedback=True)
    loc = ConsoleLocator(k, t)
    rgb = np.zeros((480,640,3),dtype=np.uint8)
    for x,y,ch in ([(.23,.14,0),(.23,.218,1)] if dual else [(.23,0.,0)]):
        a,b,u,v = np.rint(loc._projected_bounds(loc.corners+[x,y,0])).astype(int)
        rgb[b:v,a:u,ch] = 220
    writes = []
    state = {}
    class Feed:
        def get(self, key):
            return time.monotonic(), rgb[:,:,::-1].copy()

    def robot(side):
        def position():
            return dict(zip((j+'.pos' for j in JOINT_NAMES), state[side]))
        def send(target):
            values = np.array([target[j+'.pos'] for j in JOINT_NAMES])
            assert np.isfinite(values).all()
            writes.append((side, values))
            assert len(writes) < 2800
            if c.policy.policy.phase.startswith(side.split('_')[0]):
                if c.policy.policy.phase.endswith(('close','lift','carry','lower')):
                    width = 28 if side == 'left_arm' else json.loads((kit/'initial.json').read_bytes())['held_width_pct']
                    values[5] = max(width, values[5])
            state[side] = values
            return target
        bus = SimpleNamespace(disconnect=lambda **kw: None)
        return SimpleNamespace(bus=bus, get_observation=position, send_action=send, configure=lambda:None)

    def connect(names, robots, *, normalized):
        assert normalized and list(names) == sides
        c.scales = scales
        if first_attempt:
            # Newer consoles notify the policy before the first camera frame.
            # The enhanced tests still exercise the older callback-free adapter.
            c.policy.policy.set_normalized_scales(scales)
            assert not c.policy.policy.arms
        for side in sides:
            # Distinguish the observed reset from the console's mean target.
            observed = np.array(bench.field.arm.REF['demo_initial'] if side=='right_arm'
                                else [-4.34,-92.,80.,69.,-2.18,14.37])
            assert np.all(abs(observed-names[side])<=desktop.HOME_TOLERANCE)
            state[side] = observed/scales[side]
            robots[side] = robot(side)

    class Window:
        def __init__(self, root, controller):
            nonlocal c
            c = controller
            self.task = SimpleNamespace(set=selected.append)
            self.port_finder = None
            self.cameras = SimpleNamespace(close=lambda: None)
            assert c.normalized and not c.match_lighting and c.submission == bench.POLICY
            assert bool(c.arms['left_arm'][0]) == dual
            c.frames = Feed()
            c.open_robots = connect
            c.enable_hold = lambda *a: None
            c.gate.latched.wait = lambda *a: False
        def select_task(self): pass

    c = None
    def run():
        # Advance only the fake Sort deadline once the whole policy has completed.
        writes.clear()
        clock = SimpleNamespace(time=time.time, monotonic=lambda: time.monotonic() +
                                (46 if dual and c.policy.policy.done else 0))
        with patch.object(desktop, 'time', clock):
            c.execute('run', task)
        assert c.policy.policy.done

    def exercise():
        assert selected == [task]
        if first_attempt:
            shared_camera(bench,project,c,task,rgb,run,True)
            return
        for bad, expected in [(None, 'FileNotFoundError'), (dict(cfg,offline_only=True), 'matching measured'),
                              ({'front': {}}, 'front_K')]:
            if bad is not None:
                camera.write_text(json.dumps(bad))
            try:
                c.execute('check', task)
            except (ValueError,FileNotFoundError) as exc:
                assert expected in repr(exc), repr(exc)
            else:
                raise AssertionError('Accepted invalid camera')
        assert not writes
        simple = rgb.copy()
        shared_camera(bench, project, c, task, rgb, run)
        writes.clear()
        rgb[:] = simple
        camera.write_text(json.dumps(cfg))
        assert 'passed' in c.execute('check', task)
        assert not writes
        for side in sides:
            np.testing.assert_allclose(c.policy.policy.scales[side.split('_')[0]], scales[side])
        run()

    sys.argv = [str(kit/'bench.py'),task,'mock','--project',str(project),'--camera',str(camera)]
    if first_attempt:
        del sys.argv[-2:]
    with patch.object(bench,'session',return_value=project/'trial'), \
            patch.object(bench.b,'load_console',return_value=desktop), \
            patch.object(desktop,'Console',Window), \
            patch.object(desktop.tk,'Tk',return_value=SimpleNamespace(mainloop=exercise)):
        bench.main()
    path = project/'trial/events.jsonl'
    rows = [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]
    assert not any(r['event'] in ('diagnostic_error','console_copy_error') for r in rows)
    ends = [r for r in rows if r['event']=='end']
    if first_attempt:
        assert [r['op'] for r in ends]==['check','run']*2
        for end in ends:
            routes = [r for r in rows if r['event']=='clearance_route' and r['id']==end['id']]
            assert routes[0]['side']=='right' and routes[0]['phase']=='approach'
            assert routes[0]['elbow_deg']>0 and routes[0]['rejected']
            if dual and end['op']=='run':
                assert {(r['side'],r['phase']) for r in routes}=={
                    (s,phase) for s in ('left','right') for phase in ('approach','park')}
                assert all(r['minimum_mm']['other_arm']>=8. for r in routes)
        assert any(r['event']=='image_retry' and r['reason']=='missing_frame' for r in rows)
        assert [r['source'] for r in rows if r['event']=='live_registration']==['live_tape']*2+['saved_corners']*2
        assert any(r['event']=='camera_quality_warning' and r['id']==ends[-1]['id']
                   and r['stripe_errors_mm']==[5.] for r in rows)
        assert any(r['event']=='pickup_refit' and r['id']==ends[-1]['id']
                   and r['xy_mm'] is not None for r in rows)
        for end in ends[1::2]:
            assert end['done'] and all(end['arms'][s]['motion']=='encoder_change' for s in sides)
        if log:shutil.copyfile(path,log)
        print('PASS first', task, ends[-1]['phase'],len(writes),'mock returns with live and saved views')
        return
    assert 'FileNotFoundError' in ends[0]['error']
    backups = [r for r in rows if r['event']=='camera_fallback']
    assert [r['op'] for r in backups]==['check','check','run','check','run']
    assert backups[-1]['stripe_offset_px']==[None]*4
    runs = [r for r in ends if r['op']=='run']
    assert len(runs)==4 and all(r['done'] and r['status']=='returned' for r in runs)
    assert all(r['arms'][s]['motion']=='encoder_change' for r in runs for s in sides)
    assert [r['id'] for r in runs[1:3]]==[r['id'] for r in backups if r['op']=='run']
    assert ends[-2]['status']=='returned'
    final = ends[-1]
    assert final['status']=='returned' and final['done']
    assert final['phase']==('left_park' if dual else 'right_lift')
    assert all(final['arms'][s]['motion']=='encoder_change' for s in sides)
    commands = [r['data'] for r in rows if r['event']=='console' and r['id']==final['id']
                and r['data']['event']=='command_sent']
    assert len(commands)==len(writes)
    for side in sides:
        assert sum(msg['arm']==side for msg in commands)==final['arms'][side]['driver_returns']
    if dual:
        first = next(r for r in rows if r['event']=='policy' and r['phase'] in ('left_approach','left_unfold'))
        assert all(r['ts']>first['ts'] for r in rows if r['event']=='encoder_change' and r['arm']=='left_arm')
    if log:
        shutil.copyfile(path, log)
    print('PASS', task, final['phase'], len(commands), 'driver returns, per-arm encoders, rejected bad cameras')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',choices=['lift','sort'])
    parser.add_argument('--first',action='store_true')
    parser.add_argument('--log',type=Path)
    for key in ('kit','console','adapter'):
        parser.add_argument('--'+key,type=Path,required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        trial(args.kit.resolve(),args.console,args.adapter,Path(folder),args.task,args.log,args.first)
