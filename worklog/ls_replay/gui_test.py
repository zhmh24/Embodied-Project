"""Offline course Check rehearsal. Stub drivers have no actuators or camera I/O."""
from scenario import *
import tempfile,types,time
sid,folder,*opts=sys.argv[1:]
mode=opts[0] if opts else 'paired'
noisy='noisy' in opts
if noisy and mode=='full':raise ValueError('recovery requires shared points')
if mode=='full':
    os.environ['LS_FULL']='1'
else:
    os.environ.pop('LS_FULL',None)
kit=Path(folder).resolve()/('field_'+sid)
sys.path.insert(0,str(kit))
os.environ['CHECK_GUI']='1'
os.environ['LEFT_MODEL']='clearance'
import ls_console as ls,sim_fit
from ls_fit import LEFT_SPANS,LEFT_233
from station241 import arm,review_camera,top
from rehearse241 import draw
from ls_session import context
from types import SimpleNamespace as NS
from unittest.mock import patch
b=ls.b
project=console
def blocked(f,contains):
    try:f()
    except (ValueError,RuntimeError) as e:
        if contains not in str(e):raise
        return str(e)
    raise AssertionError(contains)
def test(task,path):
    cfg,t,s=rig(sid,task)
    mod=b.load_console(project)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)/'test'
        b.new_session(root,True)
        blocked(lambda:ls.Session(root,task,'testing'),'activate calibration')
    session=object.__new__(ls.Session)
    session.root=path
    session.task=task
    session.cfg=cfg
    session.source=cfg
    # In-memory fake equipment path. Never save or activate a station profile.
    cfg['domain']='measured'
    session.id=cfg['session']
    session.cfg['verified']=task=='lift'
    session.token='test'
    session.meta={}
    session.left_id='test_left'
    session.binding=None
    session.signatures=session.ready=session.candidate=None
    session.samples=[]
    session.pending=[]
    session.steps=ls.sequence(mode)
    session.mode=mode
    session.out=path
    session.version={'binding':['R','so101_rf','F','W']}
    b.atomic(path/'state.json',{'token':'test'})
    ls.install(mod,session)
    arms={'right_arm':('R','so101_rf'),'left_arm':('L','test_left')}
    ctrl=mod.Controller(arms,{},submission=ls.POLICY)
    ctrl.camera_ports={'right_wrist':'W','left_wrist':'V','front':'F'}
    side=list(mod.TASKS[task].homes)
    def robot(sig,key):
        cal={k:NS(**dict(zip(('id','range_min','range_max','homing_offset','drive_mode'),v))) for k,v in zip(arm.ORDER,sig)}
        def get():return {k+'.pos':q for k,q in zip(arm.ORDER,values[key])}
        return NS(calibration=cal,bus=NS(disconnect=lambda **kw:None),get_observation=get)
    left=LEFT_233 if sid=='233' else [[i+1,0,n,0,0] for i,n in enumerate(LEFT_SPANS[sid])]
    devices={'right_arm':robot(arm.REF['signature'],'right_arm'),'left_arm':robot(left,'left_arm')}
    def open_drivers(sides,robots,normalized):
        assert normalized
        ctrl.scales={k:scale(cfg['spans'][k[:-4]]) for k in sides}
        robots.update({k:devices[k] for k in sides})
    ctrl.open_robots=open_drivers
    ctrl.configure_gripper_limits=lambda *a:(_ for _ in ()).throw(AssertionError('no motor calls'))
    img=np.zeros((480,640,3),np.uint8)
    now=[0.]
    moved=False
    def advance(dt):
        now[0]+=dt
    stable=ls.stable_photo
    def photo(c,before):
        return stable(c,before,clock=lambda:now[0],sleep=advance)
    class Feed:
        def get(self,key):
            assert key in 'FWV'
            if getattr(session,'withdraw',False):
                rgb=np.roll(img,14,axis=1) if moved else img
                return now[0],rgb[:,:,::-1]
            if task=='sort' and not session.cfg['verified'] and mode!='full':
                return time.monotonic(),np.zeros_like(img)
            return time.monotonic(),img[:,:,::-1]
    def operate(op='check'):
        ctrl.frames=Feed()
        with patch.object(b,'verify',return_value=None),patch.object(ls,'stable_photo',photo):
            return ctrl.execute(op,task)
    blocked(lambda:operate('run'),'repeat Check')
    values={k:np.zeros(6) for k in side}
    if task=='sort':
        right,lft,jaws=sim_fit.samples
        if noisy:
            from center_trials import perturb
            jitter=np.random.default_rng(135899).normal(size=(2,2,8,3))[-1]*[2.,2.,1.]
            right=perturb(s,'right',right)(jitter[0])
            lft=perturb(s,'left',lft)(jitter[1])
            # Discard the simulator's left solution and extrinsics.
            for key in ('arms','bases','tables','jaws'):cfg[key].pop('left',None)
            cfg.pop('front_from_base',None)
        test_left=[dict(a) for a in lft]
        test_left[-1]['q']=test_left[-1]['q'].copy()
        test_left[-1]['q'][1]+=4.
        blocked(lambda:ls.solve_sort(cfg,right,test_left,jaws,LEFT_SPANS[sid]),'left registration')
        items=[('left',np.r_[np.zeros(5),w],right[0]['image']) for w in jaws]
        if mode=='full':
            for name,records in [('right',right),('left',lft)]:
                for item in records:
                    items.extend([(name,item['q'],item['image'])]*2)
        else:
            if mode=='paired':
                items=[]
            for r,l in zip(right,lft):
                items.extend([('right',r['q'],r['image']),('left',l['q'],l['image'])])
            ctrl.frames=Feed()
            session.withdraw=True
            img=right[0]['image']
            blocked(lambda:photo(ctrl,img),'No stable')
            with patch.object(ctrl.frames,'get',return_value=(0.,img[:,:,::-1])):
                blocked(lambda:photo(ctrl,np.zeros_like(img)),'No stable')
            session.withdraw=False
            if mode=='paired':
                values['left_arm'][-1]=jaws[0]
                values['right_arm']=right[0]['q']/scale(cfg['spans']['right'])
                blocked(operate,'Saved.')
                values['left_arm']=lft[0]['q']/scale(cfg['spans']['left'])
                moved=True
                blocked(operate,'Red moved')
                moved=False
                assert not session.samples and not b.read(path/'samples.json')['data']
        for name,q,img in items:
            if mode=='paired' and name=='right' and len(session.samples)<8:
                values['left_arm'][-1]=jaws[len(session.samples)//2]
            values[name+'_arm']=q/scale(cfg['spans'][name])
            blocked(operate,'Saved.')
        assert len(session.samples)==dict(full=32,solo=16,paired=12)[mode] and session.candidate
        if mode!='full':
            n=3 if mode=='paired' else 7
            b.atomic(path/'request.json',dict(operation='redo',value=n+1))
            blocked(operate,'next Check')
            assert len(session.samples)==n-1 and len(session.pending)==8
            assert not session.candidate and not session.cfg['verified']
            for name,q,img in items[n-1:n+1]:
                if mode=='paired' and name=='right':
                    values['left_arm'][-1]=jaws[1]
                values[name+'_arm']=q/scale(cfg['spans'][name])
                blocked(operate,'Saved.')
            assert not session.pending and session.candidate
            if mode=='paired':
                # A bad held-out contact must retain the other five pairs.
                def redo_last(corrupt):
                    b.atomic(path/'request.json',dict(operation='redo',value=12))
                    blocked(operate,'next Check')
                    values['right_arm']=right[-1]['q']/scale(cfg['spans']['right'])
                    blocked(operate,'Saved.')
                    q=lft[-1]['q'].copy()
                    q[1]+=4.*corrupt
                    values['left_arm']=q/scale(cfg['spans']['left'])
                    blocked(operate,'left registration' if corrupt else 'Saved.')
                img=right[-1]['image']
                redo_last(True)
                assert len(session.samples)==12 and not session.candidate
                blocked(operate,'redo')
                assert session.retry_number==11
                redo_last(False)
                assert session.candidate
        assert bool(session.recovered)==noisy
        before=(session.sha,len(session.samples))
        blocked(operate,session.hint())
        assert (session.sha,len(session.samples))==before
        if noisy:
            assert 'Six-point' in session.hint()
            assert 'recovery' in b.read(path/'candidate.json')['report']
        for name in (['right'] if noisy else ['right','left']):
            assert np.allclose(session.candidate['arms'][name]['joint_zero_deg'],
                               cfg['arms'][name]['joint_zero_deg'],atol=.001)
        blocked(lambda:operate('run'),'repeat Check')
        b.atomic(path/'request.json',dict(operation='approve',value=session.sha))
        session.requests()
        assert session.cfg['verified']
    cam=review_camera(t if noisy and task=='sort' else cfg)
    if task=='sort':
        img=draw(cam.project(top.cube([210,144,5])))
        draw(cam.project(top.cube([251,208,-5])),(15,205,15),img)
    else:
        img=draw(cam.project(top.cube([253,33,3])))
    order=read(base/(sid+'_'+task+'.json'))['items']
    q=order[0 if task=='sort' or sid=='233' else 1]['degrees']
    values={k:np.asarray(v)/scale(cfg['spans'][k[:-4]]) for k,v in zip(side,q)}
    assert 'Ready' in operate()
    wrong=devices['right_arm'].calibration['gripper']
    wrong.homing_offset+=1
    blocked(operate,'mismatch')
    wrong.homing_offset-=1
    blocked(lambda:operate('run'),'repeat Check')
    assert 'Ready' in operate()
    ctrl.camera_ports['front']='G'
    blocked(operate,'check right')
    assert not context
    print('OK fake controller',sid,task,mode,'noisy' if noisy else 'clean')
for task in ['lift','sort']:
    with tempfile.TemporaryDirectory() as p:test(task,Path(p))
