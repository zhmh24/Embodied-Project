"""Offline course Check rehearsal. Stub drivers have no actuators or camera I/O."""
from scenario import *
import tempfile,types,time
sid,folder=sys.argv[1:]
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
    class Feed:
        def get(self,key):
            assert key in 'FWV'
            return time.monotonic(),img[:,:,::-1]
    def operate(op='check'):
        ctrl.frames=Feed()
        with patch.object(b,'verify',return_value=None):
            return ctrl.execute(op,task)
    blocked(lambda:operate('run'),'repeat Check')
    values={k:np.zeros(6) for k in side}
    if task=='sort':
        right,lft,jaws=sim_fit.samples
        test_left=[dict(a) for a in lft]
        test_left[-1]['uv']=test_left[-1]['uv']+np.array([19.,0.])
        blocked(lambda:ls.solve_sort(cfg,right,test_left,jaws,LEFT_SPANS[sid]),'left registration')
        items=[('left',np.r_[np.zeros(5),w],right[0]['image']) for w in jaws]
        for name,records in [('right',right),('left',lft)]:
            for item in records:
                items.extend([(name,item['q'],item['image'])]*2)
        for name,q,img in items:
            values[name+'_arm']=q/scale(cfg['spans'][name])
            blocked(operate,'Saved.')
        assert len(session.samples)==32 and session.candidate
        blocked(lambda:operate('run'),'repeat Check')
        b.atomic(path/'request.json',dict(operation='approve',value=session.sha))
        session.requests()
        assert session.cfg['verified']
    cam=review_camera(cfg)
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
    print('OK fake controller',sid,task)
for task in ['lift','sort']:
    with tempfile.TemporaryDirectory() as p:test(task,Path(p))
