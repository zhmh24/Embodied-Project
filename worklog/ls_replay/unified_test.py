"""Offline one-window integration test. No real motors, GUI or permanent station files."""
from scenario import *
from types import SimpleNamespace as NS
from unittest.mock import patch
import tempfile,time
sid,folder=sys.argv[1:]
os.environ.update(LS_WIDE='1',LS_REUSE='1',CHECK_GUI='1',LEFT_MODEL='clearance')
_,kit=init(sid,folder)
import field as f, ls_console as ls, sim_fit
from station241 import arm,review_camera,top
from rehearse241 import draw,quant,simulate
b=ls.b
mod=b.load_console(console)

def blocked(fn,word):
    try:fn()
    except (ValueError,RuntimeError) as exc:
        if word not in str(exc):raise
        return str(exc)
    raise AssertionError(word)

def main(tmp):
    root=tmp/'day'
    meta=b.new_session(root)
    cfg,truth,physical=rig(sid,'sort')
    right,left,jaws=sim_fit.samples
    data=read(results/(sid+'_wide.json'))
    camera=review_camera(data['truth'])
    rows,jaw,pts,_,_=simulate(410,data['truth_delta'],far=315)
    for i,(x,y) in enumerate([(151,-82),(151,82),(315,82),(315,-82),(205,34),(251,-32)]):
        pts[i]['front']=draw(camera.project(top.cube([x,y,[-13,21,-7,6,13,-18][i]])))
    arms={'right_arm':('R','so101_rf'),'left_arm':('L','so101_lf')}
    ctrl=mod.Controller(arms,{},submission=b.POLICY)
    ctrl.camera_ports={'right_wrist':'W','left_wrist':'V','front':'F'}
    router=ls.install_unified(mod,root,meta)
    class Var:
        def __init__(self,x=''):self.x=x
        def set(self,x):self.x=x
        def get(self):return self.x
    gui=NS(controller=ctrl,task=Var(),policy_path=Var(),prompt=Var(),status=Var(),
           refresh=lambda:None,update_title=lambda:None)
    def select(task):
        gui.task.set(task)
        mod.Console.select_task(gui)
        assert ctrl.submission==(b.POLICY if task=='stack' else ls.POLICY)
    q={k:np.zeros(6) for k in arms}
    def driver(side,sig):
        fields=('id','range_min','range_max','homing_offset','drive_mode')
        cal={k:NS(**dict(zip(fields,v))) for k,v in zip(arm.ORDER,sig)}
        return NS(calibration=cal,bus=NS(disconnect=lambda **kw:None),
                  get_observation=lambda:{k+'.pos':v for k,v in zip(arm.ORDER,q[side])})
    lsig=ls.LEFT_233 if sid=='233' else [[i+1,0,n,0,0] for i,n in enumerate(ls.LEFT_SPANS[sid])]
    drivers={'right_arm':driver('right_arm',arm.REF['signature']),'left_arm':driver('left_arm',lsig)}
    def connect(sides,robots,normalized):
        ctrl.scales={k:scale(cfg['spans'][k[:-4]]) for k in sides} if normalized else {}
        robots.update({k:drivers[k] for k in sides})
    def forbidden(*args,**kwargs):raise AssertionError('motor call')
    ctrl.open_robots=connect
    ctrl.configure_gripper_limits=ctrl.enable_hold=ctrl.run_lift=forbidden
    now=[0.]
    front=wrist=after=np.zeros((480,640,3),np.uint8)
    class Frames:
        def get(self,port):
            if getattr(ctrl,'top_withdraw',False) or getattr(router.sessions.get('sort'),'withdraw',False):
                return now[0],after[:,:,::-1]
            return time.monotonic(),(front if port=='F' else wrist)[:,:,::-1]
    ctrl.frames=Frames()
    stable=ls.stable_photo
    def photo(c,im,**kw):
        def advance(dt):now[0]+=dt
        return stable(c,im,clock=lambda:now[0],sleep=advance,**kw)
    def operate(op='check'):
        with patch.object(ls,'stable_photo',photo):
            return ctrl.execute(op,gui.task.get())
    def dry_run():
        # Run the course controller through its first policy action. Replace
        # every motor-facing call, recording the first bounded target only.
        sent=[]
        def send(side,robot,action):
            assert robot is drivers[side] and np.asarray(action).shape==(6,) and np.isfinite(action).all()
            sent.append(side)
        def lift(robots,task):
            obs=ctrl.observation('lift',task,robots)
            send('right_arm',robots['right_arm'],ctrl.action(obs,1)[0])
        with patch.object(ctrl,'configure_gripper_limits',lambda *a:None), \
             patch.object(ctrl,'enable_hold',lambda *a:None),patch.object(ctrl,'run_lift',lift), \
             patch.object(ctrl,'send_policy_target',send),patch.object(mod,'TASK_RUN_SECONDS',0):
            assert 'finished' in operate('run')
        assert sent==list(mod.TASKS[gui.task.get()].homes)
        blocked(lambda:operate('run'),'Check')
        print('PASS dry target',sid,gui.task.get(),sent)
    def cli(verb,*args):
        # Restrict the CLI's session path to this disposable directory.
        with patch.object(f,'HERE',tmp.parent),patch.object(sys,'argv',['field.py',verb,'day',*args]):
            f.main()
    select('stack')
    args=NS(quick=True,full=False,levels=None,top=False,repeat=False,redo=None,auto_photo=False)
    calls=[]
    def wait(path,key,label):
        nonlocal front,wrist,after
        assert len(calls)<50
        i=int(key[1:])-1
        point=pts[i]
        a=np.array(rows[i]['q'])
        if key.startswith('a'):a[5]=jaw[i]
        if key.startswith('p'):a=point['q']
        if key[0] in 'wt':a=point['wq']
        q['right_arm']=quant(a)/arm.SCALE
        wrist=point['wrist']
        front=point['front']
        if args.top and key.startswith('p'):
            after=front
            front=np.zeros_like(front)
            if key=='p2' and args.repeat_test:after=front
        def do_check(root,when,generation):
            assert b.read(root/'waiting.json')['key']==key
            blocked(operate,'sample saved')
            return await_record(root,when,generation)
        with patch.object(f,'await_sample',do_check):
            rec=real_wait(path,key,label)
        assert not (root/'waiting.json').exists()
        calls.append(key)
        return rec
    real_wait,await_record=f.wait,f.await_sample
    def survey():
        calls.clear()
        with patch.object(f,'wait',wait),patch('builtins.input',return_value='APPLY'):
            f.guide(root,meta,args)
        s=b.read(root/'state.json')
        return b.read(b.verify(root,s['current'],meta))
    initial=survey()
    assert len(calls)==20
    print('PASS quick',sid,len(calls))
    def stack():
        nonlocal front,wrist
        select('stack')
        front=draw(camera.project(top.cube([203,35,0])))
        draw(camera.project(top.cube([243,-36,0])),(25,183,25),front)
        wrist=pts[-1]['wrist']
        q['right_arm']=quant(np.array(arm.REF['demo_initial'])-np.r_[0,data['truth_delta'][:3],0,0])/arm.SCALE
        assert 'Geometry ready' in operate()
    def load_home(task):
        rows=read(base/(sid+'_'+task+'.json'))['items']
        deg=rows[0 if task=='sort' or sid=='233' else 1]['degrees']
        for side,v in zip(mod.TASKS[task].homes,deg):
            q[side]=np.asarray(v)/scale(cfg['spans'][side[:-4]])
    stack()
    dry_run()
    stack()
    drivers['right_arm'].calibration[arm.ORDER[0]].homing_offset+=1
    blocked(lambda:operate('home'),'不一致')
    drivers['right_arm'].calibration[arm.ORDER[0]].homing_offset-=1
    select('lift')
    assert ctrl.field_ready is None
    load_home('lift')
    front=draw(camera.project(top.cube([253,33,3])))
    assert 'Ready' in operate()
    dry_run()
    select('sort')
    blocked(operate,'terminal B')
    cli('sort')
    select('sort')
    def touch(index,paired=False):
        nonlocal front,after
        i=index//2 if index<8 or paired else index-4
        r,l=right[i],left[i]
        front=np.zeros_like(front)
        after=r['image']
        q['right_arm']=r['q']/scale(cfg['spans']['right'])
        q['left_arm']=l['q']/scale(cfg['spans']['left'])
        if index<8 and index%2==0:q['left_arm'][-1]=jaws[i]
        blocked(operate,'Saved.')
    for i in range(10):touch(i)
    s=router.sessions['sort']
    assert len(s.samples)==10 and s.candidate and not s.cfg['verified']
    assert s.candidate['front_from_base']==initial['front_from_base']
    import copy
    moved=copy.deepcopy(s.source)
    moved['front_from_base'][0][3]+=.011
    blocked(lambda:ls.solve_sort(moved,right[:4],left,jaws,ls.LEFT_SPANS[sid],reuse=True),'top disagreement')
    blocked(operate,'Review')
    blocked(lambda:operate('run'),'repeat Check')
    for idx in [9,10,4]:
        cli('redo',s.out.name,str(idx))
        blocked(operate,'next Check')
        for index in ([2,3] if idx==4 else [idx-1]):touch(index)
        assert len(s.samples)==10 and s.candidate and not s.pending
    cli('approve',s.out.name,s.sha)
    blocked(lambda:cli('redo',s.out.name,'1'),'已有待处理')
    load_home('sort')
    front=draw(camera.project(top.cube([210,144,5])))
    draw(camera.project(top.cube([251,208,-5])),(15,205,15),front)
    assert 'Ready' in operate()
    old=front
    dry_run()
    cli('sort')
    assert b.read(root/'state.json')['token']==s.token
    stack()
    select('sort')
    front=old
    load_home('sort')
    blocked(lambda:operate('run'),'repeat Check')
    assert 'Ready' in operate() and router.sessions['sort'] is s
    drivers['left_arm'].calibration[arm.ORDER[0]].homing_offset+=1
    blocked(operate,'mismatch' if sid=='233' else 'changed')
    blocked(lambda:operate('home'),'mismatch' if sid=='233' else 'changed')
    drivers['left_arm'].calibration[arm.ORDER[0]].homing_offset-=1
    assert 'Ready' in operate()
    cli('sort','--moved')
    blocked(lambda:operate('run'),'repeat Check')
    blocked(lambda:cli('approve',s.out.name,s.sha),'变化')
    select('lift')
    blocked(operate,'need right')
    select('stack')
    blocked(operate,'单臂区顶摄已停用')
    blocked(lambda:operate('run'),'重新 Check')
    blocked(lambda:operate('home'),'启用标定')
    select('sort')
    for i in range(12):touch(i,paired=True)
    pair=router.sessions['sort']
    assert pair.mode=='paired' and pair.candidate and len(pair.samples)==12
    cli('approve',pair.out.name,pair.sha)
    front=old
    load_home('sort')
    assert 'Ready' in operate()
    dry_run()
    select('stack')
    args.quick=False
    args.top=args.auto_photo=True
    for repeat in (False,True):
        args.repeat_test=repeat
        c=survey()
        assert len(calls)==6+int(repeat) and c['arms']==initial['arms']
        assert c['wrist_from_tip']==initial['wrist_from_tip']
        print('PASS top',sid,calls)
    select('sort')
    blocked(operate,'terminal B')
    print('PASS unified routing, approval, 3 redos, camera movement, signature, old tickets',sid)

with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)/'sessions'
    root.mkdir()
    main(root)
