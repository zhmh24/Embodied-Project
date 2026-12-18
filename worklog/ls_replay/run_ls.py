"""Paired, closed-loop SAPIEN evaluation. No real buses or devices."""
from scenario import *
import io,time,contextlib,dataclasses,hashlib,types,traceback
folder,sid,task,tag,which,*indices=sys.argv[1:]
if which not in ('pair','old','new','no_fold'):raise ValueError(which)
if not tag.isidentifier():raise ValueError(tag)
repo,kit=init(sid,folder)
from station241 import COURSE_URDF,arm
from track1.stack_mount import nominal_wrist
from ls_session import context
from policy_adapter import PolicyFileAdapter
from joint_units import SINGLE_LIMITS_DEG
from field_rig_sim import rig_projection,mount
sys.path.insert(0,str(repo/'worklog/robust'))
import scene,cv2
from scipy.spatial.transform import Rotation
cv2.setNumThreads(1)
cfg,truth,physical=rig(sid,task)
survey=os.getenv('LS_SURVEY_RUN')
if survey:
    assert survey.isidentifier() and task=='sort' and which=='new'
    source=results/survey/sid
    trials=read(source/'trials.json')
    assert len(trials)>=1
out=results/tag
out.mkdir(exist_ok=True,parents=True)
data=read(base/(sid+'_'+task+'.json'))
if 'generalize' in tag and sid=='233':
    data['items']=[dict(item,seed=(174600 if 'unseen' in tag else 173600)+i) for i,item in enumerate(data['items']*10)]
sides=['left','right'] if task=='sort' else ['right']
span=np.array([data['spans'][s] for s in sides])
scales={s+'_arm':scale(row) for s,row in zip(sides,span)}
model=np.array([physical[s]['zero'] for s in sides])
jaw=np.array([physical[s]['gripper'] for s in sides])
uv=rig_projection(truth)
sim=scene.Scene(task,COURSE_URDF,{task:truth['front_from_base']})
e=sim.env
e.config=dataclasses.replace(e.config,max_steps=1350,success_hold_steps=15)
prompt={'sort':'sort the cubes by color','lift':'lift the cube'}[task]
homes=dict(lift=np.array([[8.16,-89.46,88.48,71.62,7.98,22.41]]),sort=np.array([[-4.34,-93.55,91.68,70.69,-2.18,14.37],[8.83,-87.42,89.96,70.31,3.60,22.48]]))
nominal=nominal_wrist(COURSE_URDF)
params=scene.sample
def draw(seed,size,domain):
    p=params(seed,size,domain)
    for k in ('front_mm','front_deg','wrist_mm','wrist_deg'):p[k]*=0
    p['focal']=1.
    return p
scene.sample=draw
fixture=out/(sid+task)
fixture.mkdir(exist_ok=True)
profile={k:cfg[k] for k in ('front_from_base','front_K','front_dist','rectified_K','wrist_K')}
profile.update(auto_table=False,visual_feedback=True)
if 'jaw' in tag:
    for s in sides:
        p=cfg['jaws'][s]
        profile[s+'_jaw']=[p[k] for k in ('close','width','approach')]
def files():
    def publish(temp,dest):
        try:
            os.replace(temp,dest)
        except PermissionError:
            if not dest.exists() or dest.read_bytes()!=temp.read_bytes():
                raise
            temp.unlink()
    path=fixture/'baseline.json'
    follower=fixture/'right.json'
    if not path.exists():
        temp=path.with_suffix(f'.{os.getpid()}.tmp')
        save(temp,profile)
        publish(temp,path)
    if not follower.exists():
        temp=follower.with_suffix(f'.{os.getpid()}.tmp')
        save(temp,{k:dict(range_min=v[1],range_max=v[2]) for k,v in zip(arm.ORDER,arm.REF['signature'])})
        publish(temp,follower)
    os.environ[task.upper()+'_V2_CALIBRATION']=str(path)
    os.environ['LIFT_V2_FOLLOWER']=str(follower)
files()
def decode(q):
    q=np.array(q).reshape(-1,6)
    a=np.rint((q[:,:5]+100)*span[:,:5]/200)
    x=np.deg2rad((a-span[:,:5]/2)*360/4095-model)
    w=np.rint(q[:,5]*span[:,5]/100)*100/span[:,5]
    return np.c_[x,np.deg2rad(-10+110*(w-jaw[:,0])/(jaw[:,1]-jaw[:,0]))].ravel()
def readq(q):
    q=np.rad2deg(np.array(q).reshape(-1,6))
    ticks=np.rint((q[:,:5]+model)*4095/360+span[:,:5]/2)
    width=jaw[:,0]+(q[:,5]+10)/110*(jaw[:,1]-jaw[:,0])
    return np.c_[np.clip(ticks/span[:,:5]*200-100,-100,100),np.rint(width*span[:,5]/100)*100/span[:,5]].astype('f')
def command(native):
    a=np.array(native,dtype=float).reshape(-1,6)
    ticks=np.floor((a[:,:5]+100)*span[:,:5]/200)
    w=np.floor(a[:,5]*span[:,5]/100)
    return decode(np.c_[ticks/span[:,:5]*200-100,w/span[:,5]*100])
def pose():
    return np.concatenate([r.get_qpos() for r in e.robots.values()])-sim.bias
def contacts():
    return sorted('/'.join(sorted(pair)) for pair in e._active_contacts()
        if not ('table' in pair and any(k.endswith(('base_link','_cube')) for k in pair)))
def reset(row):
    seed=row['seed']
    for s,robot in e.robots.items():
        b=physical[s]['base']
        robot.set_root_pose(scene.sapien.Pose(np.r_[np.array(b[:2]),-physical[s]['table']]*.001,
            Rotation.from_euler('z',b[2],degrees=True).as_quat(scalar_first=True)))
    sim.reset(seed,'mixed',task)
    if task=='lift':mount(types.SimpleNamespace(w=e.cameras['wrist']),scene,nominal,truth)
    deg=np.array(row['degrees'])
    native=deg/np.stack(list(scales.values()))
    q=decode(native)+sim.bias
    initial=q.copy()
    e._targets=q.astype('f')
    for i,r in enumerate(e.robots.values()):
        r.set_qpos(q[6*i:6*i+6])
        r.set_qvel(np.zeros(6))
    e._set_targets(e._targets)
    touches=set()
    for _ in range(4*e.config.substeps):
        e.scene.step()
        touches.update(contacts())
    sim.pending=[pose()+sim.bias for _ in range(sim.params['delay'])]
    sim.start=[a.pose.p.copy() for a,_ in sim.cubes]
    q=readq(pose())
    real=q*np.stack(list(scales.values()))
    home_ok=np.all(abs(real-homes[task])<=[20,18,12,12,15,8])
    return dict(key=row['key'],seed=seed,sid=sid,task=task,archive_deg=deg,initial=initial,
                measured=real,margin=bool(home_ok),initial_contacts=sorted(touches),layout=sim.start,
                params=sim.params,left_model=os.environ.get('LEFT_MODEL','symmetric'),physical=physical,
                calibration=hashlib.sha256(json.dumps(cfg,sort_keys=True,default=lambda x:np.array(x).tolist()).encode()).hexdigest())
def trial(row,version):
    r=reset(row)
    new=version in ('new','no_fold')
    context.clear()
    context.update(profile=cfg,task=task,domain='offline',session=cfg['session'],scales=scales)
    adapter=PolicyFileAdapter((kit/'ls_policy.py') if new else repo/'lift_sort_v2_policy.py')
    adapter.reset(task,normalized=True)
    if task=='sort':adapter.set_normalized_scales(scales)
    policy=adapter.policy
    if version=='no_fold':
        # Keep every original guard, calibration and phase except for the
        # initial elbow arc. Evaluate the direct approach in simulation only.
        def direct():
            cls=type(policy)
            valid=cls.prepare(policy)
            if valid:policy.to_open=[]
            return valid
        policy.prepare=direct
    q=readq(pose())
    images={}
    motion=[]
    stops=''
    elapsed=[]
    touch=set()
    bad=set()
    guarded=True
    step=e.scene.step
    def audit():
        step()
        if guarded:touch.update(contacts())
        for pair in e._active_contacts():
            if (any(n.startswith('left_') for n in pair) and any(n.startswith('right_') for n in pair)
                or 'table' in pair and any(n.endswith(('gripper_link','moving_jaw_so101_v1_link')) for n in pair)):
                bad.add('/'.join(sorted(pair)))
    e.scene.step=audit
    rng=np.random.default_rng([8217,row['seed']])
    try:
        if not r['margin']:stops='console_home'
        if r['initial_contacts']:stops='initial_contact'
        while not stops and e.steps<1350:
            calls=e.steps
            names=[]
            if calls%3==0:names.append('front')
            if task=='lift' and calls%2==0 and (
                    calls==0 or policy.phase=='right_approach'):names.append('wrist')
            if names:
                for k,a in e.render_cameras(*names).items():
                    if k=='front':
                        a=cv2.remap(a,uv,None,cv2.INTER_LINEAR)
                    images[k]=sim.lut[a,np.arange(3)]
                    if k=='front':
                        # Same sub-DN read noise model in both policies.
                        noise=rng.integers(-1,2,(480,640),dtype=np.int16)
                        front=images[k]
                        front[:,:,0]=np.clip(front[:,:,0].astype(np.int16)+noise,0,255)
            obs=dict(task=dict(name=task,prompt=prompt),state={s+'_arm':q[i] for i,s in enumerate(sides)},images=images)
            t=time.perf_counter()
            with contextlib.redirect_stdout(io.StringIO()):
                action=adapter.get_action(obs,strict=True)
            elapsed.append(time.perf_counter()-t)
            phase=policy.phase
            if not motion or motion[-1][1]!=phase:
                motion.append([calls,phase,np.round(q[:,5],3).tolist()])
            if getattr(policy,'issue',None):
                stops=policy.issue
                break
            target=action.reshape(-1,6)
            lo,hi=SINGLE_LIMITS_DEG.T
            sc=np.stack(list(scales.values()))
            target=np.clip(target,np.maximum(lo/sc,[-100]*5+[0]),np.minimum(hi/sc,100))
            guarded=phase in ('ready','confirm','reacquire') or phase.endswith(('_unfold','_approach'))
            done=policy.done
            n=min(30 if done else 1,1350-e.steps)
            states=sim.advance([command(target)]*n)
            q=readq(states['q'][-1])
            if touch or bad:
                stops='startup_contact' if touch else 'motion_contact'
            if done:break
        if not stops and not policy.done:stops='timeout'
    except (RuntimeError,ValueError) as exc:
        stops=str(exc)
        if 'debug' in tag:traceback.print_exc()
    finally:e.scene.step=step
    final=e._diagnostics()
    ok=not stops and not sim.contact and not touch and not bad and final['success'] and e._satisfies_task(final)
    r.update(version=version,success=bool(ok),stop=stops or ('' if ok else 'physical_criterion'),steps=e.steps,
           phase=policy.phase,motion=motion,events=getattr(policy,'events',[]),first=sim.first,loss=sim.lost,
           final=final,contacts=sorted(touch),forbidden=sorted(bad),interarm=sim.contact,
           frames=len(elapsed),inference_s=sum(elapsed),max_call=max(elapsed,default=0),xy=context.get('checked'),
           width=q[:,5])
    return r
if __name__=='__main__':
    if not indices:indices=map(str,range(len(data['items'])))
    for index in indices:
        for v in (['old','new'] if which=='pair' else [which]):
            row=data['items'][int(index)]
            target=fixture/(str(row['seed'])+'_'+v+'.json')
            if target.exists():
                raise FileExistsError('Use a fresh output tag for each run')
            t=time.time()
            if survey:
                # Place the same independent survey draws on the same layouts
                # for each variant. Keep the failed registrations in the total.
                i=int(index)+(20 if 'unseen' in tag else 0)
                item=trials[i]
                assert item['index']==i and item['model']==os.environ['LEFT_MODEL']
                assert (item.get('inner') or 'default')==(os.environ.get('LS_INNER') or 'default')
                if item['mode']=='retry':
                    rec=dict(sid=sid,task=task,seed=row['seed'],archive_deg=row['degrees'],
                             success=False,stop='survey_retry',steps=0,phase='survey',events=[])
                else:
                    cfg=read(source/f'fit_{i}.json')['cfg']
                    assert cfg['station']==sid and cfg['domain']=='offline' and cfg['task']=='sort'
                    rec=trial(row,v)
                rec.update(draw=i,survey=survey,fit_mode=item['mode'])
            else:
                rec=trial(row,v)
            save(target,rec)
            print(sid,task,index,v,int(rec['success']),rec['stop'],rec['steps'],rec['phase'],rec['events'],round(time.time()-t,2),flush=True)
