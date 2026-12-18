"""Run each machine in a clean process using an extracted field kit."""
from prepare import *
import sys
def init(sid,folder):
    kit=Path(folder).resolve()/('field_'+sid)
    if not (kit/'ls_policy.py').is_file():
        raise FileNotFoundError('Extract both field kits before replay')
    sys.path[:0]=[str(kit),str(kit/'geometry'),str(console/'scripts'),str(repo)]
    import track1
    track1.__path__.append(str(repo/'track1'))
    import station241
    sys.path.insert(0,str(kit))
    return repo,kit

def rig(sid,task):
    source=read(results/(sid+'_wide.json')) if os.getenv('LS_WIDE') else read(base/(sid+'_rig.json'))
    from station241 import arm
    ref=arm.REF
    cfg=source['profile']
    truth=source['truth']
    zero=-np.array(ref['zero'])
    zero[1:4]-=source['truth_delta'][:3]
    z=ref['table']-source['truth_delta'][3]
    sim={'right':dict(zero=zero,table=z,base=[0,0,0],gripper=ref['jaw']['range'])}
    from ls_fit import task_profile
    cfg=task_profile(cfg,task,'replay')
    cfg['spans']=read(base/(sid+'_'+task+'.json'))['spans']
    if task=='sort':
        # Left absolute zeros were not logged. Use an explicit, separately labelled test hypothesis.
        delta=np.array([1.,-1.2,5.,1.4,-1.]) if sid=='241' else np.array([-.6,.7,6.,1.2,.8])
        mode=os.environ.get('LEFT_MODEL','symmetric')
        if mode not in ('first','symmetric','prior','clearance','motion'):raise ValueError(mode)
        if mode=='symmetric':delta=zero.copy()
        if mode=='clearance':delta=np.array([1.,-1.,10.,2.,-1.]) if sid=='241' else np.array([-.6,.7,8.,3.,.8])
        if mode=='prior':delta=np.array([2.93,.8,5.56,-.23,.12])
        if mode=='motion':
            # Offline sensitivity scenario only. See motion_audit.py.
            delta=np.array([0.,-1.978022,15.610635,.254639,0.]) if sid=='241' else np.array([0.,1.218617,6.99715,2.640368,0.])
        n=cfg['spans']['left'][-1]
        opening=(9.1 if sid=='241' else 7.5)-2*4095/(360*n)*100
        bounds=np.array([opening,opening+110*4095/(360*n)*100])
        sim['left']=dict(zero=delta,table=-2.0,base=[1.,358.,.6],gripper=bounds)
        from sim_fit import simulated_sort
        cfg=simulated_sort(sid,cfg,sim,truth)
    return cfg,truth,sim
