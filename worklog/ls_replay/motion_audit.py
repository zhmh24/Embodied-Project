"""Audit the left-arm motion priors using local console exports only. No device I/O."""
from scenario import *
from scipy.optimize import minimize

sid,folder,source=sys.argv[1:]
init(sid,folder)
from ls_fit import MOTION, motion_bounds, arm, LEFT_SPANS

def runs():
    if sid=='241':
        for path in sorted(Path(source).glob('console-2026121[67]*.jsonl')):
            active=False
            for line in path.open(encoding='utf8'):
                if '"operation_started"' in line:
                    if active:
                        yield path.name[14:16],units,rows
                    op=json.loads(line)
                    active=(op.get('operation')=='run' and op.get('task')=='sort'
                            and op.get('simulated') is False)
                    units,rows=op.get('joint_units'),[]
                elif active and '"measured"' in line:
                    row=json.loads(line)
                    if row['event']=='measured':
                        rows.append(row['joints']['left_arm'])
            if active:
                yield path.name[14:16],units,rows
    else:
        for path in sorted(Path(source).glob('*/*sort_run/events.jsonl')):
            with path.open(encoding='utf8') as file:
                header=json.loads(next(file))
                assert [m['range_max']-m['range_min'] for m in header['motors']['left_arm'].values()]==LEFT_SPANS[sid]
                yield '16','normalized',[row['state']['left_arm'] for row in map(json.loads,file)
                                         if row['event']=='observation']

def degrees(units,rows):
    assert units in ('degrees','normalized')
    q=np.array(rows,float)
    span=np.array(LEFT_SPANS[sid][:5])
    ticks=(q[:,:5]+100)*span/200 if units=='normalized' else q[:,:5]*4095/360+span/2
    assert np.max(abs(ticks-ticks.round()))<.003
    q[:,:5]=(ticks.round()-span/2)*360/4095
    return q

def geometry(q,x):
    angles=q.copy()
    angles[:,:5]-=arm.ZERO+np.r_[0.,x[:4]]
    return arm.geometry(angles,[0,0,0,arm.REF['table']-x[7]])

def main():
    data=[(d,degrees(u,r)) for d,u,r in runs() if r]
    moving=[(d,q) for d,q in data if len(q)>50 and np.ptp(q[:,1])>15]
    train=[q for d,q in moving if d=='16']
    # The selector is fixed before fitting. One low posture per trajectory
    # and category. Exclude the first 30 readings of each 241 motion.
    initial=np.array([0.,5.,0.,0.,0.,358.,0.,0.])
    selected=[[],[]]
    for seq in train:
        q=seq[30:]
        for k,(key,mask) in enumerate([('floor',q[:,1]>-50),
              ('gap',(q[:,1]<-87)&(q[:,2]>89)&(q[:,3]>64))]):
            if mask.any():
                value=geometry(q[mask],initial)[key]
                selected[k].append((value.min(),q[mask][value.argmin(),1:5]))
    if sid=='233':
        # Only one run moved. Its third observation already differs from Home.
        assert len(train)==1 and not selected[1]
        selected[1].append((0.,train[0][2,1:5]))
    for v,expected in zip(selected,MOTION[sid]):
        got=[q for _,q in sorted(v,key=lambda u:u[0])[:5]]
        assert np.array_equal(np.round(got,5),expected)

    # Stress scene, never a deployable profile. Select the nearest feasible
    # point to the legacy weak prior, pan/roll 0, table -2 mm by convention.
    def pack(t):
        return np.r_[t,0.,0.,358.,0.,-2.]
    limit=min(14.,min(q[30:,1].min() for q in train)+100)
    opt=minimize(lambda t:np.sum((t-initial[:3])**2),initial[:3],method='SLSQP',
                 bounds=[(-14,limit),(-12,18),(-14,14)],options={'ftol':1e-10},
                 constraints=dict(type='ineq',fun=lambda t:motion_bounds(pack(t))-[0.,.8]))
    assert opt.success
    x=pack(opt.x)
    report=dict(runs=len(data),frames=sum(len(q) for _,q in data),moving=len(moving),
                train=len(train),candidate_deg=opt.x.tolist(),bounds_mm=motion_bounds(x).tolist())
    compare={'motion':x,'clearance':np.r_[[-1,10,2,-1] if sid=='241' else [.7,8,3,.8],0,358,0,-2]}
    for day in ('16','17'):
        arrays=[q[30:] for d,q in moving if d==day]
        if not arrays:
            continue
        q=np.vstack(arrays)
        report[day]=dict(n=len(q))
        for key,v in compare.items():
            g=geometry(q,v)
            report[day][key]=dict(min_mm=float(g['floor'].min()),below_minus_2=int(sum(g['floor']< -2)),
                                  shoulder_below_limit=int(sum(q[:,1]-v[0]<-100)))
    print(sid,report)
    results.mkdir(exist_ok=True,parents=True)
    save(results/('motion_audit_'+sid+'.json'),report)

if __name__=='__main__':
    main()
