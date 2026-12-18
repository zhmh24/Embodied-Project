"""Combined re-seating errors on both arms. Held-out measurements stay independent."""
from scenario import *
sid,folder=sys.argv[1:]
init(sid,folder)
os.environ.update(LEFT_MODEL='clearance',CHECK_GUI='1')
import sim_fit
from ls_fit import solve_sort,contact,LEFT_SPANS
cfg,_,sim=rig(sid,'sort')
right,left,jaws=sim_fit.samples
tick=360/4095
p=np.eye(6)[:3]
p[:,3]=-p[:,1]-p[:,2]

def sampler(side,rows):
    model=sim[side]
    q=np.array([r['q'] for r in rows])
    def fk(a):
        return contact(a,model['zero'],model['table'],model['base'])
    J=np.stack([(fk(q+.01*v)-fk(q-.01*v))/.02 for v in p],axis=-1)
    inv=np.linalg.inv(J)
    def shift(error):
        dq=np.einsum('nij,nj->ni',inv,error[:len(q)])@p
        return [dict(row,q=v) for row,v in zip(rows,q+tick*np.rint(dq/tick))]
    return shift

right_pose,left_pose=sampler('right',right),sampler('left',left)
out=[]
for sd in (.5,1.,2.):
    rng=np.random.default_rng(135899)
    records=[]
    for i in range(36):
        # Draw a full size array even for the short survey to pair the noise.
        d=rng.normal(size=(2,8,3))*[sd,sd,.5*sd]
        try:
            fit,r=solve_sort(cfg,right_pose(d[0]),left_pose(d[1]),jaws,LEFT_SPANS[sid])
            records.append(dict(passed=True,left=r['left']['errors_mm'],right=r['right_mm']))
        except ValueError as exc:
            records.append(dict(passed=False,reason=str(exc)))
    print(sid,len(left),sd,sum(v['passed'] for v in records))
    out.append(dict(sd_mm=sd,trials=records))
results.mkdir(exist_ok=True,parents=True)
save(results/('both_'+sid+('_full' if len(left)==8 else '_shared')+'.json'),out)
