"""Offline left contact repeatability. Same geometry, only contacts re-seated."""
from scenario import *
os.environ.update(LEFT_MODEL='clearance',CHECK_GUI='1')
sid=sys.argv[1]
init(sid,sys.argv[2] if len(sys.argv)>2 else 'release')
import sim_fit
from ls_fit import register_left, contact,top
from station241 import review_camera,arm
cfg,t,sim=rig(sid,'sort')
right,left,jaw=sim_fit.samples
m=review_camera(cfg)
xy=np.array([m.locate(v['uv'])[0][:2] for v in left])
q=np.array([v['q'] for v in left])
spec=sim['left']
def fk(a):return contact(a,spec['zero'],spec['table'],spec['base'])
perturb=np.eye(6)[:3]*.01
perturb[:,3]=-perturb[:,1]-perturb[:,2]
J=np.stack([(fk(q+v)-fk(q-v))/.02 for v in perturb],axis=-1)
inv=np.linalg.inv(J)
data=read(base/(sid+'_sort.json'))['items']
starts=np.array([v['degrees'][0] for v in data])
out=[]
for sd in [0.,.5,1.,2.]:
 rng=np.random.default_rng(135897)
 report=[]
 for i in range(1 if not sd else 36):
    delta=np.einsum('nij,nj->ni',inv,rng.normal(size=(len(q),3))*[sd,sd,sd*.5])
    dq=delta@perturb*100
    q2=q+np.rint(dq/(360/4095))*(360/4095)
    try:
        x,d=register_left(q2,xy,history=len(q)==6,use_motion=not os.getenv('NO_MOTION'))
        def predict(a):return contact(a,[0.,*x[:4]],x[7],x[4:7])
        e=np.linalg.norm(predict(starts)-fk(starts),axis=1)
        report.append(dict(passed=True,check=max(d['errors_mm'][-2:]),median=np.median(e),worst=e.max()))
    except ValueError as ex: report.append(dict(passed=False,reason=str(ex)))
 a=[v for v in report if v['passed']]
 print(sid,sd,len(a),len(report),np.round(np.percentile([v['worst'] for v in a],[50,90,100]),2) if a else '-')
 out.append(dict(sd_mm=sd,trials=report))
results.mkdir(exist_ok=True,parents=True)
name='_full' if len(q)==8 else ('_ablation' if os.getenv('NO_MOTION') else '_shared')
save(results/('sensitivity_'+sid+name+'.json'),out)
