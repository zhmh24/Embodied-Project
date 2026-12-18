"""Noise trials for shared registration. No hardware. Compare to exact-fit-only."""
from scenario import *
from collections import Counter
import time

def perturb(sim,side,rows):
    from ls_fit import contact
    model=sim[side]
    q=np.array([r['q'] for r in rows])
    def fk(a):
        return contact(a,model['zero'],model['table'],model['base'])
    p=np.eye(6)[:3]
    p[:,3]=-p[:,1]-p[:,2]
    J=np.stack([(fk(q+.01*v)-fk(q-.01*v))/.02 for v in p],axis=-1)
    inv=np.linalg.inv(J)
    tick=360/4095
    def shift(error):
        dq=np.einsum('nij,nj->ni',inv,error[:len(q)])@p
        return [dict(row,q=v) for row,v in zip(rows,q+tick*np.rint(dq/tick))]
    return shift


def sample(rng,kind,sd):
    j=rng.normal(size=(2,8,3))*[sd,sd,sd*.5]
    if kind!='normal':
        d=j[:,:,:2]
        radius=sd*np.sqrt(rng.random((2,8,1))) if kind=='disk' else sd
        d[:]=radius*d/np.maximum(1.e-12,np.linalg.norm(d,axis=2,keepdims=True))
        if kind=='bias':
            d[:]=d[:,:1].copy()
    return j


def run(sid,folder,tag,n=36,seed=135899,sd=2.):
    init(sid,folder)
    import sim_fit
    from station241 import review_camera
    from ls_fit import solve_sort,contact,LEFT_SPANS,PointError
    os.environ['CHECK_GUI']='1'
    os.environ.pop('LS_FULL',None)
    cfg,truth,physical=rig(sid,'sort')
    right,left,jaws=sim_fit.samples
    reuse=bool(os.getenv('LS_REUSE'))
    options=dict(reuse=True) if reuse else {}
    if reuse:
        assert os.getenv('LS_WIDE') and not os.getenv('LS_FULL')
        right=right[:4]
        assert cfg['front_from_base']==read(results/(sid+'_wide.json'))['profile']['front_from_base']
        for key in ('arms','bases','tables','jaws'):
            cfg[key].pop('left',None)
    shift=[perturb(physical,s,r) for s,r in [('right',right),('left',left)]]
    # Deliberately exclude the six calibration points from the probe grid.
    probes=np.array([[x,y,15.] for x in [166,200,231,263,298] for y in [116,149,178,210,241]])
    uv=review_camera(truth).project(probes)
    starts=np.array([p['degrees'][0] for p in read(base/(sid+'_sort.json'))['items']])
    l=physical['left']
    kind=os.getenv('LS_NOISE','normal')
    if kind not in ('normal','disk','bias','ring'):
        raise ValueError(kind)
    def assess(c):
        p=review_camera(c).plane(uv)[:,:2]
        a=np.linalg.norm(p-probes[:,:2],axis=1)
        b=c['bases']['left']
        h=contact(starts,c['arms']['left']['joint_zero_deg'],c['tables']['left'],b)
        ht=contact(starts,l['zero'],l['table'],l['base'])
        return dict(top_max=float(max(a)),top_rms=float(np.sqrt(np.mean(a*a))),
                    home_max=float(np.linalg.norm(h-ht,axis=1).max()))
    if not tag.isidentifier() or n<1 or not np.isfinite(sd) or sd<0:
        raise ValueError('invalid survey options')
    out=results/tag/sid
    out.mkdir(exist_ok=False,parents=True)
    rng=np.random.default_rng(seed)
    retry=os.getenv('LS_REDO')
    if retry:
        assert retry.isidentifier() and kind!='bias' and not os.getenv('LS_STRICT')
        first=read(results/retry/sid/'trials.json')
        assert len(first)==n
    rows=[]
    for i in range(n):
        j=sample(rng,kind,sd)
        point=None
        if retry:
            orig=first[i]
            assert (orig['model'],orig['seed'],orig['kind'],orig['sd'])==(
                os.environ['LEFT_MODEL'],seed,kind,sd)
            if orig['mode']!='retry':
                rows.append(orig)
                save(out/f'fit_{i}.json',read(results/retry/sid/f'fit_{i}.json'))
                continue
            try:
                solve_sort(cfg,*[s(d) for s,d in zip(shift,j)],jaws,LEFT_SPANS[sid],**options)
            except PointError as exc:
                point=exc.point
                # One pair only. No selection on ground truth or replay success.
                other=sample(np.random.default_rng([seed,729,i]),kind,sd)
                j[:,point-1]=other[:,point-1]
            except (ValueError,np.linalg.LinAlgError):
                rows.append(orig)
                continue
            else:
                raise AssertionError('first pass not reproducible')
        r,lft=[s(d) for s,d in zip(shift,j)]
        t=time.monotonic()
        try:
            c,report=solve_sort(cfg,r,lft,jaws,LEFT_SPANS[sid],recover=not os.environ.get('LS_STRICT'),**options)
            if reuse:assert cfg['front_from_base']==c['front_from_base']
            row=dict(index=i,mode='recovery' if 'recovery' in report else 'original',**assess(c))
            save(out/f'fit_{i}.json',dict(cfg=c,report=report))
        except (ValueError,np.linalg.LinAlgError) as exc:
            row=dict(index=i,mode='retry',error=str(exc),initial=str(exc.__cause__ or exc))
        row.update(seconds=time.monotonic()-t,model=os.environ['LEFT_MODEL'],seed=seed,sd=sd,
                   kind=kind,strict=bool(os.environ.get('LS_STRICT')),inner=os.getenv('LS_INNER') or 'default')
        if point:row['redo']=point
        rows.append(row)
        if i%10==9 or i==n-1:print(sid,i+1,Counter(r['mode'] for r in rows),flush=True)
    save(out/'trials.json',rows)
    if retry:print(sid,tag,[(r['index'],r['redo'],r['mode']) for r in rows if 'redo' in r],flush=True)


if __name__=='__main__':
    sid,folder,tag,*args=sys.argv[1:]
    run(sid,folder,tag,*[t(v) for t,v in zip((int,int,float),args)])
