"""Exercise rejected surveys, shadow calibration and matched strict results offline."""
from scenario import *
from center_trials import perturb
from check_center import digest


def test(sid,folder):
    init(sid,folder)
    import sim_fit
    from ls_fit import solve_sort,LEFT_SPANS
    os.environ.update(CHECK_GUI='1',LEFT_MODEL='clearance',LS_INNER='',LS_FULL='')
    cfg,_,sim=rig(sid,'sort')
    right,left,jaws=sim_fit.samples
    for key in ('arms','bases','tables','jaws'):cfg[key].pop('left',None)
    cfg.pop('front_from_base',None)
    def fit(r=right,l=left,j=jaws,span=LEFT_SPANS[sid],recover=True):
        return solve_sort(cfg,r,l,j,span,recover=recover)

    clean=fit()
    assert digest(clean)==digest(fit(recover=False)) and 'recovery' not in clean[1]
    shifts=[perturb(sim,s,rows) for s,rows in [('right',right),('left',left)]]
    jitter=np.random.default_rng(135899).normal(size=(2,2,8,3))[-1]*[2.,2.,1.]
    r,l=[fn(j) for fn,j in zip(shifts,jitter)]
    c,rep=fit(r,l)
    assert 'recovery' in rep and not c['verified'] and 'first_failure' in rep
    def reject(label,*args):
        try:fit(*args)
        except ValueError as exc:
            assert label in str(exc),(label,str(exc))
            return
        raise AssertionError(label)
    reject('motor ranges',r,l,jaws,LEFT_SPANS['241' if sid=='233' else '233'])
    reject('width',r,l,[8]*4)
    reject('common photo',r,[dict(l[0],uv=l[0]['uv']+4),*l[1:]])
    reject('distinct',r[:-1]+r[:1],l[:-1]+l[:1])
    reject('open the gripper',r,[dict(l[0],q=np.r_[l[0]['q'][:5],5.]),*l[1:]])
    reject('right contact Z',shifts[0](np.tile([0,0,6.],(6,1))),l)
    reject('spread left',r,[dict(i,q=l[0]['q']) for i in l])
    # Systematic, shared biases are not detectable by this check.
    for side in (0,1):
        for k in range(6):
            err=np.zeros((6,3))
            err[k,0]=15.
            data=[right,left]
            data[side]=shifts[side](err)
            try:fit(*data)
            except ValueError:continue
            raise AssertionError(('unflagged gross touch',side,k))
    print('OK',sid,'clean, recovery, seven guards, twelve isolated 15 mm errors')


if __name__=='__main__':
    test(*sys.argv[1:])
