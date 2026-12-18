"""Repeat the two-camera and centering comparisons with extracted old and new kits.

The original Stack harness and recordings are local. This entry point runs
Lift and Sort only, including the real course controller with stub drivers.
"""
import os, subprocess, sys
from prepare import base,results
from unified_pairs import compare

def main(old,new,workers='4'):
    if int(workers)<1 or results.exists() and any(results.iterdir()):
        raise ValueError('Use positive workers and a new LS_OUT directory')
    env={k:v for k,v in os.environ.items() if not k.startswith('LS_')}
    env.update(LEFT_MODEL='clearance',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    def call(script,*args,**overrides):
        subprocess.run([sys.executable,'-B',str(base/(script+'.py')),*map(str,args)],
                       env={**env,**overrides},check=True)
    for view in ('wide','tilt'):
        out=results/('experiments' if view=='wide' else 'tilt')
        out.mkdir(parents=True)
        env.update(LS_OUT=str(out),LS_VIEW=view,LS_WIDE='1')
        def batch(pack,task,name,**extra):
            call('batch',pack,task,name,'new',workers,**extra)
        for sid in ('241','233'):
            call('shared_view',sid,new)
            if view=='tilt':
                call('unified_test',sid,new)
        if view=='wide':
            batch(old,'lift','oldLift',LS_WIDE='')
            batch(new,'lift','reLift',LS_WIDE='')
            batch(old,'lift','wideOldLift')
            batch(new,'lift','wideNewLift')
            batch(old,'sort','wideOld')
            batch(new,'sort','wideSix',LS_REUSE='1')
            batch(old,'sort','generalizeOld_unseen')
            batch(new,'sort','generalizeReg_unseen',LS_REUSE='1')
            continue
        batch(old,'lift','tiltBeforeLift')
        batch(new,'lift','tiltLift')
        batch(old,'sort','tiltBaseline')
        batch(new,'sort','tiltSort',LS_REUSE='1')
        for run,pack,tag,extra in [('refitR',old,'refitRphysics',{}),('regU',new,'reuseRphysics',{'LS_REUSE':'1'})]:
            for sid,n in [('241',58),('233',40)]:
                for label,prior in [(run,''),(run+'redo',run)]:
                    call('center_trials',sid,pack,label,n,178103,2,LS_NOISE='ring',LS_REDO=prior,**extra)
            opts=dict(LS_SURVEY_RUN=run+'redo',**extra)
            batch(pack,'sort',tag,**opts)
            batch(pack,'sort','generalize'+run,**opts)
            name='generalizerefitMore_unseen' if pack==old else 'generalizeregU_unseen'
            batch(pack,'sort',name,**opts)
    rows=list(compare(results,True,include_stack=False,separate_233=False))
    print('Lift / Sort',len(rows),'paired',sum(r['old'] for r in rows),'->',sum(r['new'] for r in rows))

if __name__=='__main__':main(*sys.argv[1:])
