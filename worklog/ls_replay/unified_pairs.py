"""Compare completed SAPIEN trials. Assert matched starts and randomization."""
import csv,json,sys
from pathlib import Path
from collections import Counter

def trials(folder,task,sid):
    out={}
    if task=='stack':
        items=(json.loads(line) for f in folder.glob('*/results.jsonl') for line in f.read_bytes().splitlines())
    else:
        items=(json.loads(f.read_bytes()) for f in (folder/(sid+task)).glob('*_new.json'))
    for row in items:
        assert row['seed'] not in out
        if task!='stack':assert row['sid']==sid and row['task']==task
        out[row['seed']]=row
    return out

def inputs(row,task):
    if task=='stack':
        info=row['extra']
        return [info.get(k) for k in ['ep','archive_deg','q0','actual_start','parameters','spawn','home','actual_K','ready_contacts']]+[row['start']]
    return [row[k] for k in ('key','archive_deg','initial','measured','initial_contacts','layout','params','left_model','physical')]+[row.get('draw')]

def compare(base,strict,*,include_stack=True,separate_233=True):
    a=base/'tilt'
    b=base/'experiments'
    archive=base.parent.parent/'stack_v2_241_integration'
    pairs=[
        ('tilt','stack',a/'tiltBefore',a/'tiltNew',[68,9]),
        ('tilt','lift',a/'tiltBeforeLift',a/'tiltLift',[70,14]),
        ('tilt','sort',a/'tiltBaseline',a/'tiltSort',[58,2]),
        ('wide','sort',b/'wideOld',b/'wideSix',[58,2]),
        ('wide','lift',b/'wideOldLift',b/'wideNewLift',[70,14]),
        ('wide_more','sort',b/'generalizeOld_unseen',b/'generalizeSix_unseen',[0,20]),
        ('right','lift',b/'oldLift',b/'reLift',[70,14]),
        ('right','stack',archive,b/'rightNew',[68,9]),
        ('tilt_2mm','sort',a/'refitRphysics',a/'reuseRphysics',[58,2]),
        ('tilt_2mm_more','sort',a/'generalizerefitR',a/'generalizeregU',[0,20]),
        ('tilt_2mm_unseen','sort',a/'generalizerefitMore_unseen',a/'generalizeregU_unseen',[0,20])]
    station233={'tiltSort':'tiltReg','wideSix':'wideReg',
                'generalizeSix_unseen':'generalizeReg_unseen','reuseRphysics':'regUphysics'}
    for group,task,old,new,counts in pairs:
        if task=='stack' and not include_stack:continue
        for sid,n in zip(('241','233'),counts):
            if not n:continue
            def load(x):
                if x==archive:
                    return trials(x/('arc05_strict241' if sid=='241' else 'arc05_new233'),task,sid)
                if separate_233 and sid=='233' and x.name in station233:
                    x=x.with_name(station233[x.name])
                return trials(Path(str(x)+sid) if task=='stack' else x,task,sid)
            x,y=load(old),load(new)
            seeds=sorted(set(x)&set(y))
            if len(seeds)!=n or len(x)!=n or len(y)!=n:
                print('INCOMPLETE',group,task,sid,len(x),len(y),n)
                if strict:raise RuntimeError(group)
            gone=[]
            saved=[]
            for seed in seeds:
                u,v=x[seed],y[seed]
                first,second=inputs(u,task),inputs(v,task)
                if first!=second:
                    raise AssertionError((group,task,sid,seed,[i for i,(z,w) in enumerate(zip(first,second)) if z!=w]))
                before,after=int(u['success']),int(v['success'])
                if before>after:gone.append(seed)
                if before<after:saved.append(seed)
                key='note' if task=='stack' else 'stop'
                yield dict(group=group,task=task,station=sid,seed=seed,old=before,new=after,
                           change=after-before,old_reason=u[key],new_reason=v[key],
                           old_steps=u['steps'],new_steps=v['steps'])
            print(group,task,sid,sum(x[s]['success'] for s in seeds),sum(y[s]['success'] for s in seeds),
                  '/',len(seeds),'lost',gone,'gained',saved)
if __name__=='__main__':
    base=Path(sys.argv[1])
    rows=list(compare(base,len(sys.argv)>2))
    if len(sys.argv)>2:
        with Path(sys.argv[2]).open('w',encoding='utf-8-sig',newline='') as f:
            out=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
            out.writeheader()
            out.writerows(rows)
        print(len(rows),'pairs',Counter(r['change'] for r in rows))
