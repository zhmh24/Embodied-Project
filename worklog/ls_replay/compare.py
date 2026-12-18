"""Validate paired inputs before aggregating. Exclude no failed trials."""
from prepare import *
import csv
cases={'liftFinal':('lift',84),'firstV2':('sort',60),'priorV2':('sort',60),
       'symV2':('sort',60),'clearV2':('sort',60),
       'generalizeV2':('sort',20),'generalize_unseen':('sort',20)}
def compare():
 rows=[];summary=[]
 for group,(task,expected) in cases.items():
    all_pairs=list(sorted((results/group).glob('*'+task+'/*_new.json')))
    if len(all_pairs)!=expected:
        print('waiting',group,len(all_pairs),expected)
        continue
    assert len(all_pairs)==len(list((results/group).glob('*'+task+'/*_old.json')))
    for sid in ['241','233']:
        trials=[]
        for f in all_pairs:
            if not f.parent.name.startswith(sid):continue
            a=read(f.with_name(f.name.replace('_new','_old')))
            b=read(f)
            for k in ('task','key','seed','archive_deg','sid','physical','initial','params','layout','calibration'):
                assert a[k]==b[k], (f,k)
            d=float(np.max(abs(np.asarray(a['measured'])-b['measured'])))
            if d:
                assert a['stop']==b['stop']=='initial_contact'
            for r in [a,b]:
                assert r['steps']<=1350
                if r['success']:
                    assert not any(r[k] for k in ['stop','forbidden','initial_contacts','contacts','interarm'])
                    assert r['final']['success'] and r['first'] is not None
                    if task=='lift':
                        assert r['final']['clearance_m']>=.05 and r['final']['grasped']
                    else:
                        assert all(v['in_target'] and v['settled'] for v in r['final']['cubes'].values())
            trials.append((a,b))
            rows.append(dict(group=group,station=sid,task=task,source=b['key'],seed=b['seed'],
                old=int(a['success']),new=int(b['success']),old_stop=a['stop'],new_stop=b['stop'],
                phase=b['phase'],steps=b['steps'],first=b['first'],physical_final=b['final']['success'],
                estimated_seconds=round(b['steps']/30,3),peak_settle_delta=round(d,6),
                record=str(f.relative_to(results))))
        if not trials:continue
        old=sum(v['success'] for v,_ in trials)
        new=sum(v['success'] for _,v in trials)
        saved=sum(b['success'] and not a['success'] for a,b in trials)
        lost=sum(a['success'] and not b['success'] for a,b in trials)
        stats=dict(group=group,sid=sid,n=len(trials),old=old,new=new,saved=saved,lost=lost,
           reached=sum(v['steps']>0 for _,v in trials),
           failures=collections.Counter(v['stop'] for _,v in trials if not v['success']),
           post_settle_diff=sum(a['measured']!=b['measured'] for a,b in trials))
        if group in ['liftFinal','clearV2']:
            direct='directLift' if task=='lift' else 'directSort'
            group_rows=[v for v in rows if v['group']==group and v['station']==sid]
            for row,(_,r) in zip(group_rows,trials):
                d=read(results/direct/(sid+task)/(str(r['seed'])+'_no_fold.json'))
                for k in ('initial','layout','params','physical','measured','calibration'):
                    assert d[k]==r[k],(k,r['seed'])
                row['no_fold']=int(d['success'])
                row['no_fold_stop']=d['stop']
            stats.update(direct=sum(v['no_fold'] for v in group_rows),
                         direct_lost=sum(v['no_fold'] and not v['new'] for v in group_rows))
        summary.append(stats)
        print(group,sid,old,new,len(trials),'diff',stats['post_settle_diff'])
 if len(rows)==sum(n for _,n in cases.values()):
    with (results/'paired.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    save(results/'summary.json',summary)
    print('ALL',len(rows),'pairs')
 else:
    raise SystemExit('Incomplete replay. No new summary was written.')
if __name__=='__main__':compare()
