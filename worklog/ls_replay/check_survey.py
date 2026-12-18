"""Compare full versus shared Sort surveys, matching startup, physics and layout."""
import csv
from prepare import *

groups={'clearance':('clearV2','dualClear'),'symmetric':('symV2','dualsymmetric'),
        'first':('firstV2','dualfirst'),'prior':('priorV2','dualprior'),
        'motion':('motionV2','dualMotion'),
        'extra1':('generalizeV2','generalize_dual'),
        'extra2':('generalize_unseen','generalize_dual_unseen')}

def check():
    rows=[]
    for label,(old,new) in groups.items():
        model='clearance' if label.startswith('extra') else label
        for sid,start,count in [('241',172300,58),('233',172600,2)]:
            if label.startswith('extra'):
                if sid!='233':
                    continue
                start,count=(173600 if label=='extra1' else 174600),20
            for seed in range(start,start+count):
                path=Path(sid+'sort')/f'{seed}_new.json'
                a,b=(read(results/tag/path) for tag in (old,new))
                assert a['seed']==seed and a['sid']==sid and a['left_model']==model
                for key in ('task','key','seed','archive_deg','sid','physical','initial',
                            'params','layout','left_model'):
                    assert a[key]==b[key],(path,key)
                if a['measured']!=b['measured']:
                    assert a['stop']==b['stop']=='initial_contact'
                for r in (a,b):
                    assert 0<=r['steps']<=1350
                    if r['success']:
                        assert not any(r[k] for k in ('stop','forbidden','initial_contacts','contacts','interarm'))
                        assert r['final']['success'] and r['first'] is not None
                        assert all(v['in_target'] and v['settled'] for v in r['final']['cubes'].values())
                rows.append(dict(group=label,station=sid,seed=seed,full=int(a['success']),
                                 shared=int(b['success']),full_stop=a['stop'],shared_stop=b['stop'],
                                 full_steps=a['steps'],shared_steps=b['steps'],
                                 same_settled_reading=int(a['measured']==b['measured'])))
            batch=rows[-count:]
            print(label,sid,sum(r['full'] for r in batch),sum(r['shared'] for r in batch),
                  'gains',[r['seed'] for r in batch if r['shared']>r['full']],
                  'losses',[r['seed'] for r in batch if r['shared']<r['full']])
    assert len(rows)==340
    with (results/'sort_survey.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

if __name__=='__main__':
    check()
