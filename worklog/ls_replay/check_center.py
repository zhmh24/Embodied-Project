"""Check paired noisy calibration and complete Sort outcomes, no robot drivers.

Use 'nominal SID KIT' with LS_ARCHIVE to verify unchanged clean calibrations,
'compare' for matched noisy replays and 'profiles' for estimator diagnostics.
"""
import csv
import hashlib
from scenario import *

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,
        default=lambda x:np.array(x).tolist()).encode()).hexdigest()

def nominal(sid,folder):
    archive=Path(os.environ['LS_ARCHIVE'])
    init(sid,folder)
    os.environ.update(CHECK_GUI='1',LS_FULL='',LS_INNER='')
    import sim_fit
    from ls_fit import solve_sort,LEFT_SPANS
    count=success=0
    for m,tag in [('clearance','dualClear'),('motion','dualMotion'),('symmetric','dualsymmetric'),
                  ('first','dualfirst'),('prior','dualprior')]:
        os.environ['LEFT_MODEL']=m
        cfg,t,sim=rig(sid,'sort')
        assert 'recovery' not in sim_fit.report
        clean,_=solve_sort(cfg,*sim_fit.samples,LEFT_SPANS[sid],recover=False)
        assert digest(cfg)==digest(clean)
        # Early local runs contained the original URDF path & session label.
        # Portable fixtures replace just these metadata strings with 'offline'.
        # Never change kinematics, fitted camera, station, arm or motor data.
        if os.getenv('LS_LEGACY_METADATA'):
            meta=read(Path(os.environ['LS_LEGACY_METADATA']))[sid]
            assert cfg['urdf']==cfg['stack_station']['session']=='offline'
            cfg['urdf']=meta['urdf']
            cfg['stack_station']['session']=meta['session']
        groups=[(tag,58 if sid=='241' else 2)]
        if sid=='233' and m=='clearance':
            groups.extend([('generalize_dual',20),('generalize_dual_unseen',20)])
        for name,n in groups:
            logs=list((archive/name/(sid+'sort')).glob('*_new.json'))
            assert len(logs)==n,(name,len(logs))
            for p in logs:
                record=read(p)
                assert record['calibration']==digest(cfg) and record['left_model']==m
                count+=1
                success+=int(record['success'])
    print('matched nominal hashes',sid,count,success)

def write_csv(name,rows):
    with (results/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def profiles(suffix=''):
    summary=[]
    for sid in ('241','233'):
        for letter in 'RNMB':
            for prefix in ('strict','fit','alt'):
                if letter=='B' and prefix!='fit':continue
                tag=prefix+letter
                directory=results/(tag+(suffix if prefix!='strict' else ''))/sid
                trials=read(directory/'trials.json')
                n=32 if letter=='B' else (58 if sid=='241' else 40)
                assert len(trials)==n
                ok=[i for i in trials if i['mode']!='retry']
                r=dict(tag=tag,sid=sid,trials=n,passed=len(ok),
                       recovered=sum(i['mode']=='recovery' for i in ok))
                for key in ('top_max','top_rms','home_max','seconds'):
                    for pct in (50,90,100):
                        r[f'{key}_p{pct}']=round(float(np.percentile([i[key] for i in ok],pct)),3)
                if prefix=='fit' and letter!='B':
                    strict=results/('strict'+letter)/sid
                    for a,b in zip(read(strict/'trials.json'),trials,strict=True):
                        assert all(a[k]==b[k] for k in ('index','model','seed','sd','kind'))
                        if a['mode']=='original':
                            name=f"fit_{a['index']}.json"
                            assert b['mode']=='original'
                            assert digest(read(strict/name))==digest(read(directory/name))
                summary.append(r)
                print(tag,sid,len(ok),n,r['top_max_p90'],r['home_max_p90'])
    write_csv('center_profiles.csv',summary)

def compare():
    pairs=[('ring','oldR','newR'),('normal','oldN','newN'),('motion','oldM','newM'),
           ('ring_A','generalizeOldR','generalizeNewR'),
           ('ring_B','generalizeOldR_unseen','generalizeNewR_unseen'),
           ('normal_A','generalizeOldN','generalizeNewN')]
    rows=[]
    for group,old,new in pairs:
        for sid,start,count in [('241',172300,58),('233',172600,2)]:
            if 'generalize' in old:
                if sid=='241':continue
                start,count=(174600 if 'unseen' in old else 173600),20
            for seed in range(start,start+count):
                path=Path(sid+'sort')/f'{seed}_new.json'
                a,b=(read(results/tag/path) for tag in (old,new))
                for k in ('sid','task','seed','archive_deg','draw'):
                    assert a[k]==b[k],(seed,k)
                assert a['seed']==seed and a['sid']==sid
                assert a['draw']==seed-start+(20 if 'unseen' in old else 0)
                rowspec=[]
                for item in (a,b):
                    source=results/item['survey']/sid
                    info=read(source/'trials.json')[item['draw']]
                    rowspec.append([info[k] for k in ('model','kind','sd','seed')])
                    assert info['mode']==item['fit_mode']
                    if os.getenv('LS_AUDIT_SUFFIX') and item is b:
                        rerun=results/(item['survey']+os.environ['LS_AUDIT_SUFFIX'])/sid
                        assert read(rerun/'trials.json')[item['draw']]['mode']==info['mode']
                        if info['mode']!='retry':
                            assert digest(read(rerun/f"fit_{item['draw']}.json")['cfg'])==item['calibration']
                    if info['mode']=='retry':
                        assert item['stop']=='survey_retry' and not item['success']
                        continue
                    assert digest(read(source/f"fit_{item['draw']}.json")['cfg'])==item['calibration']
                    assert 0<=item['steps']<=1350
                    if item['success']:
                        assert not any(item[k] for k in ('stop','forbidden','initial_contacts','contacts','interarm'))
                        assert item['first'] is not None and item['final']['success']
                        assert all(v['in_target'] and v['settled'] for v in item['final']['cubes'].values())
                assert rowspec[0]==rowspec[1]
                if a['fit_mode']!='retry':
                    for k in ('layout','params','physical','calibration','measured','initial','key'):
                        assert a[k]==b[k],(seed,k)
                redo=0
                final=b
                if b['fit_mode']=='retry':
                    trialdir=results/b['survey'].replace('fit','redo')
                    info=read(trialdir/sid/'trials.json')[b['draw']]
                    redo=info.get('redo',0)
                    if redo and info['mode']!='retry':
                        retry_tag=new.replace('New','Retried').replace('new','retried')
                        final=read(results/retry_tag/path)
                        assert final['survey']==trialdir.name
                        for k in ('sid','seed','task','archive_deg','draw'):
                            assert final[k]==b[k]
                        assert digest(read(trialdir/sid/f"fit_{b['draw']}.json")['cfg'])==final['calibration']
                        if final['success']:
                            assert not any(final[k] for k in ('stop','forbidden','initial_contacts','contacts','interarm'))
                            assert final['final']['success'] and final['steps']<=1350
                            assert all(v['in_target'] and v['settled'] for v in final['final']['cubes'].values())
                rows.append(dict(group=group,sid=sid,seed=seed,draw=a['draw'],before=int(a['success']),
                                 after=int(b['success']),fit=b['fit_mode'],before_stop=a['stop'],
                                 after_stop=b['stop'],before_steps=a['steps'],after_steps=b['steps'],
                                 redo_point=redo,checks=12+2*bool(redo),with_retry=int(final['success']),
                                 final_stop=final['stop'],final_steps=final['steps']))
            q=rows[-count:]
            print(group,sid,sum(x['before'] for x in q),sum(x['after'] for x in q),
                  sum(x['with_retry'] for x in q),len(q),
                  'losses',[x['seed'] for x in q if x['before']>x['after']])
    assert len(rows)==240
    write_csv('center_pairs.csv',rows)
    assert not any(r['before']>r['after'] or r['after']>r['with_retry'] for r in rows)

def spread():
    rows=[]
    for group in ('R','R_unseen','N'):
        old='generalizeNew'+group
        alt='generalizeSpread'+group
        start=174600 if 'unseen' in group else 173600
        for seed in range(start,start+20):
            path=Path('233sort')/f'{seed}_new.json'
            a,b=(read(results/tag/path) for tag in (old,alt))
            for key in ('seed','archive_deg','draw','sid','task'):
                assert a[key]==b[key]
            if 'retry' not in (a['fit_mode'],b['fit_mode']):
                for key in ('layout','params','physical','measured','initial'):
                    assert a[key]==b[key]
            rows.append(dict(group=group,seed=seed,normal=int(a['success']),spread=int(b['success']),
                             normal_stop=a['stop'],spread_stop=b['stop']))
        batch=rows[-20:]
        print(group,sum(x['normal'] for x in batch),sum(x['spread'] for x in batch),
              'losses',[x['seed'] for x in batch if x['normal']>x['spread']])
    write_csv('center_spread.csv',rows)

if __name__=='__main__':
    op,*args=sys.argv[1:]
    {'nominal':nominal,'compare':compare,'profiles':profiles,'spread':spread}[op](*args)
