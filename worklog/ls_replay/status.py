from prepare import *
import sys
for tag in sys.argv[1:]:
 for d in sorted((results/tag).glob('*')):
    if not d.is_dir():continue
    for version in ['old','new','no_fold']:
        rows=[read(f) for f in sorted(d.glob('*_'+version+'.json'))]
        if not rows:continue
        print(d.name,version,len(rows),sum(r['success'] for r in rows),collections.Counter(r['stop'] for r in rows).most_common(14))
        if tag.startswith(('debug','quick')):
            for r in rows[:12]:
                print(r['seed'],r['phase'],r['stop'][:24],np.round(r.get('width',[]),2),r['events'],r['contacts'][:2],r['forbidden'][:2],(np.round(np.array(r['xy'])-np.array(r['layout'])[:,:2]*1000,1).tolist() if r.get('xy') else []))
