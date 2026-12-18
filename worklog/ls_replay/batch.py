"""Launch an independent simulator per worker. Require a fresh output tag."""
from prepare import *
import subprocess,sys,concurrent.futures
folder,task,tag,mode,threads,*selection=sys.argv[1:]
threads=int(threads)
if threads<1 or task not in ('lift','sort'):
    raise ValueError('use lift or sort and a positive worker count')
out=results/tag
if not tag.isidentifier():raise ValueError(tag)
out.mkdir(exist_ok=False,parents=True)
jobs=[]
for sid in ('241','233'):
    n=len(read(base/(sid+'_'+task+'.json'))['items'])
    if 'generalize' in tag:
        if sid=='241':continue
        n*=10
    ids=list(range(n)) if not selection else sorted({int(i) for i in selection if 0<=int(i)<n})
    for k in range(min(threads,n)):
        if ids[k::threads]:jobs.append((sid,k,ids[k::threads]))
def worker(entry):
    sid,k,ids=entry
    cmd=[sys.executable,'-u','-B',str(base/'run_ls.py'),folder,sid,task,tag,mode,*map(str,ids)]
    with (out/f'{sid}{task}{mode}{k}.log').open('w') as log:
        return subprocess.run(cmd,stdout=log,stderr=log).returncode
if not jobs:raise ValueError('no valid index selected')
with concurrent.futures.ThreadPoolExecutor(threads) as workers:
    codes=list(workers.map(worker,sorted(jobs,key=lambda v:v[1])))
print(codes)
assert not any(codes)
