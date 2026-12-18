"""Reproduce the Sort centering comparison. No robot or camera I/O.

Set TRACK1_V2_CONSOLE and LS_OUT. Pass the directory containing both
extracted field packs followed by the desired number of parallel workers.
Use a fresh output directory. A complete physics run can take a long time.
"""
import os
import subprocess
import sys
from prepare import base,read,results

def main(folder,workers='4'):
    if int(workers)<1:
        raise ValueError('positive worker count required')
    if results.exists() and any(results.iterdir()):
        raise FileExistsError('use a fresh LS_OUT')
    env=os.environ.copy()
    for k in ('LS_FULL','LS_SURVEY_RUN','LS_STRICT','LS_REDO','LS_INNER','LS_AUDIT_SUFFIX','LS_REUSE','LS_WIDE'):
        env.pop(k,None)
    def call(name,*args,**overrides):
        subprocess.run([sys.executable,'-B',str(base/(name+'.py')),*map(str,args)],
                       env={**env,**overrides},check=True)
    for sid,n in [('241',58),('233',40)]:
        call('center_guards',sid,folder)
        for opt in ('paired','solo','full','paired noisy','solo noisy'):
            call('gui_test',sid,folder,*opt.split())
        for letter,kind,seed in [('R','ring',178103),('N','normal',135899),
                                 ('M','normal',550825),('B','bias',11742)]:
            common=dict(LS_NOISE=kind,LEFT_MODEL='motion' if letter=='M' else 'clearance')
            for variant in (['fit'] if letter=='B' else ['strict','fit','alt','redo']):
                call('center_trials',sid,folder,variant+letter,32 if letter=='B' else n,seed,2,
                     LS_INNER='spread' if variant=='alt' else 'default',
                     LS_STRICT='1' if variant=='strict' else '',
                     LS_REDO='fit'+letter if variant=='redo' else '',**common)
    call('check_center','profiles')
    for letter in ('R','N','M'):
        model='motion' if letter=='M' else 'clearance'
        for title in ([''] if letter=='M' else (['','A','B'] if letter=='R' else ['','A'])):
            for verb,survey in [('old','strict'),('new','fit'),('retried','redo'),('spread','alt')]:
                if verb=='spread' and not title:continue
                name=('generalize'+verb.capitalize() if title else verb)+letter
                if title=='B':name+='_unseen'
                selection=[]
                if verb=='retried':
                    # Only rerun new fits. Reuse the initial policy outcome
                    # wherever no additional measurement was requested.
                    offset=20 if title=='B' else 0
                    for sid,n in ([('233',20)] if title else [('241',58),('233',2)]):
                        trials=read(results/(survey+letter)/sid/'trials.json')
                        selection.extend(i for i,r in enumerate(trials[offset:offset+n])
                                         if 'redo' in r and r['mode']!='retry')
                    if not selection:continue
                call('batch',folder,'sort',name,'new',workers,*selection,
                     LEFT_MODEL=model,LS_SURVEY_RUN=survey+letter,
                     LS_INNER='spread' if verb=='spread' else 'default')
    call('check_center','compare')
    call('check_center','spread')

if __name__=='__main__':main(*sys.argv[1:])
