"""Run the official GUI with a station-specific task and passive Check capture."""
import argparse
import os
import sys
import time
from pathlib import Path

for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np

import bridge241 as b
from station241 import HERE, arm, require, silhouette
from ls_fit import task_profile, solve_sort, LEFT_SPANS, LEFT_233
from ls_session import context
from ls_policy import scales_for
from joint_units import normalized_to_degrees

POLICY = HERE/'ls_policy.py'
STEPS = ['left empty 1','left empty 2','left block 1','left block 2'] + [
    f'{side} {i+1} {mode}' for side,n in [('right',6),('left',8)]
    for i in range(n) for mode in ('touch','photo')]


def verify_devices(controller, robots, task):
    fields = ['id','range_min','range_max','homing_offset','drive_mode']
    result = {}
    names = ['left_arm','right_arm'] if task=='sort' else ['right_arm']
    require(list(robots)==names and set(controller.scales)==set(names),'check arm order')
    for name in names:
        cal = robots[name].calibration
        sig = [[int(getattr(cal[k],f)) for f in fields] for k in arm.ORDER]
        spans = [v[2]-v[1] for v in sig]
        require(np.allclose(scales_for(spans),controller.scales[name],atol=2e-7,rtol=0),
                'driver scale mismatch')
        if name=='right_arm':
            require(sig==arm.REF['signature'],'right calibration mismatch')
        else:
            require(spans==LEFT_SPANS[arm.REF['station']] and
                    (arm.REF['station']!='233' or sig==LEFT_233),'left calibration mismatch')
        result[name] = sig
    return result


class Session:
    def __init__(self, root, task, left_id):
        self.root,self.task,self.left_id = root,task,left_id
        self.meta = b.read(root/'boot.json')
        current = b.read(root/'state.json')
        self.version,self.token = current['current'],current['token']
        previous=root/'sort-source.json'
        if task=='sort' and self.version is None and previous.exists():
            saved=b.read(previous)
            require(self.token==saved['token'],'source calibration changed')
            self.version=saved['source']
        require(self.meta['domain']=='measured' and (root/'closed.json').exists(),
                'activate calibration in field.py and close its GUI first')
        path = b.verify(root,self.version,self.meta)
        self.id = b.key()
        self.cfg = task_profile(b.read(path),task,self.id)
        self.out = root/(task+'-'+self.id[:8])
        self.out.mkdir()
        self.samples = []
        self.binding = self.signatures = self.ready = self.candidate = None
        if task=='lift':
            self.cfg['verified']=True
        else:
            require(bool(left_id),'use --left-id with the actual left calibration ID')
            # The overhead mount may move for Sort. Do not reuse the old extrinsic.
            if current['current']:
                b.switch(root,'moved',self.meta)
                self.token = b.read(root/'state.json')['token']
                b.atomic(previous,dict(token=self.token,source=self.version))
            print('Sort camera registration required. Stack and Lift top view invalidated.',flush=True)
        print('Task directory',self.out,flush=True)

    def devices(self,c):
        require(c.simulation is None and c.normalized and c.submission and
                Path(c.submission).resolve()==POLICY,'use ls_policy.py, Normalized, real console')
        views=getattr(c,'views',None)
        aligned=views.active_for(self.task) if callable(getattr(views,'active_for',None)) else getattr(views,'enabled',False)
        require(not aligned and not getattr(c,'match_lighting',False)
                and not any(getattr(c,'wrist_lighting',{}).values()),'turn off alignment and lighting')
        devices=[*c.arms['right_arm'],c.camera_ports['front'],c.camera_ports['right_wrist']]
        require(all(devices) and list(map(str,devices))==self.version['binding'],'check right arm and cameras')
        if self.task=='sort':
            port,ident=c.arms['left_arm']
            require(port and ident==self.left_id and c.camera_ports['left_wrist'],'check left arm and wrist')
            devices.extend([port,ident,c.camera_ports['left_wrist']])
        require(self.binding is None or self.binding==devices,'ports changed')
        require(b.read(self.root/'state.json')['token']==self.token,'calibration changed')
        b.verify(self.root,self.version,self.meta)
        self.binding=devices

    def sample(self):
        step=STEPS[len(self.samples)]
        side,idx,mode=step.split()
        if mode=='photo':
            value=silhouette(context['front'])
            require(time.monotonic()-context['stamp']<1.,'stale image, repeat photo')
            offset=4 if side=='right' else 16
            require(all(np.linalg.norm(np.mean(value,axis=0)-np.mean(p,axis=0))>12
                        for p in self.samples[offset+1::2]),'use a new placement, redo this touch')
        else:
            name=side+'_arm'
            q=normalized_to_degrees(context['raw'][name],context['scales'][name])
            require(np.isfinite(q).all() and 0<=q[5]<=100,'invalid reading')
            if mode=='touch':
                require(q[5]>35,'open gripper for a fixed-finger touch')
                value=q
            else:
                value=float(q[5])
        self.samples.append(value)
        if len(self.samples)==len(STEPS):
            self.fit()
        b.atomic(self.out/'samples.json',dict(steps=STEPS[:len(self.samples)],data=self.samples,
                 signature=self.signatures,binding=self.binding))
        return self.hint()

    def hint(self):
        if self.candidate:
            return 'Review candidate.json. Approve in terminal, then Reset and Check.'
        return f'{len(self.samples)+1}/{len(STEPS)} next Check = '+STEPS[len(self.samples)]

    def fit(self):
        def rows(i,n):
            return [dict(q=self.samples[k],uv=self.samples[k+1]) for k in range(i,i+2*n,2)]
        try:
            result,report=solve_sort(self.cfg,rows(4,6),rows(16,8),self.samples[:4],
                                     LEFT_SPANS[arm.REF['station']])
        except ValueError:
            self.samples=self.samples[:-2]
            print('Retry last pair or request redo in terminal.',self.hint(),flush=True)
            raise
        self.candidate=result
        path=self.out/'candidate.json'
        b.atomic(path,dict(report=report,session=self.id,signature=self.signatures,
                           profile=result,binding=self.binding))
        self.sha=b.digest(path)
        print('Review',path,report,flush=True)
        print('python',HERE/'ls_console.py','approve',self.root.name,self.out.name,self.sha,flush=True)

    def requests(self):
        path=self.out/'request.json'
        if not path.exists():
            return
        req=b.read(path)
        path.unlink()
        self.ready=None
        if req['operation']=='redo':
            n=int(req['value'])
            require(1<=n<=len(self.samples)+1,'invalid redo index')
            self.samples=self.samples[:n-1]
            self.candidate=None
            self.cfg['verified']=False
            raise RuntimeError(self.hint())
        require(self.candidate and self.sha==req['value']==b.digest(self.out/'candidate.json'),
                'candidate changed')
        self.cfg=self.candidate
        self.cfg['verified']=True


def install(mod,session):
    require(list(mod.JOINTS)==arm.ORDER and hasattr(mod.Controller,'action'),'unsupported console')
    cls=mod.Controller
    execute,images,samples,state,action=cls.execute,cls.images,cls.camera_samples,cls.read_state,cls.action

    def frames(self,task):
        values=samples(self,task)
        if context.get('task'):
            require(all(im.shape==(480,640,3) and im.dtype==np.uint8 for _,im in values.values()),
                    'use raw 640x480 camera feeds')
            if 'stamp' not in context:
                context['stamp']=values['front'][0]
        return values

    def capture(self,name):
        result=images(self,name)
        if context.get('capture'):
            context['front']=result['front'].copy()
        return result

    def reading(self,robots):
        result=state(self,robots)
        if context.get('task') and 'raw' not in context:
            sig=verify_devices(self,robots,session.task)
            require(session.signatures in (None,sig),'motor calibration changed')
            session.signatures=sig
            context.update(scales=self.scales,raw=result)
        return result

    def checked_action(self,obs,count):
        result=action(self,obs,count)
        if context.get('task') and not context.get('capture') and not context.get('first'):
            require(context.get('checked') and not context.get('issue'),
                    context.get('issue') or 'no valid first view, repeat Check')
            context['first']=True
        return result

    def guarded(self,operation,name):
        ready,session.ready=session.ready,None
        if operation=='release':
            return execute(self,operation,name)
        require(name==session.task,'select '+session.task)
        if operation=='home':
            if session.task=='sort':
                session.requests()
            require(session.cfg['verified'],'finish registration before Reset')
            session.devices(self)
            return execute(self,operation,name)
        require(operation in ('check','run'),'unsupported operation')
        session.devices(self)
        if session.task=='sort':
            if (session.out/'request.json').exists():
                ready=None
            session.requests()
        capture=not session.cfg['verified']
        if operation=='run':
            require(not capture and ready and time.monotonic()-ready[0]<120,'repeat Check before Run')
        context.clear()
        context.update(profile=session.cfg,session=session.id,task=name,domain='measured',capture=capture)
        if operation=='run':
            context['expected']=np.array(ready[1])
        try:
            try:
                result=execute(self,operation,name)
            except RuntimeError as e:
                if not (capture and operation=='check' and str(e).startswith('Starting pose mismatch.')
                        and 'raw' in context and 'front' in context):
                    raise
            if capture:
                # GUI marks any normal Check return ready. A status exception
                # here keeps Run grey during capture. It cannot send a target.
                message=session.sample()
                print(message,flush=True)
                raise RuntimeError('Saved. '+message)
            if operation=='check':
                require(context.get('checked') and context.get('first'),'repeat Check')
                session.ready=(time.monotonic(),context['checked'])
                return 'Ready. XY mm '+str(context['checked'])
            return ('Holding. '+context['issue']) if context.get('issue') else result
        finally:
            context.clear()

    cls.execute,cls.read_state,cls.images,cls.camera_samples,cls.action=guarded,reading,capture,frames,checked_action


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('task',choices=['lift','sort','approve','redo'])
    p.add_argument('name')
    p.add_argument('folder',nargs='?')
    p.add_argument('value',nargs='?')
    p.add_argument('--project',type=Path,default=Path.home()/'2026eai_proj')
    p.add_argument('--left-id')
    for option in ['right-port','left-port','front-camera','left-camera','right-camera']:
        p.add_argument('--'+option)
    args=p.parse_args()
    require(b.re.fullmatch('[a-zA-Z0-9_-]{1,48}',args.name),'invalid session')
    root=HERE/'sessions'/args.name
    if args.task in ('approve','redo'):
        require(b.re.fullmatch('sort-[0-9a-f]{8}',args.folder or '') and args.value,'need folder and value')
        b.atomic(root/args.folder/'request.json',dict(operation=args.task,value=args.value))
        return
    for file,sha in b.read(HERE/'manifest.json').items():
        require(b.digest(HERE/Path(file).relative_to('field_'+arm.REF['station']))==sha,
                'kit file changed, re-extract to a clean folder')
    mod=b.load_console(args.project.resolve())
    cli=[str(POLICY),'--normalized','--log-dir',str(root/'logs'),'--right-id','so101_rf']
    if args.task=='sort':
        require(args.left_id,'specify --left-id')
        cli+=['--left-id',args.left_id]
    else:
        cli+=['--left-port','']
    for name in ['right-port','left-port','front-camera','left-camera','right-camera']:
        value=getattr(args,name.replace('-','_'))
        require(not (args.task=='lift' and name=='left-port' and value),'do not select a second arm for Lift')
        if value:
            cli+=['--'+name,value]
    parser=mod.build_parser()
    for name in ['match-camera-views','match-front-lighting','match-wrist-lighting']:
        if '--'+name in parser._option_string_actions:
            cli.append('--no-'+name)
    parser.parse_args(cli)
    session=Session(root,args.task,args.left_id)
    install(mod,session)
    init=mod.Console.__init__
    def select(self,*a,**kw):
        init(self,*a,**kw)
        self.task.set(args.task)
        self.select_task()
    mod.Console.__init__=select
    if args.task=='sort':
        print(session.hint(),flush=True)
    sys.argv=[mod.__file__,*cli]
    return mod.main()


if __name__=='__main__':
    main()
