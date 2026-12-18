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
from station241 import HERE, arm, require, silhouette, top
from ls_fit import task_profile, solve_sort, LEFT_SPANS, LEFT_233, left_jaw, contact, PointError
from ls_session import context
from ls_policy import scales_for
from joint_units import normalized_to_degrees

POLICY = HERE/'ls_policy.py'
JAWS = ['left empty 1','left empty 2','left block 1','left block 2']
STEPS = JAWS + [
    f'{side} {i+1} {mode}' for side,n in [('right',6),('left',8)]
    for i in range(n) for mode in ('touch','photo')]


def sequence(mode):
    if mode=='full':
        return STEPS
    steps=JAWS.copy() if mode=='solo' else []
    for i in range(6):
        extra=' + '+JAWS[i] if mode in ('paired','fixed') and i<4 else ''
        role=('near right','near left','far left','far right','inside test','inside test')[i]
        if i<4:
            role+=' L roll '+('-' if i in (0,3) else '+')
        steps.extend([f'{side} touch red {i+1} ({role})'+(extra if side=='right' else '')
                      for side in ('right','left')])
    return steps[:8]+[steps[9],steps[11]] if mode=='fixed' else steps


def stable_photo(controller, before, *, clock=time.monotonic, sleep=time.sleep, image=False):
    """Observe only the live display buffer after the official Check disconnected."""
    port=controller.camera_ports['front']
    start=last=clock()
    samples=[]
    print('Lift the touching finger clear. Keep RED still until both sides saved.',flush=True)
    while clock()-start<12.:
        controller.gate.check()
        sleep(.07)
        sample=controller.frames.get(port)
        if sample is None:
            continue
        stamp,frame=sample
        if stamp<=last or stamp-start<.65 or not 0<=clock()-stamp<.4:
            continue
        last=stamp
        rgb=frame[:,:,::-1]
        uv=top.hull(rgb,'red')
        if uv is None:
            samples.clear()
            continue
        # A stationary, partially occluded cube can have a plausible hull.
        # Require a local change from the touch frame before accepting it.
        x,y=top.center(uv).astype(int)
        r=int(np.ptp(uv,axis=0).max()*.8)
        roi=np.s_[max(0,y-r):y+r,max(0,x-r):x+r]
        diff=np.max(np.abs(rgb[roi].astype('i2')-before[roi]),axis=2)
        if np.mean(diff>30)<.025:
            samples.clear()
            continue
        if samples and (stamp-samples[-1][0]>.4 or
                        np.max(abs(top.support(uv)-top.support(samples[0][1])))>2.):
            samples.clear()
        samples.append((stamp,uv))
        if len(samples)>=4 and stamp-samples[0][0]>=.25:
            controller.gate.check()
            require(controller.camera_ports['front']==port,'front port changed')
            return rgb.copy() if image else uv
    raise ValueError('No stable fresh red block after 12 s. Repeat the same touch and withdraw.')


def verify_devices(controller, robots, task, *, normalized=True):
    fields = ['id','range_min','range_max','homing_offset','drive_mode']
    result = {}
    names = ['left_arm','right_arm'] if task=='sort' else ['right_arm']
    require(list(robots)==names and (not normalized or set(controller.scales)==set(names)),'check arm order')
    for name in names:
        cal = robots[name].calibration
        sig = [[int(getattr(cal[k],f)) for f in fields] for k in arm.ORDER]
        spans = [v[2]-v[1] for v in sig]
        require(not normalized or np.allclose(scales_for(spans),controller.scales[name],atol=2e-7,rtol=0),
                'driver scale mismatch')
        if name=='right_arm':
            require(sig==arm.REF['signature'],'right calibration mismatch')
        else:
            require(spans==LEFT_SPANS[arm.REF['station']] and
                    (arm.REF['station']!='233' or sig==LEFT_233),'left calibration mismatch')
        result[name] = sig
    return result


class Session:
    def __init__(self, root, task, left_id, mode='paired', *, live=None):
        self.unified=live is not None
        self.mode=mode
        self.steps=sequence(mode)
        self.root,self.task,self.left_id = root,task,left_id
        self.meta = b.read(root/'boot.json')
        current = b.read(root/'state.json')
        self.version,self.token = current['current'],current['token']
        previous=root/'sort-source.json'
        if self.unified:
            require(self.meta==live and self.meta['domain']=='measured' and not
                    (root/'closed.json').exists(),'use active station session')
            if task=='sort' and mode!='fixed':
                require(not self.version and current.get('survey')==mode,'select Sort survey first')
                self.version=current.get('arm_source')
            else:
                require(self.version,'complete right survey first')
        elif task=='sort' and self.version is None and previous.exists():
            saved=b.read(previous)
            require(self.token==saved['token'],'source calibration changed')
            self.version=saved['source']
        require(self.unified or (self.meta['domain']=='measured' and (root/'closed.json').exists()),
                'activate calibration in field.py and close its GUI first')
        path = b.verify(root,self.version,self.meta)
        self.id = b.key()
        self.source = task_profile(b.read(path),task,self.id)
        self.cfg = dict(self.source)
        self.out = root/(task+'-'+self.id[:8])
        self.out.mkdir()
        self.samples = []
        self.pending=[]
        self.binding = self.signatures = self.ready = self.candidate = None
        if task=='lift':
            self.cfg['verified']=True
        else:
            require(bool(left_id),'use --left-id with the actual left calibration ID')
            # The overhead mount may move for Sort. Do not reuse the old extrinsic.
            if current['current'] and not self.unified:
                b.switch(root,'moved',self.meta)
                self.token = b.read(root/'state.json')['token']
                b.atomic(previous,dict(token=self.token,source=self.version))
            if mode=='fixed':
                print('Sort: keeping top extrinsics. Four right checks + six left touches.',flush=True)
            else:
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

    def shared(self,c):
        n=len(self.samples)-(4 if self.mode=='solo' else 0)
        single=self.mode=='fixed' and n>=8
        side='right' if not single and n%2==0 else 'left'
        def read(name):
            name+='_arm'
            q=normalized_to_degrees(context['raw'][name],context['scales'][name])
            require(q.shape==(6,) and np.isfinite(q).all() and 0<=q[5]<=100,'invalid reading')
            return q
        q=read(side)
        require(q[5]>35,'open the touching gripper')
        item=dict(q=q)
        if side=='right':
            z=contact([q],self.cfg['arms']['right']['joint_zero_deg'],
                      self.cfg['tables']['right'],self.cfg['bases']['right'])[0,2]
            require(abs(z-30.)<=3,f'right height {z:.1f} mm, repeat touch')
            if self.mode in ('paired','fixed') and n<8:
                item['jaw']=float(read('left')[5])
                if n==6:
                    left_jaw([s['jaw'] for s in self.samples[::2]]+[item['jaw']],
                             LEFT_SPANS[arm.REF['station']][-1])
        self.withdraw=True
        try:
            uv=stable_photo(c,context['front'])
        finally:
            self.withdraw=False
        self.devices(c)
        if self.mode=='fixed':
            from station241 import cv2
            mapped=cv2.undistortPoints(np.array(uv,float).reshape(-1,1,2),np.array(self.cfg['front_K']),
                        np.array(self.cfg['front_dist']),P=np.array(self.cfg['rectified_K']))[:,0]
            require(np.isfinite(mapped).all() and mapped.min()>3 and
                    (mapped.max(0)<[636,476]).all(),
                    'Cropped rectified view. Check the whole region or move the top camera and use sort --moved.')
        if self.mode=='fixed' and (side=='right' or single):
            saved=self.samples+self.pending
            require(all(np.linalg.norm(top.center(uv)-top.center(p['uv']))>18
                        for p in saved),'use a new position')
        elif side=='right':
            offset=4 if self.mode=='solo' else 0
            require(all(np.linalg.norm(top.center(uv)-top.center(p['uv']))>18
                        for p in self.samples[offset::2]+self.pending[::2]),'use a new position and repeat right')
        elif np.max(abs(top.support(uv)-top.support(self.samples[-1]['uv'])))>3.:
            self.samples.pop()
            self.persist()
            raise ValueError('Red moved or obscured. Repeat both arms. '+self.hint())
        item['uv']=uv
        return item

    def legacy(self):
        step=self.steps[len(self.samples)]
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
        return value

    def persist(self):
        b.atomic(self.out/'samples.json',dict(mode=self.mode,steps=self.steps[:len(self.samples)],
                 data=self.samples,pending=self.pending,signature=self.signatures,binding=self.binding))

    def sample(self,c):
        legacy=self.mode=='full' or (self.mode=='solo' and len(self.samples)<4)
        value=self.legacy() if legacy else self.shared(c)
        c.gate.check()
        self.samples.append(value)
        if self.pending and (len(self.samples)%2==0 or self.mode=='solo' and len(self.samples)<=4
                             or self.mode=='fixed' and len(self.samples)>8):
            self.samples.extend(self.pending)
            self.pending=[]
        if len(self.samples)==len(self.steps):
            self.fit()
        self.persist()
        return self.hint()

    def hint(self):
        if self.cfg.get('verified'):
            return 'Registration active. Reset, place blocks, Check before Run.'
        if self.candidate:
            if getattr(self,'recovered',False):
                return 'Six-point estimate. Review residuals and centering in terminal before approval.'
            return 'Review candidate.json. Approve in terminal, then Reset and Check.'
        if getattr(self,'review_error',None):
            entry='field.py' if getattr(self,'unified',False) else 'ls_console.py'
            return f'Use python {entry} redo {self.root.name} {self.out.name} {self.retry_number}'
        return f'{len(self.samples)+1}/{len(self.steps)} next Check = '+self.steps[len(self.samples)]

    def fit(self):
        def rows(i,n):
            return [dict(q=self.samples[k],uv=self.samples[k+1]) for k in range(i,i+2*n,2)]
        try:
            if self.mode=='full':
                right,left,jaws=rows(4,6),rows(16,8),self.samples[:4]
            elif self.mode=='fixed':
                right=self.samples[:8:2]
                left=[dict(q=l['q'],uv=r['uv']) for r,l in zip(right,self.samples[1:8:2])]
                left.extend(self.samples[8:])
                jaws=[v['jaw'] for v in right]
            else:
                right=self.samples[-12::2]
                left=[dict(q=l['q'],uv=r['uv']) for r,l in zip(right,self.samples[-11::2])]
                jaws=self.samples[:4] if self.mode=='solo' else [v['jaw'] for v in right[:4]]
            result,report=solve_sort(self.source,right,left,jaws,LEFT_SPANS[arm.REF['station']],
                                     reuse=self.mode=='fixed')
            report['mode']=self.mode
        except (ValueError,np.linalg.LinAlgError) as exc:
            if self.mode=='full':
                self.samples=self.samples[:-2]
            else:
                # Keep every pair for a targeted retry, including the last.
                self.review_error=str(exc)
                offset=4 if self.mode=='solo' else 0
                self.retry_number=(offset+2*exc.point-1 if isinstance(exc,PointError)
                                   else 'CHECK_NUMBER')
                if self.mode=='fixed' and isinstance(exc,PointError) and exc.point>4:
                    self.retry_number=exc.point+4
            self.persist()
            print('Fit failed.',str(exc),self.hint(),flush=True)
            raise ValueError(str(exc)+' '+self.hint()) from exc
        self.candidate=result
        self.recovered='recovery' in report
        path=self.out/'candidate.json'
        b.atomic(path,dict(report=report,session=self.id,signature=self.signatures,
                           profile=result,binding=self.binding))
        self.sha=b.digest(path)
        print('Review',path,report,flush=True)
        if 'refit' in report['left']:
            print('Corners passed. Final fit uses six left points. No independent final holdout.',flush=True)
        if self.recovered:
            r=report['recovery']
            print('Six-point estimate. Both inner points used. No independent left holdout.',
                  'Peak camera/left spread (mm)',round(max(r['camera_spread_mm']),2) if 'camera_spread_mm' in r else 'fixed',
                  round(max(r['left_spread_mm']),2),
                  'Shared centering bias is unobservable. If unsure, redo the affected pair.',flush=True)
        entry='field.py' if getattr(self,'unified',False) else 'ls_console.py'
        print('python',entry,'approve',self.root.name,self.out.name,self.sha,flush=True)

    def requests(self):
        path=self.out/'request.json'
        if not path.exists():
            return
        req=b.read(path)
        path.unlink()
        self.ready=None
        if req['operation']=='redo':
            n=int(req['value'])
            offset=4 if self.mode=='solo' else 0
            require(not self.pending and 1<=n<=min(len(self.samples)+1,len(self.steps)),
                    'finish the current pair first or check redo index')
            if (self.mode!='full' and len(self.samples)>offset and len(self.samples)%2
                    and not (self.mode=='fixed' and len(self.samples)>8)):
                require(n>=len(self.samples),'complete or redo the unfinished pair first')
            if self.mode!='full':
                count=1 if n<=offset or self.mode=='fixed' and n>8 else 2
                start=(n-1)//count*count
                self.pending=self.samples[start+count:]
                self.samples=self.samples[:start]
            else:
                self.samples=self.samples[:n-1]
            self.review_error=None
            self.candidate=None
            self.cfg['verified']=False
            self.persist()
            raise RuntimeError(self.hint())
        require(req['operation']=='approve' and self.candidate and self.sha==req['value']==b.digest(self.out/'candidate.json'),
                'candidate changed')
        self.cfg=dict(self.candidate)
        self.cfg['verified']=True


def install(mod,session,*,router=None):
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
        if getattr(self,'ls_home',False):
            sig=verify_devices(self,robots,session.task,normalized=False)
            require(session.signatures in (None,sig),'motor calibration changed')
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

    def dispatch(self,operation,name):
        nonlocal session
        if router is None:
            return guarded(self,operation,name)
        if operation=='release':
            router.clear(self)
            return execute(self,operation,name)
        require(name in ('stack','lift','sort'),'unsupported task')
        if name=='stack':
            router.reset_others(name)
            return execute(self,operation,name)
        self.field_ready=None
        with b.locked(router.root):
            router.reset_others(name)
            session=router.get(name,self)
            try:
                return guarded(self,operation,name)
            finally:
                if name=='sort':
                    try:router.record(session)
                    except OSError as exc:print('Sort status write failed',exc,flush=True)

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
            self.ls_home=True
            try:return execute(self,operation,name)
            finally:self.ls_home=False
        require(operation in ('check','run'),'unsupported operation')
        session.devices(self)
        if session.task=='sort':
            if (session.out/'request.json').exists():
                ready=None
            session.requests()
            if getattr(session,'review_error',None):
                raise ValueError(session.hint())
            # An extra Check during review must not append a thirteenth
            # measurement, invalidate the candidate or open a driver.
            if operation=='check' and session.candidate and not session.cfg['verified']:
                raise RuntimeError(session.hint())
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
                message=session.sample(self)
                print(message,flush=True)
                raise RuntimeError('Saved. '+message)
            if operation=='check':
                require(context.get('checked') and context.get('first'),'repeat Check')
                session.ready=(time.monotonic(),context['checked'])
                return 'Ready. XY mm '+str(context['checked'])
            return ('Holding. '+context['issue']) if context.get('issue') else result
        finally:
            context.clear()

    cls.execute,cls.read_state,cls.images,cls.camera_samples,cls.action=dispatch,reading,capture,frames,checked_action


class Router:
    """One live GUI. Preserve surveys across task switches, never Run tickets."""
    def __init__(self,root,meta):
        self.root,self.meta=root,meta
        self.sessions={}

    def reset_others(self,name):
        for task,s in self.sessions.items():
            if task!=name:s.ready=None

    def clear(self,controller):
        controller.field_ready=None
        self.reset_others(None)

    def get(self,name,c):
        state=b.read(self.root/'state.json')
        s=self.sessions.get(name)
        if s is None or s.token!=state['token']:
            mode=state.get('survey')
            if name=='sort':
                require(mode,'In terminal B: python field.py sort '+self.root.name+'  (add --moved if moved)')
            else:
                require(state['current'],'need right view, use guide --top after moving the camera')
            left=c.arms.get('left_arm',('',''))[1]
            s=Session(self.root,name,left,mode or 'fixed',live=self.meta)
            self.sessions[name]=s
        return s

    def record(self,s):
        b.atomic(self.root/'sort-status.json',dict(token=s.token,folder=s.out.name,
                 approved=s.cfg['verified'],hint=s.hint(),checks=len(s.samples),total=len(s.steps)))


def install_unified(mod,root,meta):
    router=Router(root,meta)
    b.install(mod,root,meta,unified=True)
    install(mod,None,router=router)
    gui=mod.Console
    init,select,tick=gui.__init__,gui.select_task,gui.tick
    def switch(self,*a,**kw):
        router.clear(self.controller)
        task=self.task.get()
        path=b.POLICY if task=='stack' else POLICY
        if self.controller.submission!=path:
            self.controller.set_submission(path)
            self.policy_path.set(str(path))
            self.update_title()
        select(self,*a,**kw)
        if task=='sort' and not self.controller.gate.latched.is_set():
            state=b.read(root/'state.json')
            s=router.sessions.get('sort')
            mode=state.get('survey')
            label=('In terminal B: python field.py sort '+root.name+' (add --moved if moved)')
            if mode:label='1/'+str(len(sequence(mode)))+' next Check = '+sequence(mode)[0]
            if s and s.token==state['token']:label=s.hint()
            self.status.set(label)
    def initial(self,*a,**kw):
        init(self,*a,**kw)
        self.task.set('stack')
        self.select_task()
    def guide(self):
        tick(self)
        s=router.sessions.get('sort')
        if (not self.closing and self.busy and not self.controller.gate.latched.is_set()
                and (getattr(s,'withdraw',False) or getattr(self.controller,'top_withdraw',False))):
            self.status.set('Pose read. Withdraw finger NOW. Keep red cube still. Waiting for photo.')
    gui.__init__,gui.select_task,gui.tick=initial,switch,guide
    return router


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('task',choices=['lift','sort','approve','redo'])
    p.add_argument('name')
    p.add_argument('folder',nargs='?')
    p.add_argument('value',nargs='?')
    p.add_argument('--project',type=Path,default=Path.home()/'2026eai_proj')
    p.add_argument('--left-id')
    p.add_argument('--survey',choices=['paired','solo','full'],default='paired',
                   help='Sort only. 12 combined, 16 separate jaw checks, or 32 original checks.')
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
    session=Session(root,args.task,args.left_id,args.survey)
    install(mod,session)
    init,tick=mod.Console.__init__,mod.Console.tick
    def guide(self):
        tick(self)
        if not self.closing and self.busy and getattr(session,'withdraw',False) and not self.controller.gate.latched.is_set():
            self.status.set('Pose read. Withdraw finger NOW. Keep red cube still. Waiting for photo.')
    mod.Console.tick=guide
    def select(self,*a,**kw):
        init(self,*a,**kw)
        self.task.set(args.task)
        self.select_task()
        if args.task=='sort':
            self.status.set(session.hint())
    mod.Console.__init__=select
    if args.task=='sort':
        print(session.hint(),flush=True)
    sys.argv=[mod.__file__,*cli]
    return mod.main()


if __name__=='__main__':
    main()
