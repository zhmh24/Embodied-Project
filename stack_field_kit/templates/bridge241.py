"""Run the unmodified course GUI with an in-process read-only Check observer."""
import hashlib, importlib.util, os, re, time, uuid
from contextlib import contextmanager
from pathlib import Path
from station241 import HERE, COURSE_URDF, np, json, sys, j, arm, require
from motion_feedback import Attempt, ConsoleCopy, emit, mirror, observe

POLICY=HERE/'live241.py'
CTX={}
def read(path):return json.loads(path.read_bytes())
def key():return uuid.uuid4().hex
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def atomic(path,body):
    tmp=path.with_name('.'+key())
    try:
        j.write(tmp,body)
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)

@contextmanager
def locked(root):
    lock=root/'operation.lock'
    try: lock.mkdir()
    except FileExistsError: raise ValueError('控制台操作中，等完成后重试')
    try: yield
    finally: lock.rmdir()

def new_session(root,offline=False):
    require(not root.exists(),'会话目录已存在。保留该目录，换一个新会话名。')
    root.mkdir(parents=True,exist_ok=False)
    for name in ('frames','logs','versions'): (root/name).mkdir()
    meta=dict(session=key(),boot=time.time(),domain='offline' if offline else 'measured',
              station=arm.REF['station'],reference=j.REFERENCE,
              urdf=digest(COURSE_URDF))
    require(meta['urdf']==arm.REF['urdf_hash'],'URDF 与指尖模型不符')
    atomic(root/'boot.json',meta)
    atomic(root/'state.json',dict(current=None,previous=None,token=key(),generation=0))
    emit(root,'session',station=meta['station'],session=meta['session'],domain=meta['domain'],
         arm_change_threshold_deg=.2,gap_order=['table','shoulder','cubes'])
    print('Stack log',root/'events.jsonl',flush=True)
    return meta

def verify(root,version,meta):
    require(version and re.fullmatch('[0-9a-f]{32}',version['id']),'尚未启用标定')
    folder=root/'versions'/version['id']
    path=folder/'profile.json'
    require(version['sha']==digest(path) and version['report']==digest(folder/'report.json'),'版本校验失败')
    if 'preview' in version:
        require(version['preview']==digest(folder/'review.png'),'轮廓图被修改，请重新核对')
    cfg=read(path)
    station=cfg['stack_station']
    hardware=meta['domain']=='measured'
    require(read(root/'boot.json')==meta and station['session']==meta['session']
        and station['station']==cfg['station']==meta['station']==arm.REF['station']
        and meta['reference']==j.REFERENCE
        and cfg['domain']==meta['domain'] and cfg['valid_for_hardware'] is hardware
        and cfg['offline_only'] is (not hardware) and station['verified'] is hardware
        and not station.get('sim_survey') and Path(cfg['urdf']).resolve()==COURSE_URDF.resolve()
        and digest(COURSE_URDF)==meta['urdf'],'当前控制台与标定不匹配')
    return path

def stage(root,profile,report,meta,binding,generation):
    uid=key()
    folder=root/'versions'/uid
    folder.mkdir()
    j.write(folder/'profile.json',profile)
    j.write(folder/'report.json',report)
    version=dict(id=uid,sha=digest(folder/'profile.json'),report=digest(folder/'report.json'),
                 binding=binding,generation=generation)
    path=verify(root,version,meta)
    backend(path,meta,{'right_arm':arm.SCALE})
    return version

def switch(root,action,meta,expected=None):
    with locked(root):
        s=read(root/'state.json')
        if action=='activate':
            require((root/'candidate.json').is_file(),'无待启用的候选')
            v=read(root/'candidate.json')
            require(expected==v['id'] and s['generation']==v['generation'] and v.get('preview'),'候选已改变，请重新核对')
        elif action=='rollback':
            v=s['previous']
            require(v and v['generation']==s['generation'] and v['id']==expected,'当前机位无上个可用版本或版本已变')
        elif action in ('pause','moved'):
            v=None
        else:raise ValueError(action)
        if v:verify(root,v,meta)
        if action=='moved':
            (root/'candidate.json').unlink(missing_ok=True)
            s['previous']=None
            s['generation']+=1
        elif s['current']!=v and s['current'] is not None:
            s['previous']=s['current']
        s.update(current=v,token=key(),paused=action=='pause')
        atomic(root/'state.json',s)
        emit(root,'calibration',action=action,version=v['id'] if v else None,generation=s['generation'])
    return v

def scale_check(scales):
    require(set(scales)=={'right_arm'} and np.shape(scales['right_arm'])==(6,)
            and np.allclose(scales['right_arm'],arm.SCALE,rtol=0,atol=2e-7),'241 右臂量程不匹配')

def backend(path,meta,scales,estimate=None):
    from policy_v2 import DummyPolicy, DummyPolicyConfig
    scale_check(scales)
    if estimate is None:os.environ['TRACK1_V2_PROFILE']=str(path)
    else:os.environ.pop('TRACK1_V2_PROFILE',None)
    os.environ['STACK_241_SESSION']=meta['session']
    if meta['domain']=='offline': os.environ['TRACK1_V2_OFFLINE']='1'
    else: os.environ.pop('TRACK1_V2_OFFLINE',None)
    policy=DummyPolicy(DummyPolicyConfig(policy_type='single_arm'))
    policy.reset()
    policy.enable_normalized()
    policy.set_normalized_scales(scales)
    policy.configure('stack',live_estimate=estimate)
    from station241 import StationLocator
    loc=policy.controller.locator
    policy.controller.locator=StationLocator(loc.intrinsics,loc.world_to_camera)
    return policy

def binding(controller):
    port,ident=controller.arms['right_arm']
    views=getattr(controller,'views',None)
    aligned=views.active_for('stack') if callable(getattr(views,'active_for',None)) else getattr(views,'enabled',False)
    require(controller.normalized and not getattr(controller,'match_lighting',False)
        and not aligned and not getattr(controller,'wrist_lighting',{}).get('right_wrist',False),
        '请选择 Normalized，关闭 Stack 视图对齐、顶摄和腕摄 Match lighting')
    require(port and ident=='so101_rf' and controller.submission and Path(controller.submission).resolve()==POLICY,
            '请选 241 右臂 so101_rf 和 live241.py')
    cams=[str(controller.camera_ports[k] or '') for k in ('front','right_wrist')]
    require(all(cams) and len(set(cams))==2,'请核对顶摄和右腕摄端口')
    return [str(port),ident,*cams]

def driver(controller,robots):
    scale_check(controller.scales)
    actual=robots['right_arm'].calibration
    fields=('id','range_min','range_max','homing_offset','drive_mode')
    found=[[int(getattr(actual[k],f)) for f in fields] for k in arm.ORDER]
    require(found==arm.REF['signature'],'实际驱动读到的右臂标定与 241 不一致，禁止套用')

def save_frame(root,meta,op,mismatch):
    stamp=time.time()
    stamps=op['stamps']
    require(set(stamps)=={'front','wrist'} and max(abs(op['when']-v) for v in stamps.values())<=.45
            and abs(stamps['front']-stamps['wrist'])<=.3,'图像与读数相隔过久，请静止后重试')
    raw=op['raw']
    head=dict(operation='check',task='stack',simulated=False,joint_order=arm.ORDER,joint_units='normalized',
              arms={'right_arm':dict(calibration_id='so101_rf')},time=op['started'])
    decoded=arm.decode(head,list(raw)) if meta['domain']=='measured' else np.array(raw)*arm.SCALE
    require(all(a.shape==(480,640,3) and a.dtype==np.uint8 for a in op['images'].values()),'课程图像分辨率或格式异常')
    record=dict(id=key(),time=stamp,started=op['started'],session=meta['session'],domain=meta['domain'],
                binding=op['binding'],generation=op['generation'],raw=raw,q=decoded,skew_ms={k:(op['when']-v)*1000 for k,v in stamps.items()},
                mismatch=mismatch)
    path=root/'frames'/(record['id']+'.npz')
    np.savez_compressed(path,front=op['images']['front'],wrist=op['images']['wrist'])
    record['sha']=digest(path)
    atomic(path.with_suffix('.json'),record)
    atomic(root/'last.json',dict(id=record['id'],started=op['started']))
    print('241 Check 已保存',record['id'][:8],flush=True)

def checkpoint(root,v,ctx):
    """Save the last preflight separately from arm calibration observations."""
    from station241 import cv2,top
    front=ctx['images']['front']
    cfg=read(verify(root,v,ctx['meta'])) if v else ctx['estimate']
    from station241 import review_camera
    model=review_camera(cfg)
    image=front[:,:,::-1].copy()
    region=cv2.convexHull(np.array(cfg['stack_station']['region_mm'],'f')).reshape(-1,2)
    outline=[]
    # Raw top frames are distorted. Draw sampled boundaries at cube center height.
    for a,z in zip(region,np.roll(region,-1,axis=0)):
        outline.extend(np.linspace(a,z,24,endpoint=False))
    xy=np.asarray(outline)
    uv=model.project(np.c_[xy,np.full(len(xy),15.)])
    cv2.polylines(image,[np.rint(uv).astype('i')],True,(0,200,255),2)
    for i,clr in enumerate(('red','green')):
        if ctx.get('checked'):
            x,y=ctx['checked'][i]
            pt=model.project(np.array([[x,y,15.]]))[0]
            cv2.drawMarker(image,tuple(np.rint(pt).astype(int)),(255,255,0),cv2.MARKER_CROSS,18,2)
        hull=top.hull(front,clr)
        if hull is not None:cv2.polylines(image,[hull.astype('i')],True,(255,130,20),1)
    cv2.rectangle(image,(0,0),(640,25),(25,25,25),-1)
    label=(v['id'][:8] if v else 'LIVE ESTIMATE')+'   table/shoulder/cubes mm  '+str(ctx.get('gap_mm','?'))
    cv2.putText(image,label,(5,18),0,.52,(255,255,255),1,cv2.LINE_AA)
    if ctx.get('placement_hint'):
        for (x,y),letter,color in zip(ctx['placement_hint']['suggested_mm'],'RG',[(40,40,255),(40,240,50)]):
            u,w=np.rint(model.project(np.array([[x,y,15.]]))[0]).astype(int)
            cv2.circle(image,(u,w),18,(15,15,15),-1)
            cv2.circle(image,(u,w),17,color,2)
            cv2.putText(image,letter,(u-8,w+7),0,.65,color,2,cv2.LINE_AA)
        cv2.rectangle(image,(0,452),(640,480),(15,15,15),-1)
        cv2.putText(image,'SUGGESTED CENTERS ONLY   |   Recheck after placement',(6,472),0,.58,(245,245,245),1,cv2.LINE_AA)
    cv2.imencode('.png',image)[1].tofile(root/'last_check.png')
    atomic(root/'last_check.json',dict(version=v['id'] if v else 'live_estimate',time=time.time(),**{
        k:ctx.get(k) for k in ('checked','reason','gap_mm','path_mm','raw','error','partial','limit_detail','edge_arc','placement_hint')}))

def check_report(root,meta,record,error,project):
    """Describe one Check. This file never supplies readiness or calibration."""
    from station241 import top
    state=read(root/'state.json')
    version=state['current']
    rows=[]
    def note(name,status,detail=''):
        rows.append(dict(name=name,status=status,detail=detail))
    note('Stack settings and ports','PASS' if record.get('binding') else
         'FAIL' if record.get('binding_attempted') else 'UNCHECKED')
    note('Driver signature and scales','PASS' if 'raw' in record else
         'FAIL' if record.get('driver_attempted') else 'UNCHECKED')
    images=record.get('images',{})
    for view in ('front','wrist'):
        note(view+' RGB','PASS' if view in images else 'UNCHECKED')
    if 'front' in images:
        for color in ('red','green'):
            # A raw contour is a visibility hint only. The calibrated policy
            # also has occlusion handling and remains authoritative.
            visible=top.hull(images['front'],color) is not None
            note(color+' contour','SEEN' if visible else 'UNCLEAR','raw front image only')
    mismatch=error.startswith('Starting pose mismatch.')
    note('Console starting pose','FAIL' if mismatch else
         'PASS' if record.get('home_ok') else 'UNCHECKED')
    candidate=(root/'candidate.json').is_file()
    if record.get('estimate'):
        calibration='ESTIMATED'
        detail='Station priors with '+record['estimate']['stack_station']['source']
        note('First attempt','ESTIMATED',detail)
    elif version:
        calibration='ACTIVE' if record.get('profile') else 'UNCHECKED'
        detail=version['id'][:8]
    elif candidate:
        calibration,detail='PENDING','candidate has not been activated'
    elif (root/'progress.json').exists():
        calibration,detail='INACTIVE','survey in progress or paused'
    else:
        calibration,detail='MISSING','no measured profile in this session'
    estimates={}
    if calibration=='MISSING' and 'raw' in record and 'front' in images:
        from first_run import preview,cv2
        dest=root/'estimate.json'
        picture=root/'estimate.png'
        dest.unlink(missing_ok=True)
        picture.unlink(missing_ok=True)
        try:
            cfg,canvas=preview(project,record)
            cfg.update(session=meta['session'],time=time.time())
            atomic(dest,cfg)
            cv2.imencode('.png',canvas)[1].tofile(picture)
            estimates.update(table=f"{cfg['table_z_mm']:.2f} mm, stored offsets",
                             grip=f"{cfg['jaw']['held_width_pct']:.3f}% historical width",
                             wrist='station optics and mount')
            if 'front_source' in cfg:
                estimates['front']=cfg['front_source']
                if 'live_pose_error' in cfg:
                    note('Front pose','UNVERIFIED','saved corners only, current camera may have moved')
                note('Estimated block XY mm','PREVIEW',str({k:np.round(x,1).tolist()
                     for k,x in cfg.get('object_xy_mm',{}).items()}))
                if 'initial_gap_mm' in cfg:
                    note('Estimated gaps mm','PREVIEW',str(np.round(cfg['initial_gap_mm'],2)))
                plan=cfg.get('pickup_preview',{})
                note('Pickup plan without motion','PREVIEW',plan.get('status','Unavailable'))
                if 'min_finger_height_mm' in plan:
                    note('Minimum finger height by phase (mm)','PREVIEW',
                         str({k:round(x,2) for k,x in plan['min_finger_height_mm'].items()}))
                    note('Limitations','PREVIEW',plan['limitations'])
            if 'live_pose_error' in cfg:note('Live tape fit','UNCHECKED',cfg['live_pose_error'])
            note('Estimate files','PREVIEW',str(dest)+' and '+str(picture))
        except Exception as exc:
            note('Estimate','FAIL',str(exc))
    for key,name in [('table','Table and joint offsets'),('grip','Gripper opening'),
                     ('front','Front camera to base'),('wrist','Wrist camera to hand')]:
        if key in estimates:note(name,'ESTIMATED',estimates[key])
        else:note(name,calibration,detail)
    if record.get('gap_mm') is not None:
        note('Table / shoulder / block gaps','INFO',str(record['gap_mm'])+' mm')
    if record.get('path_mm') is not None:
        note('Unfolding path minimum gaps','INFO',str(record['path_mm'])+' mm')
    for warning in record.get('clearance_warnings',[]):
        note('Predicted clearance','WARNING',str(warning))
    if record.get('placement_hint'):
        note('Suggested red / green centers (mm)','INFO',str(record['placement_hint']['suggested_mm'])+' See last_check.png. Recheck required.')
    if record.get('checked') is not None:
        note('Red / green XY','INFO',str(record['checked'])+' mm')
    if error:note('Console Check','BLOCKED',error)
    note('Stack policy preflight','PASS' if not error else
         'FAIL' if (record.get('profile') or record.get('first')) and record.get('home_ok') else 'UNCHECKED')
    report=dict(session=meta['session'],time=time.time(),station=meta['station'],
                version=version['id'] if version else None,rows=rows,error=error)
    atomic(root/'check_report.json',report)
    print_report(report)

def print_report(report):
    print('Stack Check',report['station'],time.strftime('%H:%M:%S',time.localtime(report['time'])))
    for row in report['rows']:
        print(f"  [{row['status']}] {row['name']}",row['detail'])
    print('Snapshot only. Use the current GUI readiness indicator.',flush=True)

def install(mod,root,meta,*,first_attempt=False,known=None):
    """No changes to the course bus, trajectory, Reset, Release or Stop methods."""
    require(list(mod.JOINTS)==arm.ORDER,'课程关节顺序已变')
    cls=mod.Controller
    execute,images,samples,state=cls.execute,cls.images,cls.camera_samples,cls.read_state
    def frames(self,task):
        if CTX.get('first'):
            from startup_view import startup_samples
            values=startup_samples(samples,self,task,CTX)
        else:values=samples(self,task)
        if CTX.get('mode'):
            require(all(v[1].shape==(480,640,3) and v[1].dtype==np.uint8 for v in values.values()),
                    '请检查相机原始图像，需 640×480，避免自动缩放影响内参')
            if CTX.get('in_images'):CTX['stamps']={k:v[0] for k,v in values.items()}
        return values
    def capture(self,name):
        from startup_view import first_images
        def read():
            return first_images(images,self,name,CTX) if CTX.get('first') else images(self,name)
        if CTX.get('mode')!='check':return read()
        CTX['in_images']=True
        try: result=read()
        finally: CTX['in_images']=False
        CTX['images']={k:v.copy() for k,v in result.items()}
        return result
    def reading(self,robots):
        result=state(self,robots)
        if CTX.get('mode') and 'raw' not in CTX:
            CTX['when']=time.monotonic()
            CTX['driver_attempted']=True
            driver(self,robots)
            CTX.update(scales=self.scales,raw=result['right_arm'].tolist())
        if CTX.get('mode')=='run':
            observe(CTX['trace'].capture,self,result['right_arm'])
        return result
    def guarded(self,operation,name,record):
        token=getattr(self,'field_ready',None)
        self.field_ready=None
        if operation not in ('check','run'):
            if operation in ('home','reset'):
                require(name=='stack','请切回 Stack，其他任务请用课程原控制台')
                with locked(root):
                    if not read(root/'state.json')['current'] and (root/'progress.json').exists():
                        raise ValueError('采集中禁止 Reset，请先结束采集并撤离参照物')
                    return execute(self,operation,name)
            return execute(self,operation,name)
        require(name=='stack' and ((self.simulation is None)==(meta['domain']=='measured')),
                '现场启动器只支持对应会话的 Stack')
        record['binding_attempted']=True
        dev=binding(self)
        record['binding']=dev
        with locked(root):
            s=read(root/'state.json')
            v=s['current']
            require(read(root/'boot.json')==meta,'无效现场会话')
            if v:require(v['binding']==dev,'端口变化，请重标')
            first=(first_attempt and not v and not s.get('paused') and meta['domain']=='measured' and s['generation']==0
                   and not (root/'progress.json').exists() and not (root/'candidate.json').exists())
            if operation=='run':
                age=time.monotonic()-token[1] if token else None
                issue=('no_active_profile' if not (v or first) else 'check_required' if not token else
                       'profile_changed' if token[0]!=s['token'] else 'check_expired' if age>=120 else '')
                record['trace'].issue=issue
                record['trace'].log('readiness',age_s=age,issue=issue,version=v['id'] if v else None)
                require(not issue,
                        '请先启用现场标定并重新 Check，未发送动作')
                if first:
                    require(len(token)==5 and token[3]==dev,'Device changed. Check again.')
            path=verify(root,v,meta) if v else None
            collecting=not v and (root/'progress.json').is_file() and not (root/'candidate.json').exists()
            CTX.clear()
            CTX.update(mode=operation,profile=path,meta=meta,binding=dev,started=time.time(),trace=record['trace'],
                       first=first,project=mod.ROOT,known=known,
                       previous=token[4] if first and operation=='run' else None,
                       generation=s['generation'],expected=token[2] if operation=='run' else None)
            try:
                try: result=execute(self,operation,name)
                except RuntimeError as error:
                    if operation=='check' and collecting and str(error).startswith('Starting pose mismatch.') and 'raw' in CTX:
                        save_frame(root,meta,CTX,True)
                        raise RuntimeError('241 sample saved. Survey only. Run disabled. Non-Home pose.') from error
                    raise
                if operation=='check':
                    CTX['home_ok']=True
                    if not v and not first:
                        if not collecting:
                            record['trace'].issue='activation_pending' if (root/'candidate.json').exists() else 'no_active_profile'
                            raise RuntimeError('No active Stack calibration. See Check report in terminal A. No motion.')
                        save_frame(root,meta,CTX,False)
                        raise RuntimeError('241 sample saved. Survey only. Run disabled.')
                    require(CTX.get('checked'),'未完成 Geometry 首帧检查')
                    self.field_ready=(s['token'],time.monotonic(),CTX['checked'])
                    if first:
                        self.field_ready+= (dev,CTX['estimate'])
                        warning=' Camera fit uncertain.' if CTX['estimate'].get('camera_warnings') else ''
                        if CTX.get('clearance_warnings'):
                            warning+=' Clearance warning. Alternate arc passed. See check_report.json.'
                        if CTX['estimate']['stack_station']['source']=='saved_corners':
                            return 'Saved camera ready. Placement unverified.'+warning+' Review last_check.png. '+str(CTX['checked'])
                        return 'Live estimate ready.'+warning+' Review last_check.png and clearance. '+str(CTX['checked'])
                    edge=' | <9 mm. Verify clearance. Recheck on Run.' if CTX.get('edge_arc') else ''
                    return '241 Geometry ready '+v['id'][:8]+' | '+str(CTX['checked'])+edge
                return result
            except Exception as exc:
                CTX['error']=str(exc)
                raise
            finally:
                try:
                    if operation=='check' and (v or CTX.get('estimate')) and 'images' in CTX:
                        try:checkpoint(root,v,CTX)
                        except Exception as exc:print('Check 图未保存',exc,flush=True)
                finally:
                    if operation=='run' and record['trace'].first is not None:
                        observe(record['trace'].capture,self)
                        if CTX.get('estimate') and record['trace'].sent and not (root/'first_run_camera.json').exists():
                            try:
                                cfg=CTX['estimate']
                                atomic(root/'first_run_camera.json',dict(
                                    session=meta['session'],binding=dev,run_id=record['trace'].id,
                                    source=cfg['stack_station']['source'],front_K=cfg['front_K'],
                                    front_dist=cfg['front_dist'],front_from_base=cfg['front_from_base']))
                            except Exception as exc:
                                record['trace'].log('camera_snapshot_error',error=repr(exc))
                    record.update(CTX)
                    CTX.clear()
    def status(self,operation,name):
        trace=Attempt(root,operation,name)
        record={'trace':trace}
        error=''
        result=None
        try:
            result=guarded(self,operation,name,record)
            return result
        except (Exception,SystemExit) as e:
            error=str(e) or type(e).__name__
            if operation=='check' and not str(e).startswith('241 sample saved.'):
                try:atomic(root/'last_error.json',dict(time=time.time(),message=str(e)))
                except OSError:pass
            raise
        finally:
            for handler in getattr(getattr(mod,'RUN_LOG',None),'handlers',()):
                if isinstance(handler,ConsoleCopy):handler.flush()
            observe(trace.finish,error,result,record)
            if operation=='check' and not error.startswith('241 sample saved.'):
                try:check_report(root,meta,record,error,mod.ROOT)
                except Exception as exc:print('Could not write Check report',exc,flush=True)
    cls.camera_samples,cls.images,cls.read_state,cls.execute=frames,capture,reading,status

def load_console(project):
    path=project/'scripts'/'robot_console.py'
    require(path.is_file(),'找不到课程 scripts/robot_console.py，请指定 --project')
    sys.path[:0]=[str(path.parent),str(project)]
    spec=importlib.util.spec_from_file_location('_course241',path)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod

def console(root,project,extra,*,first_attempt=True,known=None):
    mod=load_console(project)
    args=mod.build_parser()
    cli=[str(POLICY),'--normalized','--log-dir',str(root/'logs'),'--right-id','so101_rf','--left-port','']
    for name in ('match-camera-views','match-front-lighting','match-wrist-lighting'):
        if '--'+name in args._option_string_actions: cli.append('--no-'+name)
    cli.extend(extra)
    args.parse_args(cli)
    meta=new_session(root)
    install(mod,root,meta,first_attempt=first_attempt,known=known)
    emit(root,'startup_mode',first_attempt=first_attempt,known_centers_mm=known)
    init=mod.Console.__init__
    def select(self,*a,**kw):
        init(self,*a,**kw)
        self.task.set('stack')
        self.select_task()
    mod.Console.__init__=select
    sys.argv=[mod.__file__,*cli]
    print('241 Stack，请先点 Check readiness 查看诊断。需要标定时在另一终端运行 collect。',flush=True)
    try:
        with mirror(mod,root,CTX):
            return mod.main()
    except (Exception,SystemExit) as exc:
        emit(root,'console_error',error=repr(exc))
        raise
    finally:atomic(root/'closed.json',dict(time=time.time()))
