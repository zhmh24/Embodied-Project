"""Entry for 241. Run console and guide in two terminals. No automatic robot motion."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import argparse, time, tempfile
from pathlib import Path
if __name__=='__main__':
    # Give actionable instructions even if the import of the geometry stack fails.
    import importlib.util
    missing=[k for k in ('numpy','cv2','scipy') if importlib.util.find_spec(k) is None]
    if missing:
        raise SystemExit('缺少依赖 '+', '.join(missing)+'。先激活课程 .venv，按 README.md 检查环境。')
import bridge241 as b
from station241 import (HERE,require,arm,j,np,json,sys,offsets,touch,silhouette,
                        survey,COURSE_URDF,cv2)
from bridge241 import atomic,read
from station241 import NeedConfirm,grip_samples,confirm_quality
cv2.setNumThreads(1)

LABEL=['近左','近右','远右','远左','内部抓取区','内部放置区']
JAW=['空夹轻合','重新张开后空夹轻合','轻贴红块两侧','张开重放，轻贴红块两侧']

def tasks(levels,fast,repeat=False,compact=False,paired=False):
    seq=[]
    for i,(spec,label) in enumerate(j.plan('joint',levels)):
        if compact and i>=4:break
        seq.append((f'j{i+1}',f"{j.LABEL[spec['kind']]} {spec['mm']:g} mm，{label}"))
    seq.extend((f'a{i+1}',s) for i,s in enumerate(JAW))
    for i,l in enumerate(LABEL,1):
        seq.append((f'p{i}',l+'，红块放稳，固定指尖轻触顶面中心，活动指悬空'))
        if repeat:
            seq.extend([(f'b{i}',l+'，手指移开后重新对中一次，红块保持不动'),
                        (f'c{i}',l+'，移开后第三次独立对中，红块保持不动')])
        if fast or not paired:
            seq.append((f't{i}',l+'，不动红块，移开手臂，顶图完整看到红块'))
        if not fast:
            distance=['较近','较远，比 w1 提高约 60 mm','较近','较远','中等距离','另一俯仰角'][i-1]
            seq.append((f'w{i}',l+'，红块仍不动，腕摄看全红块，'+distance+('，尽量同时让顶摄看全红块' if paired else '')))
    return seq

def checklist(data):
    seq=tasks(data['levels'],data['fast'],data.get('repeat'),data.get('compact'),data.get('paired'))
    result=[]
    for k,label in seq:
        if data.get('auto_top') and k.startswith('t') and k[1:] not in data['extra_top']:
            continue
        result.append((k,label))
        if k.startswith('w') and data.get('paired') and k[1:] in data.get('extra_top',[]):
            result.append(('t'+k[1:],'红块保持不动，手臂移开，只补顶图'))
    if data.get('verify') and not data['fast']:
        extra=[('v1','独立验收，换距离和俯仰，固定指触裸桌，活动指悬空'),
               ('v2','独立验收，换一处和俯仰，固定指触 30 mm 红块顶面，活动指悬空')]
        if data.get('compact'):result.extend(extra)
        else:result[17:17]=extra
    return result

def confirmations(data):
    if data.get('verify') and not data['fast']:
        return [data['samples'][key]['q'] for key in ('v1','v2')]

def request_two(root,meta,data,why):
    print(why,flush=True)
    data['verify']=True
    atomic(root/'progress.json',data)
    for key,label in checklist(data):
        if key[0]!='v':continue
        while key not in data['samples']:
            rec=wait(root,key,label)
            try:accept(root,meta,data,key,rec)
            except ValueError as e:
                print('请重试',e)
                continue
            atomic(root/'progress.json',data)
            print(key,'已保存',flush=True)

def usable_top(im):
    try:uv=silhouette(im)
    except ValueError:return False
    box=cv2.minAreaRect(uv.astype('f'))[1]
    area=cv2.contourArea(uv.astype('f'))
    return min(box)>.70*max(box) and area>=.87*box[0]*box[1]

def load_sample(root,meta,k,data):
    rec=data['samples'][k]
    uid=rec['id']
    path=root/'frames'/(uid+'.npz')
    require(rec==read(path.with_suffix('.json')) and rec['session']==meta['session']
            and rec['domain']==meta['domain'] and rec['binding']==data['binding']
            and (k[0] in 'jav' or rec['generation']==data['generation'])
            and rec['sha']==b.digest(path),'样本已改变或机位不一致 '+k)
    return rec

def image(root,rec,which):
    with np.load(root/'frames'/(rec['id']+'.npz'),allow_pickle=False) as f:return f[which]

def accept(root,meta,data,k,rec):
    samples=data['samples']
    require(rec['session']==meta['session'] and rec['domain']==meta['domain']
            and rec['generation']==data['generation'] and rec['started']>=meta['boot'],'非当前机位的 Check')
    require(not data.get('binding') or rec['binding']==data['binding'],'端口变化，需要重新开会话')
    require(rec['id'] not in [r['id'] for r in samples.values()],'Check 已经使用')
    q=np.asarray(rec['q'])
    part,idx=k[0],int(k[1:])
    if part=='j':
        plan=j.plan('joint',data['levels'])
        prev=[dict(**plan[int(t[1:])-1][0],q=r['q']) for t,r in samples.items() if t.startswith('j') and int(t[1:])<idx]
        j.pose_quality(q,plan[idx-1][0]['kind'],prev)
        if idx<=9:
            print('肩肘腕俯仰 °',np.round(q[1:4],1))
        else:
            print('同点俯仰和 °',round(sum(q[1:4]),1))
        print('基线指尖高度 mm',round(j.contact(q)[0,2],1),'参照',plan[idx-1][0]['mm'])
    elif part=='v':
        prev=[r['q'] for name,r in samples.items() if name[0] in ('jpv' if data.get('compact') else 'jv')]
        confirm_quality(q,prev)
        print('独立触点，不参与拟合，参照 mm',0 if idx==1 else 30)
    elif part=='a':
        print('夹爪读数',round(q[5],2))
    elif part in 'pbc':
        j.pose_quality(q,'height',[])
        if part in 'bc':
            prev=[samples[z+str(idx)]['q'] for z in ('p' if part=='b' else 'pb')]
            require(all(np.max(abs(q[:5]-np.asarray(v)[:5]))>.05 for v in prev),'请移开再重新对中，不要重复读同一姿态')
        if data.get('compact') and not data['fast']:
            xyz=j.contact(q)[0]
            require(abs(xyz[2]-30.)<15,'固定指与 30 mm 参照高度差过大，请核对接触')
        else:
            xyz=touch(q,np.asarray(data['delta']))
        print('固定指 mm',np.round(xyz,1))
        if part=='c':
            from station241 import reference_point
            _,scatter=reference_point(dict(q=q,repeat=prev),np.asarray(data['delta']))
            print('三次对中平面最大偏差 mm',round(scatter,2))
    else:
        wrist=part=='w'
        im=image(root,rec,'wrist' if wrist else 'front')
        uv=silhouette(im,wrist)
        if wrist:
            from station241 import camera,projection,wrist_matrix,PRIORS,top
            if data.get('compact'):
                require(not j.marks(q[None],np.array(data['delta']))[1].any(),
                        '当前腕摄姿态在先验下超出模型范围，请换俯仰角')
            coord=j.contact(samples['p'+str(idx)]['q'],np.array(data['delta']))[0]
            verts=top.cube([*coord[:2],0])
            best=np.inf
            for model in [PRIORS,*PRIORS.get('alternate',[])]:
                m=wrist_matrix(model['wrist_from_tip'])@camera(q,np.array(data['delta']))
                k0=np.array(model['wrist_K'],float)
                if np.min(verts@m[2,:3]+m[2,3])<=25:continue
                options=[k0[0,0],950.,1220.] if k0[0,0]>850 else [k0[0,0],465.,570.,620.]
                for focal in options:
                    k0[0,0]=k0[1,1]=focal
                    xyy,err=top.fit_cube(uv,coord[:2],projection(m,k0),4)
                    best=min(best,err)
                    if np.linalg.norm(xyy[:2]-coord[:2])<25 and err<15:break
                else:continue
                break
            else:raise ValueError(f'腕图与触点相差过大或轮廓不全，轮廓 RMS 最小 {best:.1f} px，请换腕姿')
            depth=(m@np.r_[coord[:2],15.,1.])[2]
            print('估计光轴深度 mm',round(depth,1))
            if idx<=4:
                values=[depth]
                for ix in range(1,idx):
                    row=samples['w'+str(ix)]
                    pos=j.contact(samples['p'+str(ix)]['q'],np.array(data['delta']))[0]
                    cam=wrist_matrix(model['wrist_from_tip'])@camera(row['q'],np.array(data['delta']))
                    values.append((cam@np.r_[pos[:2],15.,1.])[2])
                if idx>1:print('腕摄远近跨度 mm',round(np.ptp(values),1))
                if idx==4 and np.ptp(values)<40:
                    print('当前远近跨度偏小，可能沿用原始焦距。复测该组可用 --redo p4。')
        if wrist and data.get('paired'):
            front=image(root,rec,'front')
            if not usable_top(front):
                if str(idx) not in data['extra_top']:data['extra_top'].append(str(idx))
                print('顶图不够完整，保留腕图。下一步只需移开手臂补一张顶图。')
            else:
                print('已同步取得顶图，最终拟合还会检查轮廓。')
        box=cv2.boundingRect(uv.astype('f'))
        print('红块框 x y w h',box)
        cv2.polylines(im,[uv.astype('i')],True,(0,200,255),2)
        cv2.imencode('.png',im[:,:,::-1])[1].tofile(root/(k+'.png'))
    data.update(binding=rec['binding'])
    samples[k]=rec

def joint_rows(data):
    seq=j.plan('joint',data['levels'])
    rows=[]
    for i,(spec,_) in enumerate(seq,1):
        if data.get('compact') and i>4:break
        q=data['samples'][f'j{i}']['q']
        j.pose_quality(np.asarray(q),spec['kind'],rows)
        rows.append(dict(**spec,q=q))
    return rows

def solve(root,meta,data):
    records={k:load_sample(root,meta,k,data) for k,_ in checklist(data)}
    require(len(set(v['id'] for v in records.values()))==len(records),'出现重复样本，请重测')
    for i in '123456':
        group=[z+i for z in ('pbcwt' if data.get('paired') else 'pbctw') if z+i in records]
        require(all(records[v]['started']>records[u]['started'] for u,v in zip(group,group[1:])),
                '采样顺序错误，请重采该位置 p'+i)
    rows=joint_rows(data)
    jaws=[records['a'+str(i)]['q'][5] for i in range(1,5)]
    points=[]
    for i in '123456':
        source=next(k+i for k in 'twp' if k+i in records)
        if source.startswith('p'):
            require(data.get('auto_top') and records[source].get('after_touch'),'缺少撤臂后顶图')
        p=dict(q=records['p'+i]['q'],front=image(root,records[source],'front'))
        if data.get('repeat'):p['repeat']=[records[z+i]['q'] for z in 'bc']
        if not data['fast']:
            w=records['w'+i]
            p.update(wq=w['q'],wrist=image(root,w,'wrist'))
        points.append(p)
    prior=None
    if data['fast']:
        old=data['source']
        path=b.verify(root,old,meta)
        require(old['binding']==data['binding'],'设备变化，请完整复测')
        old_report=read(path.with_name('report.json'))
        require(all(old_report['samples'][k]==r['id'] for k,r in records.items() if k[0] in 'ja'),
                '关节或夹爪已重测，请重做腕图')
        prior=(read(path)['wrist_from_tip'],old_report['wrist'])
    compact=data.get('compact',False)
    profile,report=survey(rows,jaws,points,meta['session'],live=meta['domain']=='measured',prior_hand=prior,
            compact=compact,prior_joints=old_report['joints'] if data['fast'] else None,confirm=confirmations(data))
    report.update(samples={k:r['id'] for k,r in records.items()},source=data.get('source'),
                  levels=data['levels'],top_only=data['fast'],compact=compact,paired=data.get('paired',False))
    with b.locked(root):
        s=read(root/'state.json')
        require(not s['current'] and s['generation']==data['generation'],'机位已变，请重新采集')
        version=b.stage(root,profile,report,meta,data['binding'],data['generation'])
        review_image(root,version,points,profile,report)
        version.update(preview=b.digest(root/'versions'/version['id']/'review.png'))
        atomic(root/'candidate.json',version)
    return version

def review_image(root,version,points,cfg,report):
    from station241 import top,wrist_matrix,camera,projection,review_camera
    model=review_camera(cfg)
    tiles=[]
    for i,p in enumerate(points,1):
        xy=report['top'][str(i)]['xyz_mm'][:2]
        observed=silhouette(p['front'])
        yaw=model.locate(observed)[0][2]
        verts=top.cube([*xy,yaw])
        images=[('Top',p['front'],observed,model.project(verts))]
        if 'wrist' in p:
            m=wrist_matrix(cfg['wrist_from_tip'])@camera(p['wq'],report['joints']['delta'])
            pred=projection(m,np.asarray(cfg['wrist_K']))(verts)
            images.append(('Wrist',p['wrist'],silhouette(p['wrist'],True),pred))
        cells=[]
        for name,im,uv,pr in images:
            tile=im[:,:,::-1].copy()
            cv2.polylines(tile,[np.rint(uv).astype('i')],True,(0,220,255),4)
            cv2.polylines(tile,[cv2.convexHull(np.rint(pr).astype('i'))],True,(255,255,0),2)
            cv2.rectangle(tile,(0,0),(340,35),(25,30,30),-1)
            cv2.putText(tile,f'{name} {i} '+('fit' if i<5 else 'holdout'),(10,25),0,.7,(255,255,255),2)
            cells.append(cv2.resize(tile,(400,300),interpolation=cv2.INTER_AREA))
        tiles.append(np.hstack(cells))
    sheet=np.vstack([np.hstack(tiles[i:i+2]) for i in (0,2,4)])
    cv2.imencode('.png',sheet)[1].tofile(root/'versions'/version['id']/'review.png')

def preview(root,version,meta):
    path=b.verify(root,version,meta)
    rep=read(path.with_name('report.json'))
    cfg=read(path)
    print('版本',version['id'][:8],rep['domain'],'端口',version['binding'])
    print('关节',rep['joints']['method'],'肩肘腕修正 ° 和高度修正 mm',np.round(rep['joints']['delta'],3))
    diag=rep['joints']['diagnostics']
    history=diag['selected_reset']
    if history.get('state')=='simulation_only':
        print('仅供参考，本机历史',history['n'],'组，模型预测肩间隙 <0.8 mm',history['shoulder_under_0_8']['after'],
              '组，超限',history['urdf_outside']['after'],'组。当前起姿仍需单独 Check。')
    for message in diag['warnings']:print('提醒',message,'。核对当前机台，Reset 后必须重新 Check。')
    if rep['joints'].get('confirmation'):print('独立验收 v1/v2 误差 mm',rep['joints']['confirmation']['fit_mm'])
    print('桌面 mm',round(cfg['stack_station']['table_z_mm'],3),'夹持读数',cfg['jaw_profile']['width'])
    print('顶摄光心 XYZ mm',np.round(rep['mount_mm'],2))
    print('顶图验收范围四角 XY mm',np.round(cfg['stack_station']['region_mm'],1).tolist())
    print('腕摄焦距 px',round(cfg['wrist_K'][0][0],2),'多距离拟合' if rep['wrist'].get('variable_focus') else '沿用针孔先验')
    print('顶摄留出点 5/6 最大定位差 mm',np.round(cfg['stack_station']['check_mm'],2))
    print('腕摄'+('沿用上轮验证' if rep.get('top_only') else '留出点 5/6')+' mm',
          np.round([w['xy_mm'] for w in rep['wrist']['checks'][4:]],2))
    print('完整记录',path.with_name('report.json'))
    if (path.parent/'review.png').is_file():print('请打开轮廓图确认',path.parent/'review.png')

def wait(root,k,prompt):
    now=time.time()
    auto=read(root/'progress.json').get('auto_top',False)
    waiting=root/'waiting.json'
    generation=read(root/'state.json')['generation']
    atomic(waiting,dict(key=k,auto_top=auto and k.startswith('p'),generation=generation,since=now))
    try:
        print(f'[{k}] {prompt}。静止后点一次 Check，Ctrl+C 保存进度。',flush=True)
        return await_sample(root,now,generation)
    finally:
        waiting.unlink(missing_ok=True)

def await_sample(root,now,generation):
    while True:
        require(not (root/'closed.json').exists(),'控制台已关闭')
        state=read(root/'state.json')
        require(not state['current'] and state['generation']==generation,'标定轮次已变，请核对 status')
        if (root/'last_error.json').is_file():
            error=read(root/'last_error.json')
            if error['time']>=now:
                print('本次 Check 无效，请处理后重试',error['message'],flush=True)
                now=time.time()
        if (root/'last.json').is_file():
            a=read(root/'last.json')
            if a['started']>=now:return read(root/'frames'/(a['id']+'.json'))
        time.sleep(.13)

def guide(root,meta,args):
    file=root/'progress.json'
    s=read(root/'state.json')
    quick=getattr(args,'quick',False)
    full=getattr(args,'full',False)
    require(not quick or not (args.repeat or args.top or full),'--quick 单独使用，重复对中请走完整模式')
    data=read(file) if file.exists() else dict(levels=j.check_levels([0,*(args.levels or [30,60])]),
        samples={},generation=0,fast=False,repeat=args.repeat,compact=quick,paired=quick,extra_top=[])
    if quick:require(data.get('compact') and not data['fast'],'已有其他模式进度，请用 guide 续采')
    if full and data.get('compact'):
        require(not s['current'] and not data['fast'] and not args.top and not args.repeat,
                '仅在快速标定未启用时可用 --full 补测')
        require(not args.levels or args.levels[0]==30,'补测时保留已测 30 mm 触点')
        if args.levels:data['levels']=j.check_levels([0,*args.levels])
        data['compact']=False
        data['verify']=False
        for name in ('v1','v2'):data['samples'].pop(name,None)
        atomic(file,data)
        print('补足完整关节标定，已取得的触点和图像继续复用。')
    if data.get('compact'):
        require(data['levels'][1]==30 and (not args.levels or args.levels[0]==30)
                and (not args.repeat or args.top or data['fast'] or data.get('repeat')),'快速模式固定用 30 mm 方块，每点触碰一次')
    if args.top and data.get('fast') and not s['current'] and not args.redo and not s.get('arm_source'):
        print('继续尚未启用的顶摄标定。如镜头又有移动，使用 --redo top 重采六点。')
        args.top=False
    if args.top:
        src=s['current'] or s.get('arm_source')
        require(src and not args.redo,'只在同一台手臂和腕摄未变、已有成功启用版本时使用 --top')
        old=read(b.verify(root,src,meta).with_name('report.json'))
        require(not args.levels or old['levels']==[0,*args.levels],'仅重标顶摄时沿用原来的参考高度')
        data=dict(source=src,levels=old['levels'],fast=True,repeat=args.repeat,generation=s['generation']+1,
                  compact=old.get('compact',False),paired=False,extra_top=[],
                  auto_top=bool(getattr(args,'auto_photo',False)),
                  binding=src['binding'],samples={k:read(root/'frames'/(v+'.json'))
                  for k,v in old['samples'].items() if k[0] in 'ja'})
        b.switch(root,'moved',meta)
        atomic(file,data)
    elif args.redo:
        redraw=list(args.redo)
        if data['fast'] and any(t in ('arm','jaw','all') or t[0] in 'ja' for t in redraw):
            redraw.append('top')
        for target in redraw:
            require(target in ('all','top','jaw','arm') or target in dict(checklist(data)),'未知复测编号 '+target)
        if any(t in ('all','arm') or t.startswith('j') and t!='jaw' or
               data.get('compact') and (t=='top' or t[0] in 'pbctw') for t in redraw):
            data['verify']=False
            for name in ('v1','v2'):data['samples'].pop(name,None)
        if 'top' in redraw or 'all' in redraw:data['repeat']=args.repeat or data.get('repeat',False)
        require(not args.repeat or data.get('repeat'),'需要重复对中时请用 --redo top --repeat')
        if args.levels:
            if 'all' in redraw or 'arm' in redraw:data['levels']=j.check_levels([0,*args.levels])
            else:require(data['levels']==[0,*args.levels],'参考高度变化请使用 --redo arm')
        if ('top' in redraw or 'all' in redraw) and (s['current'] or s['previous']):
            # A complete resurvey may follow a moved camera, including after pause.
            # Keep the old wrist evidence but invalidate all prior overhead approvals.
            b.switch(root,'moved',meta)
            data['generation']=s['generation']+1
        elif s['current']: b.switch(root,'pause',meta)
        for target in redraw:
            if data.get('paired'):
                if target in ('top','all'):data['extra_top']=[]
                if target[0] in 'ptw' and target[1:] in data['extra_top']:data['extra_top'].remove(target[1:])
            if target in ('all','arm','jaw') or target[0] in 'ja':
                if data['fast']:
                    data.update(auto_top=False,extra_top=[],paired=data.get('compact',False))
                data.update(fast=False,source=None)
            for k in list(data['samples']):
                if (target=='all' or target=='top' and k[0] in 'pbctw'
                        or target=='arm' and k[0]=='j' or target=='jaw' and k[0]=='a'
                        or target==k or target[0] in 'pbctw' and k[0] in 'pbctw' and target[1:]==k[1:]):
                    del data['samples'][k]
        atomic(file,data)
    else:
        require(not s['current'],'现有标定在用。移动顶摄请用 guide --top，完整复测用 guide --redo all')
    require(data['generation']==read(root/'state.json')['generation'],'机位改变，需要新会话')
    if args.levels:require(data['levels']==[0,*args.levels],'参考高度与已有进度不符，调整高度请使用 --redo arm')
    require(not args.repeat or data.get('repeat'),'切到重复对中请用 --redo top --repeat')
    (root/'candidate.json').unlink(missing_ok=True)
    if not file.exists():atomic(file,data)
    seq=checklist(data)
    print('仅在现场允许的静态摆姿下操作，先支撑机械臂。采集时不用 Run 或 Reset。')
    print('采集时窗口提示 241 sample saved，以下方回执为准。')
    if data['fast']:
        seq[:]=[(k,label) for k,label in seq if k[0] not in 'ja']
        data['delta']=read(b.verify(root,data['source'],meta).with_name('report.json'))['joints']['delta']
    print('参考高度 mm',data['levels'][:2] if data.get('compact') else data['levels'],'剩余',sum(k not in data['samples'] for k,_ in seq),'个 Check。')
    if data.get('compact') and not data['fast']:
        print('快速标定。前三次碰裸桌，第 4 次碰红块顶面。相机每点先触再拍，遇遮挡按提示补顶图。')
    elif not data['fast']:print('裸桌上近、远两处各自四次对准同一点。')
    elif data.get('auto_top'):print('每个 p 点看到 Pose read 后立即撤手，红块不动。自动拍照失败时补一次 t。')
    for ix,(k,label) in enumerate(seq,1):
        if k=='a1' and data.get('compact'):
            data['delta']=[0.]*4
        elif k=='a1':
            try:
                try:d,review=offsets(joint_rows(data),confirmations(data))
                except NeedConfirm as why:
                    request_two(root,meta,data,why)
                    d,review=offsets(joint_rows(data),confirmations(data))
            except ValueError:
                try:
                    review=j.evaluate(joint_rows(data),field=True)
                    atomic(root/'contact_diagnostic.json',review)
                    err=review['fits'][review['selected']]['errors_mm']
                    print('拟合模型',review['selected'],'核对下列测量，单位 mm')
                    for group,numbers in [('height_train',[1,2,4,5,7,8]),('height_check',[3,6,9]),
                            ('point_train',[10,11,12,14,15,16]),('point_check',[13,17]),('table_check',[13,17])]:
                        print(group,' '.join(f'j{ix}={value:.2f}' for ix,value in zip(numbers,err[group])))
                    print('关节诊断',root/'contact_diagnostic.json')
                except (ValueError,OSError):pass
                print('建议复查 j1–j9 的平面高度和 j10–j17 的同点重复性，可用 --redo arm 或 --redo j编号')
                raise
            print('关节检查通过',review['method'],np.round(d,3))
            if review['method'] in ('height_only','baseline_confirmed_on_contacts'):
                print('本轮沿用 241 关节零位，需特别核对复位后实际间隙。')
            data['delta']=d.tolist()
        if k=='p1':
            jaw=[data['samples']['a'+i]['q'][5] for i in '1234']
            try:print('夹爪检查通过',grip_samples(jaw))
            except ValueError:
                print('空夹与夹持样本未可靠分离，复查夹爪，请用 --redo jaw')
                raise
        while k not in data['samples']:
            r=wait(root,k,label)
            try:accept(root,meta,data,k,r)
            except ValueError as e:
                print('请重试',e)
                if k[0] in 'bctw':
                    print(f'红块动过或先前对中有误时，Ctrl+C 暂停，重跑 guide 加 --redo p{k[1:]}。')
                continue
            if k.startswith('p') and data.get('auto_top'):
                if not r.get('after_touch'):
                    if k[1:] not in data['extra_top']:data['extra_top'].append(k[1:])
                    print('未取得撤臂后的清晰图，红块不动，单独补 t。')
                elif k[1:] in data['extra_top']:data['extra_top'].remove(k[1:])
                seq[:]=[(key,text) for key,text in checklist(data) if key[0] not in 'ja']
            atomic(file,data)
            if k.startswith('w') and data.get('paired'):seq[:]=checklist(data)
            print(f'{ix}/{len(seq)} 已保存',flush=True)
    # Recheck with the final model even after resuming an interrupted session.
    if file.is_file():data=read(file)
    try:version=solve(root,meta,data)
    except NeedConfirm as why:
        request_two(root,meta,data,why)
        version=solve(root,meta,read(file))
    preview(root,version,meta)
    print('请核对本机、四角范围、两处验收点和轮廓图，确认镜头未再移动。')
    if input('输入 APPLY 启用，其他输入只保留候选 > ').strip()=='APPLY':
        b.switch(root,'activate',meta,version['id'])
        print('配置已切换。移走参照物，按课程流程 Reset，再 Check，观察无误后由操作员点 Run。')

def rehearsal(root):
    from rehearse241 import simulate,quant
    import live241
    meta=b.new_session(root,True)
    rows,jaws,points,rig,img=simulate(400,[.4,-.7,-.4,-1.6])
    sets=tasks([0,30,60],False)
    data=dict(fast=False,levels=[0,30,60],generation=0,samples={})
    def inject(k,q,front,wrist):
        t=time.monotonic()
        op=dict(raw=(np.asarray(q)/arm.SCALE).tolist(),started=time.time(),when=t,stamps=dict(front=t,wrist=t),
                images=dict(front=front,wrist=wrist),generation=data['generation'],binding=['offline'])
        b.save_frame(root,meta,op,True)
        rec=read(root/'frames'/(read(root/'last.json')['id']+'.json'))
        accept(root,meta,data,k,rec)
        atomic(root/'progress.json',data)
    for k,_ in sets:
        if k=='p1':data['delta']=offsets(joint_rows(data))[0].tolist()
        i=int(k[1:])-1
        p=points[i%6]
        q=np.array(rows[i%17]['q'])
        if k.startswith('a'):q[5]=jaws[i]
        if k.startswith('p'):q=p['q']
        if k.startswith('w'):q=p['wq']
        inject(k,q,p['front'],p['wrist'])
    version=solve(root,meta,read(root/'progress.json'))
    preview(root,version,meta)
    def first(v):
        path=b.verify(root,v,meta)
        b.CTX.update(profile=path,meta=meta,scales={'right_arm':arm.SCALE},mode='check')
        pol=live241.DummyPolicy(None)
        pol.enable_normalized()
        initial=quant(np.array(arm.REF['demo_initial'])-np.array([0,.4,-.7,-.4,0,0]))
        inputs=dict(state={'right_arm':initial/arm.SCALE},
                    images=dict(front=img,wrist=points[-1]['wrist']),prompt='stack the red cube on the green cube')
        cmd=pol.get_action(inputs)
        require(cmd.shape==(6,) and np.isfinite(cmd).all() and pol.impl.task=='stack','Geometry 首帧失败')
        print('Geometry 首帧已计算，模拟输出未下发',pol.impl.phase)
        b.CTX.clear()
    first(b.switch(root,'activate',meta,version['id']))
    b.switch(root,'pause',meta)
    first(b.switch(root,'rollback',meta,version['id']))
    b.switch(root,'moved',meta)
    data.update(fast=True,source=version,generation=1,samples={k:r for k,r in data['samples'].items() if k[0] in 'ja'})
    _,_,points,_,img=simulate(500,[.4,-.7,-.4,-1.6])
    for k,_ in tasks(data['levels'],True)[21:]:
        p=points[int(k[1:])-1]
        inject(k,p['q'],p['front'],p['wrist'])
    fresh=solve(root,meta,data)
    preview(root,fresh,meta)
    first(b.switch(root,'activate',meta,fresh['id']))
    for fn in (lambda:b.switch(root,'rollback',meta),lambda:b.verify(root,fresh,dict(meta,domain='measured')),
               lambda:silhouette(np.zeros_like(img)),lambda:b.scale_check({'right_arm':np.ones(6)})):
        try:fn()
        except ValueError:continue
        raise AssertionError('未拒绝异常输入')
    print('PASS | 完整手动模式离线演练，39 次静态采样、切换、回滚、顶摄移动后 12 次重标、Geometry 首帧、4 项反例。')
    print('现场优先使用 guide --quick 和顶摄重标 --top --auto-photo，详见 LIFT_SORT.md。')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='mode',required=True)
    for k in ('console','guide','sort','approve','redo','status','activate','rollback','pause','doctor','rehearse'):
        a=sub.add_parser(k)
        if k not in ('doctor','rehearse'):a.add_argument('name')
        if k in ('console','doctor'):
            a.add_argument('--project',type=Path,default=Path.home()/'2026eai_proj')
        if k=='console':
            for opt in ('right-port','front-camera','right-camera','left-camera','left-port','left-id'):
                a.add_argument('--'+opt)
            a.set_defaults(left_id='so101_lf')
        if k=='sort':
            a.add_argument('--moved',action='store_true')
            a.add_argument('--survey',choices=['paired','solo','full'])
            a.add_argument('--restart',action='store_true')
        if k in ('approve','redo'):
            a.add_argument('folder')
            a.add_argument('value')
        if k=='guide':
            a.add_argument('--quick',action='store_true',help='20 次起，遇遮挡仅补该位置顶图')
            a.add_argument('--full',action='store_true',help='快速模式未通过时再补齐 13 次关节采样')
            a.add_argument('--levels',type=float,nargs=2)
            a.add_argument('--top',action='store_true')
            a.add_argument('--auto-photo',action='store_true')
            a.add_argument('--repeat',action='store_true',help='每个位置独立触碰三次，合计多 12 次 Check')
            a.add_argument('--redo',nargs='+')
    args=p.parse_args()
    if args.mode in ('doctor','console','guide','sort','approve','redo','rehearse'):
        manifest=HERE/'manifest.json'
        if manifest.is_file():
            for filename,checksum in read(manifest).items():
                rel=Path(filename).relative_to('field_241')
                require(b.digest(HERE/rel)==checksum,'安装文件不一致，请解压到空目录 '+filename)
    if args.mode=='rehearse':
        with tempfile.TemporaryDirectory() as folder:
            rehearsal(Path(folder)/'dry')
        return
    if args.mode=='doctor':
        import policy_v2
        import scipy
        print('Python',sys.version.split()[0],'NumPy',np.__version__,'OpenCV',cv2.__version__,'SciPy',scipy.__version__)
        m=b.load_console(args.project.resolve())
        require(list(m.JOINTS)==arm.ORDER and b.digest(COURSE_URDF)==arm.REF['urdf_hash'],'请核对课程版本')
        require(not getattr(m,'GUI_IMPORT_ERROR',None),'课程 GUI 缺少依赖 '+str(getattr(m,'GUI_IMPORT_ERROR',None)))
        import ls_console, ls_policy
        require(all(hasattr(m.Controller,k) for k in ('execute','camera_samples','images','read_state','action','set_submission'))
                and all(hasattr(m.Console,k) for k in ('select_task','tick'))
                and {'stack','lift','sort'}<=set(m.TASKS),'控制台接口不同')
        print('课程入口和 Geometry 可导入。未连接设备。',m.__file__)
        print('当前控制台', '支持量程传递' if hasattr(m.PolicyFileAdapter,'set_normalized_scales') else '需要采集桥接量程')
        if not os.environ.get('DISPLAY') and os.name=='posix':print('当前终端没有图形显示，请在现场桌面打开控制台。')
        return
    require(b.re.fullmatch('[a-zA-Z0-9_-]{1,48}',args.name),'请用简短英文或数字命名本次会话')
    root=HERE/'sessions'/args.name
    if args.mode=='console':
        extra=[]
        for k in ('right_port','front_camera','right_camera','left_camera','left_port','left_id'):
            if getattr(args,k):extra.extend(['--'+k.replace('_','-'),getattr(args,k)])
        return b.console(root,args.project.resolve(),extra)
    require((root/'boot.json').exists(),'请先启动 console 同名会话')
    meta=read(root/'boot.json')
    require(meta.get('station')==arm.REF['station'] and meta.get('reference')==j.REFERENCE,'会话与本机标定不符，请开新会话')
    s=read(root/'state.json')
    if args.mode=='status':
        print('已关闭' if (root/'closed.json').exists() else '当前会话',meta['session'][:8])
        print('Stack / Lift 生效版本',s['current']['id'][:8] if s['current'] else '未启用')
        if s.get('survey'):
            print('Sort',s['survey'],'同机位复用' if s['current'] else '单臂区顶摄已失效')
            log=root/'sort-status.json'
            if log.exists():
                rec=read(log)
                if rec['token']==s['token']:print(rec['folder'],rec['checks'],'/',rec['total'],rec['hint'])
        if s['current']:preview(root,s['current'],meta)
        elif (root/'candidate.json').is_file():
            print('存在待审核候选，启用前先确认采集和机位。')
            preview(root,read(root/'candidate.json'),meta)
        last_time=0.
        if (root/'last_check.json').exists():
            last=read(root/'last_check.json')
            if s['current'] and last['version']==s['current']['id']:
                last_time=last['time']
                print('上次 Check',time.strftime('%H:%M:%S',time.localtime(last['time'])),last['error'] or last['reason'] or '通过')
                print('桌面、肩部、方块预测间距 mm',last['gap_mm'],'展开路径最小值',last['path_mm'])
                print('最近一次诊断图',root/'last_check.png')
        if (root/'last_error.json').exists():
            error=read(root/'last_error.json')
            if error['time']>last_time and (not (root/'last.json').exists() or error['time']>read(root/'last.json')['started']):
                print('最近 Check 异常',time.strftime('%H:%M:%S',time.localtime(error['time'])),error['message'])
        if (root/'progress.json').exists() and not s.get('arm_source'):
            data=read(root/'progress.json')
            seq=checklist(data)
            if data['fast']:seq=[(k,l) for k,l in seq if k[0] not in 'ja']
            todo=[(k,label) for k,label in seq if k not in data['samples']]
            print('单臂区采样进度',len(seq)-len(todo),'/',len(seq),'已采集',list(data['samples']))
            if todo:print('下一项',*todo[0])
        return
    require(meta['domain']=='measured' and not (root/'closed.json').exists(),'请重新开现场会话')
    if args.mode=='sort':
        from ls_console import sequence
        require(not args.survey or args.moved,'备用独立标定请显式使用 --moved，旧顶摄将停用')
        mode=(args.survey or 'paired') if args.moved else 'fixed'
        if not args.restart and s.get('survey')==mode and not args.moved:
            print('保留本次 Sort 进度。查看 status，需重采可加 --restart。')
            return
        b.switch(root,'sort',meta,survey=mode)
        print('旧顶摄已停用' if args.moved else '沿用顶摄，四角独立核对。若镜头动过，请先改用 --moved。')
        print('选择 Sort，核对左右臂和三路相机，按现场规定托稳。共',len(sequence(mode)),'次。')
        for i,item in enumerate(sequence(mode),1):print(i,item)
        return
    if args.mode in ('approve','redo'):
        require(b.re.fullmatch('sort-[0-9a-f]{8}',args.folder),'核对 Sort 目录名')
        with b.locked(root):
            status=read(root/'sort-status.json')
            require(status['token']==read(root/'state.json')['token'] and status['folder']==args.folder,
                    '机位或采集轮次已变化，请核对 status')
            target=root/args.folder
            require(not (target/'request.json').exists(),'已有待处理请求，先在 Sort 窗口点 Check 读取。')
            if args.mode=='approve':
                require(b.digest(target/'candidate.json')==args.value,'核对候选校验码')
            else:
                require(args.value.isdigit() and 1<=int(args.value)<=status['total'],'核对采样序号')
            atomic(target/'request.json',dict(operation=args.mode,value=args.value))
        print('请求已保存，按下一次 Check 处理。批准也可在撤离人员和参照物后由 Reset 处理。')
        return
    if args.mode=='guide':
        require(not args.auto_photo or args.top,'--auto-photo 配合 --top 使用')
        require(not s.get('arm_source') or args.top,'单臂区重标请使用 guide --top --auto-photo')
        import contextlib
        with contextlib.ExitStack() as stack:
            if os.name=='posix':
                import fcntl
                lock=stack.enter_context((root/'guide.lock').open('a'))
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:raise ValueError('已有采集引导在运行')
            while True:
                try:return guide(root,meta,args)
                except ValueError as exc:
                    current=read(root/'state.json')
                    if ((root/'closed.json').exists() or not (root/'progress.json').exists()
                            or current['current'] or current.get('arm_source') or not sys.stdin.isatty()):raise
                    print('本轮尚未通过',exc,'。已保留进度和原始采样。')
                    selected=input('输入重测编号如 p3 或 arm、jaw、top、all，快速模式可输入 full 补测，回车暂停 > ').split()
                    if not selected:return
                    args.quick=False
                    args.full=selected==['full']
                    args.redo=None if args.full else selected
                    args.top=False
                    args.levels=None
                    args.repeat=read(root/'progress.json').get('repeat',False)
    if args.mode=='pause':
        b.switch(root,'pause',meta)
        print('已停用下次 Run。正在运行时请使用控制台 Stop。')
        return
    if args.mode=='activate':require((root/'candidate.json').is_file(),'尚无通过验收的候选，请先完成 guide')
    v=read(root/'candidate.json') if args.mode=='activate' else s['previous']
    require(v,'无历史可恢复版本')
    preview(root,v,meta)
    if input('确认同机位、镜头未动，输入 APPLY > ').strip()=='APPLY':
        b.switch(root,args.mode,meta,v['id'])
        print('已切换，请重新 Check')

if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:
        print('已暂停，采集进度保留。控制台保持开启时可重跑 guide。')
    except (ValueError,RuntimeError,OSError,KeyError) as exc:
        print('未完成',exc,'，控制台会话内可重试。',file=sys.stderr)
        raise SystemExit(2)
