"""Offline 241 right arm fixed-finger survey. Only reads console log files. No device I/O."""
import argparse
import csv
import json
from pathlib import Path
import time
import numpy as np

HERE = Path(__file__).resolve().parent
REF = json.loads((HERE / "reference.json").read_bytes())
ORDER, SPANS = REF["order"], np.diff(np.array(REF["signature"])[:,1:3], axis=1).ravel()
ZERO, SCALE = np.array(REF["zero"]), np.array(REF["scale"])
HULL, JOINTS = np.array(REF["fixed_hull"]), np.array(REF["joints"])
LIMIT = np.array(REF["limits"])
TIP = HULL[HULL[:,2] < -93.]
# Corrections in degrees for q2-4 and mm added to predicted heights.
BASE = np.zeros(4)


def kinematics(q, delta=BASE):
    a = np.deg2rad(np.atleast_2d(q)[:,:5] + ZERO + np.r_[0., delta[:3], 0.])
    t = np.repeat(np.eye(4)[None], len(a), axis=0)
    for i, theta in enumerate(a.T):
        t = t @ JOINTS[i]
        x, y = t[:,:,0].copy(), t[:,:,1].copy()
        c, s = np.cos(theta)[:,None], np.sin(theta)[:,None]
        t[:,:,0], t[:,:,1] = x*c + y*s, y*c - x*s
        if i == 0:
            shoulder = t.copy()
    t[:,2,3] += delta[3] - REF['table']
    shoulder[:,2,3] += delta[3] - REF['table']
    return t, shoulder


def height(q, delta=BASE):
    t, _ = kinematics(q, delta)
    return t[:,2,3] + (t[:,2,:3] @ TIP.T).min(axis=1)


def geometry(q, delta=BASE):
    t, shoulder = kinematics(q, delta)
    d = (t[:,2,:3] @ HULL.T)
    pt = HULL[d.argmin(axis=1)]
    xy = t[:,:2,3] + (t[:,:2,:3] @ pt[:,:,None])[:,:,0]
    signed = np.rad2deg(np.arccos(np.clip(t[:,2,2],-1.,1.)))
    axis = shoulder[:,:3,0]
    direction = (axis[:,None] @ t[:,:3,:3])[:,0]
    gap = REF['edge'] - (direction @ HULL.T).max(axis=1) - (axis*(t[:,:3,3]-shoulder[:,:3,3])).sum(1)
    return dict(xy=xy, tilt=signed, floor=t[:,2,3]+d.min(1), distal=pt[:,2] < -93., gap=gap)


def jac(q):
    eps = .01 * np.eye(4)
    return np.stack([(height(q,v) - height(q,-v))/.02 for v in eps],axis=1)


def signature(path):
    cal = json.loads(path.read_text(encoding='utf-8-sig'))
    found = [[cal[j][k] for k in ('id','range_min','range_max','homing_offset','drive_mode')] for j in ORDER]
    if found != REF['signature']:
        raise ValueError('标定不匹配 241 右臂。不要混入 233 或其他标定。')


def decode(op, raw):
    if (op.get('task') != 'stack' or op.get('simulated') is not False or
            op.get('operation') not in ('check','run') or op.get('joint_order') != ORDER):
        raise ValueError('需要实机 Stack 的右臂读数，关节顺序须与 241 一致')
    side = op.get('arms',{}).get('right_arm',{})
    if side.get('calibration_id') not in (None,REF['arm']):
        raise ValueError('右臂 calibration_id 不匹配')
    x = np.asarray(raw, dtype=float)
    if x.shape != (6,) or not np.isfinite(x).all():
        raise ValueError('关节数据缺失或无效')
    if op['joint_units']=='normalized':
        x *= SCALE
    elif op['joint_units']!='degrees':
        raise ValueError('未知单位')
    index = x / np.r_[np.repeat(360./4095,5),100./SPANS[5]] + np.r_[SPANS[:5]/2,0.]
    if np.max(np.abs(index-np.round(index)))>.002 or x[5]<0 or x[5]>100:
        raise ValueError('与 241 的编码器刻度不符，检查通信与单位')
    return x


def operations(path, start=0):
    """Only complete newline-terminated records, never reuse an older operation as a new Check."""
    op = None
    with path.open('rb') as f:
        f.seek(start)
        for line in f:
            if not line.endswith(b'\n'):
                break
            if b'"operation_' not in line and b'"measured"' not in line and b'"command_sent"' not in line:
                continue
            e = json.loads(line)
            k = e['event']
            if k=='operation_started':
                op = dict(head=e, read=[], sent=0, end=None)
            elif op is not None:
                if k=='measured':
                    op['read'].append(e.get('joints',{}).get('right_arm'))
                elif k=='command_sent':
                    op['sent'] += 1
                elif k in ('operation_error','operation_finished','operation_stopped'):
                    op['end'] = e
                    yield op
                    op = None
    if op is not None:
        yield op


def check_reading(o):
    h, e = o['head'], o['end']
    if h['operation']!='check' or not e or e['operation']!='check' or e['task']!='stack':
        raise ValueError('最新操作不是完整的 Stack Check')
    if len(o['read'])!=1 or o['sent']:
        raise ValueError('需要单次 Check 的唯一读数且不能有下发动作')
    mismatch = e['event']=='operation_error' and e.get('message','').startswith('Starting pose mismatch.')
    if not mismatch and e['event']!='operation_finished':
        raise ValueError('Check 未完成或出现其他错误，检查控制台')
    return decode(h, o['read'][0]), mismatch


def fit_rows(train, test):
    """Fit only on train. Checks can veto, never tune the fitted model."""
    q = np.array([r['q'] for r in train])
    x = np.array([r['q'] for r in test])
    h = np.array([r['mm'] for r in train])
    v = np.array([r['mm'] for r in test])
    a = jac(q)
    # Each column corresponds to one degree, or one mm. A height change alone
    # cannot recover shoulder pan or establish a base-frame XY reference.
    singular = np.linalg.svd(a, compute_uv=False)
    residual = h-height(q)
    const = np.r_[0.,0.,0.,np.median(residual)]
    spread = np.ptp(q[:,1:4],axis=0)
    rich = (len(train)>=6 and len(test)>=3 and singular[-1]>.15 and
            np.min(spread)>12 and singular[0]/singular[-1]<80)
    delta = const.copy()
    kind = 'local_height'
    if rich:
        # Robust damped Gauss-Newton with gentle priors about the offline candidate.
        kind = 'joint_and_height'
        delta = BASE.copy()
        prior = np.diag([.40,.40,.40,.15])
        for _ in range(10):
            err = height(q,delta)-h
            w = (1+(err/.8)**2)**(-.25)
            d = np.stack([(height(q,delta+j)-height(q,delta-j))/.02
                          for j in .01*np.eye(4)],axis=1)
            step = np.linalg.lstsq(np.vstack([d*w[:,None],prior]),
                                  -np.r_[err*w,prior@delta],rcond=None)[0]
            delta += step
            if np.linalg.norm(step)<1e-5:
                break
    before = height(x)-v
    after = height(x,delta)-v
    train_err = height(q,delta)-h
    old = np.abs(before)
    new = np.abs(after)
    reasons = []
    if np.ptp(q[:,1:4],axis=0).max()<12:
        reasons.append('姿态过于相似')
    if np.max(np.abs(delta[:3]))>2 or abs(delta[3])>5:
        reasons.append('候选改动过大')
    if abs(train_err).max()>1.5:
        reasons.append('拟合点高度残差超过 1.5 mm')
    if new.max()>1.5 or np.any(new>old+.5):
        reasons.append('留出点超差或退化')
    if old.mean()-new.mean()<.5:
        reasons.append('留出平均绝对误差改善不足 0.5 mm')
    if kind=='local_height' and abs(delta[3])<.8:
        reasons.append('局部修正小于 0.8 mm，可能处于测量噪声范围内')
    allq = np.vstack([q,x])
    geom = geometry(allq,delta)
    if len(train)==3 and geom['tilt'].max()>16.:
        reasons.append('快速方案仅对接近竖直的局部姿态评估')
    if not np.all(geom['distal']) or geom['tilt'].max()>45:
        reasons.append('最低点可能不在固定指尖')
    if kind=='local_height' and np.max(np.abs(jac(x)[:,:3]-a[:,:3].mean(0)),axis=0).max()>2.:
        reasons.append('验证姿态超出局部高度修正适用范围')
    if kind=='local_height' and len(train)>=6:
        reasons.append('姿态不足以分离肩肘腕和桌面误差，勿把大范围残差混成一个局部偏置')
    model = allq[:,:5]+ZERO+np.r_[0.,delta[:3],0.]
    if np.any((model<LIMIT[:,0]) | (model>LIMIT[:,1])):
        reasons.append('计算角度超出 URDF 限位')
    if (geom['gap']<=0).any():
        reasons.append('肩部与夹爪分离未确认')
    result = dict(mode=kind, status='retain_baseline' if reasons else 'review_candidate',
                  valid_for_hardware=False, n_fit=len(train),n_check=len(test),reasons=reasons,
                  sensitivity_singular_values=singular.tolist(),q234_span_deg=spread.tolist(),
                  delta_q234_deg=delta[:3].tolist(),delta_height_mm=float(delta[3]),
                  fit_residual_mm=train_err.tolist(),check_before_mm=before.tolist(),
                  check_after_mm=after.tolist(),check_mae_mm=[float(old.mean()),float(new.mean())],
                  check_max_mm=[float(old.max()),float(new.max())])
    if kind=='joint_and_height':
        result['candidate_joint_zero_deg']=(-(ZERO+np.r_[0.,delta[:3],0.])).tolist()
        result['candidate_table_z_mm']=float(REF['table']-delta[3])
    return result


def logpath(p):
    if p.is_dir():
        candidates = list(p.glob("console-*.jsonl"))
        if not candidates:
            raise ValueError("没有 console-*.jsonl，请指定当前控制台实际日志")
        p = max(candidates, key=lambda a: a.stat().st_mtime_ns)
    if not p.is_file():
        raise ValueError("找不到控制台日志")
    print("日志",p.resolve())
    return p


def active_cal(path):
    if path is None:
        # Prefer a unique standard path only. Ambiguity must be resolved by the operator.
        choices=[Path.home()/'.cache/huggingface/lerobot/calibration/robots/so_follower/so101_rf.json',
                 Path.home()/'2026eai_proj/calibration/so101_rf.json']
        found={p.resolve() for p in choices if p.is_file()}
        if len(found)!=1:
            raise ValueError('请用 --cal 指向本机当前右臂实际使用的 so101_rf.json')
        path=found.pop()
    signature(path)
    print('标定签名符合 241，请核对当前右臂使用的确实是',path.resolve())


def unique_pose(a, rows):
    # Reject repeated poses even if only the yaw or jaw opening changed.
    return all(np.max(np.abs(np.asarray(row["q"])[1:4]-a[1:4]))>=5. for row in rows)


def survey(path, dest, extended, block=None):
    n,m=(6,3) if extended else (3,2)
    rows=[]
    print("仅限 241 右臂、经允许的静态采集。只读日志，不点 Run。")
    print("每个姿态只点一次 Check。记录固定指尖最低点的实测离桌高度，单位 mm。")
    print("仅从现在开始读新 Check。换控制台或换标定须重新采集。")
    start = path.stat().st_size
    identity = path.stat().st_ino
    with dest.open("x",encoding="utf8") as f:
        while len(rows)<n+m:
            role="fit" if len(rows)<n else "check"
            print(f"[{len(rows)+1}/{n+m}] {role} 等待新 Check …",flush=True)
            while True:
                size = path.stat().st_size
                if size < start or path.stat().st_ino!=identity:
                    raise ValueError("控制台日志已替换，重新开始")
                batch=list(operations(path,start)) if size>start else []
                if batch and batch[-1]['end'] is not None:
                    break
                time.sleep(.2)
            start=size
            try:
                if len(batch)!=1:
                    raise ValueError("一次只采一个 Check，重新采当前姿态")
                o=batch[0]
                q,mis=check_reading(o)
                if time.time()-o['end']['time']>120:
                    raise ValueError("已过期，重新采当前姿态")
                if not unique_pose(q,rows):
                    raise ValueError("肩、肘、腕俯仰与已有点过近，换姿态或改变距离")
                g=geometry(q)
                if g["tilt"][0]>45. or not g["distal"][0]:
                    raise ValueError("腕部倾斜太大，确认固定指尖为最低点")
                if not extended and g['tilt'][0]>16.:
                    raise ValueError("快速方案需接近竖直的固定夹指，换一个更接近抓取的姿态")
                print("关节 2–4", np.round(q[1:4],2), "°", "起姿不符，仅读取测量值" if mis else "")
                if not o['head'].get('arms',{}).get('right_arm',{}).get('calibration_id'):
                    print("旧日志未报标定 ID，须另行确认此窗口在 241 使用 so101_rf。")
                if block is None:
                    raw=input("输入已独立确认的固定指尖离桌 mm，直接回车丢弃该点 > ").strip()
                else:
                    raw=str(block) if input(f"确认固定指尖接触 {block:g} mm 顶面？输入 y 确认，回车丢弃 > ").strip().lower()=="y" else ""
                if not raw:
                    continue
                h=float(raw)
                if not 0<=h<=160:
                    raise ValueError("高度应为 0–160 mm")
                row=dict(role=role,q=q.tolist(),mm=h,source=path.name,
                         timestamp=o['head']['time'],mismatch=mis,station="241",
                         units=o['head']['joint_units'],raw=o['read'][0])
                rows.append(row)
                f.write(json.dumps(row,ensure_ascii=False)+"\n")
                f.flush()
                print("已存",len(rows),"个姿态")
                if len(rows)==n:
                    print("拟合点已固定。请另选两个或三个未用位置，覆盖实际抓取与放置区域。")
            except (ValueError,KeyError,TypeError) as err:
                print("跳过本次",err)
    return rows


def analyze(rows):
    train=[s for s in rows if s["role"]=="fit"]
    test=[s for s in rows if s["role"]=="check"]
    if (len(train),len(test)) not in ((3,2),(6,3)) or rows!=train+test:
        raise ValueError("需按顺序采满 3+2 或 6+3 个不同姿态，保留原始文件")
    if len({s['source'] for s in rows})!=1 or len({s['timestamp'] for s in rows})!=len(rows):
        raise ValueError("日志来源不唯一或存在复用数据")
    for i,s in enumerate(rows):
        q=np.array(s['q'])
        if (s['station']!='241' or q.shape!=(6,) or not np.isfinite(q).all() or
                not 0<=s['mm']<=160 or not unique_pose(q,rows[:i])):
            raise ValueError("输入质量不符，检查第 %d 行"%(i+1))
        expected=decode(dict(task='stack',simulated=False,operation='check',joint_order=ORDER,
                             joint_units=s['units']),s['raw'])
        if not np.allclose(expected,q,atol=1e-6,rtol=0.):
            raise ValueError("关节读数与原始记录不符")
    return fit_rows(train,test)


def present(rows, dest):
    result=analyze(rows)
    with dest.open("x",encoding="utf8") as f:
        json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    print("模式",result['mode'],"验证点平均绝对误差 mm 原→新",np.round(result['check_mae_mm'],3))
    print("验证点最差绝对误差 mm 原→新",np.round(result['check_max_mm'],3))
    if result['reasons']:
        print("保留基线。","，".join(result['reasons']))
    else:
        print("仅建议复核，高度预测修正 mm", round(result["delta_height_mm"],3))
        if result["mode"]=="joint_and_height":
            print("候选模型第 2–4 轴加性修正 °",np.round(result["delta_q234_deg"],3))
    print("结果",dest,"。未修改策略、标定或任何设备。")


def audit(path):
    ops=list(operations(path))
    if not ops:
        raise ValueError("无操作记录")
    o=ops[-1]
    h=o['head']
    if not o["end"]:
        raise ValueError("最新操作未结束，请稍后再读")
    if not o['read']:
        raise ValueError("最新操作没有右臂实际读数，不回退到旧操作")
    q=np.stack([decode(h,v) for v in o['read']])
    t=np.concatenate([geometry(block)['floor'] for block in np.array_split(q,1+len(q)//128)])
    g=geometry(q[:1])
    print("最新操作",h['operation'],"时间",time.ctime(h['time']),"结束状态",o["end"]["event"])
    if o["end"].get("message"):
        print("控制台",o["end"]["message"][:180])
    print("测量数",len(q),"已记录下发次数",o["sent"])
    print("实际首帧 [前五轴度, 夹爪百分比]",np.round(q[0],2))
    if not h.get('arms',{}).get('right_arm',{}).get('calibration_id'):
        print("日志中缺少标定 ID，需人工核实 241 的 so101_rf。")
    print("肩抬升读数低于 -100° 的样本",int((q[:,1]<-100).sum()))
    print("模型首帧肩部轴向间隙 mm",round(float(g["gap"][0]),2))
    print("模型固定夹指最低离桌 mm",round(float(t.min()),2))
    print("仅为当前模型预测，不能判断真实接触。未提供独立高度，不更新零位。")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=("survey","audit","fit"))
    ap.add_argument("input",type=Path,help="active console log file/directory or saved survey jsonl")
    ap.add_argument("--cal",type=Path,help="active so101_rf.json on 241, auto-detect if unique at default locations")
    ap.add_argument("--extended",action="store_true",help="6+3 survey, instead of 3+2")
    ap.add_argument("--block-mm",type=float,help="independently confirmed flat block height in mm, confirm each pose with y")
    ap.add_argument("--out",type=Path,help="new output path, will not overwrite")
    args=ap.parse_args()
    if args.mode=="fit":
        rows=[json.loads(s) for s in args.input.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
        present(rows,args.out or args.input.with_suffix(".refit.json"))
        return
    active_cal(args.cal)
    p=logpath(args.input)
    if args.mode=="audit":
        audit(p)
    else:
        dest=args.out or Path(time.strftime('survey241-%Y%m%d-%H%M%S.jsonl'))
        if dest.suffix!='.jsonl' or dest.name.startswith('console-'):
            raise ValueError('请给采集文件单独命名，使用 .jsonl 后缀，不以 console- 开头')
        if dest.with_suffix('.result.json').exists():
            raise ValueError('同名结果已存在，请换 --out')
        print("采样文件",dest)
        if args.block_mm is not None and not 0<args.block_mm<=160:
            raise ValueError('核对参照物实际高度')
        rows=survey(p,dest,args.extended,args.block_mm)
        present(rows,dest.with_suffix(".result.json"))


if __name__=="__main__":
    try:
        main()
    except (OSError,ValueError,KeyError,TypeError,IndexError,EOFError,KeyboardInterrupt) as exc:
        print("未生成新候选，原有结果保留。",exc)
        raise SystemExit(1)
