"""Passive SO-101 calibration from height and repeated flat-surface contacts (241)."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
import quick241 as arm

HERE = Path(__file__).resolve().parent
REFERENCE = hashlib.sha256((HERE/"reference.json").read_bytes()).hexdigest()
ZERO = np.zeros(4)
AXES = {"height": [0,1,2,3], "point": [0,1,2], "joint": [0,1,2,3]}
SCALES = np.array([.45,.8])  # design noise in mm, not a sensor specification
BOUND = np.array([2.,2.,2.,5.])
JAW_SLOPE=arm.SPANS[5]*360./4095/100
JAW_ZERO=arm.REF['jaw_zero_pct']
SCHEMA = "contact241-v1"
with np.load(HERE/'jaw241.npz',allow_pickle=False) as aux:
    JAW=aux["jaw"].astype(float)
    MOUNT=aux["mount"]


def moving_floor(q,d=ZERO):
    q=np.atleast_2d(q)
    t=arm.kinematics(q,d)[0]@MOUNT
    theta=np.deg2rad((q[:,5]-JAW_ZERO)*JAW_SLOPE)
    v=t[:,2,:3].copy()
    v[:,0]=t[:,2,0]*np.cos(theta)+t[:,2,1]*np.sin(theta)
    v[:,1]=t[:,2,1]*np.cos(theta)-t[:,2,0]*np.sin(theta)
    return t[:,2,3]+(v@JAW.T).min(1)


def contact(q, d=ZERO):
    """True support height, smooth XY centroid near the low edge of the rounded finger."""
    t = arm.kinematics(q,d)[0]
    dots = t[:,2,:3] @ arm.TIP.T
    low = dots.min(axis=1)
    w = np.exp((low[:,None]-dots)/.012)
    local = (w @ arm.TIP) / w.sum(axis=1)[:,None]
    world = t[:,:3,3]+(t[:,:3,:3] @ local[:,:,None])[:,:,0]
    world[:,2] = t[:,2,3]+low
    return world


class Samples:
    def __init__(self,rows):
        def take(method, role):
            return [r for r in rows if r["kind"]==method and r["role"]==role]
        def q(rs):
            return np.array([r['q'] for r in rs],float).reshape(-1,6)
        h, v = take("height","fit"), take("height","check")
        self.h, self.v = q(h),q(v)
        self.p, self.w = [np.vstack([q(take(k,r)) for k in ('near','far')]) for r in ('fit','check')]
        self.y, self.z = [np.array([r["mm"] for r in group]) for group in (h,v)]
        self.train = np.vstack([self.h,self.p])
        self.allq = np.vstack([self.train,self.v,self.w])

    def err(self, d, method):
        a=[]
        if method!="point":
            a.append((arm.height(self.h,d)-self.y)/SCALES[0])
        if method!="height":
            xyz=contact(self.p,d).reshape(2,3,3)
            centers=xyz.mean(axis=1,keepdims=True)
            # A repeatability-only fit knows the two marks are coplanar.
            # The joint fit additionally knows they are on the bare table.
            centers[:,:,2]=xyz[:,:,2].mean() if method=="point" else 0.
            a.append(((xyz-centers)/SCALES[1]).ravel())
        return np.concatenate(a)

    def jac(self,d,method):
        eps=.02*np.eye(4)[AXES[method]]
        return np.column_stack([(self.err(d+e,method)-self.err(d-e,method))/.04 for e in eps])

    def evaluate(self,d):
        out={}
        if len(self.h):
            out["height_train"]=abs(arm.height(self.h,d)-self.y)
            out["height_check"]=abs(arm.height(self.v,d)-self.z)
        if len(self.p):
            xyz=contact(self.p,d).reshape(2,3,3)
            anchor=xyz.mean(axis=1)
            anchor[:,2]=xyz[:,:,2].mean()
            out["point_train"]=np.linalg.norm(xyz-anchor[:,None],axis=2).ravel()
            out["point_check"]=np.linalg.norm(contact(self.w,d)-anchor,axis=1)
            out["table_check"]=arm.height(self.w,d)
            out["table_train"]=arm.height(self.p,d)
        return out


def solve(s,method):
    # Priors stabilize the fit but do not enter the observability check.
    keep=AXES[method]
    d=ZERO.copy()
    prior=np.diag(1/np.array([1.,1.,1.,2.5])[keep])
    def cost(x):
        e=s.err(x,method)
        return np.sum(2*(np.sqrt(1+e*e)-1))+np.sum((prior@x[keep])**2)
    for _ in range(14):
        err=s.err(d,method)
        w=(1+err**2)**(-.25)
        j=s.jac(d,method)
        step=np.linalg.lstsq(np.vstack([j*w[:,None],prior]),
                             -np.r_[w*err,prior@d[keep]],rcond=None)[0]
        if np.linalg.norm(step)<1e-5:
            break
        before=cost(d)
        for rate in (1.,.5,.25,.125,.0625):
            trial=d.copy()
            trial[keep]=np.clip(d[keep]+rate*step,-BOUND[keep],BOUND[keep])
            if cost(trial)<before-1e-10:
                d=trial
                break
        else:
            break
    j=s.jac(d,method)
    sing=np.linalg.svd(j,compute_uv=False)
    rank=int(np.sum(sing>.18))
    cond=float(sing[0]/max(sing[-1],1e-10))
    sens=np.sqrt(np.diag(np.linalg.pinv(j.T@j, rcond=1e-10))) if rank==len(keep) else None
    return d,dict(active=[["q2_deg","q3_deg","q4_deg","height_mm"][k] for k in keep],
                  singular=sing,rank=rank,condition=cond,linear_noise_scale=sens)


def marks(q,d):
    g=arm.geometry(q,d)
    angles=q[:,:5]+arm.ZERO+np.r_[0.,d[:3],0.]
    mask=((angles<arm.LIMIT[:,0]) | (angles>arm.LIMIT[:,1])).any(axis=1)
    return g,mask


def reset_comparison(d):
    p=HERE/'reset_reference.json'
    if not p.is_file():
        return {"state":"unavailable"}
    q=np.array(json.loads(p.read_bytes())['degrees'])
    a,va=marks(q,ZERO)
    b,vb=marks(q,d)
    def count(key,cut):
        x,y=a[key]<cut,b[key]<cut
        return {"before":int(x.sum()),"after":int(y.sum()),"new":int((y&~x).sum())}
    a['two_fingers']=np.minimum(a['floor'],moving_floor(q))
    b['two_fingers']=np.minimum(b['floor'],moving_floor(q,d))
    return dict(state="simulation_only",n=len(q),shoulder_under_0_8=count("gap",.8),
                either_below_5=count("two_fingers",5.),
                shoulder_nonpositive=count("gap",1.e-12),fixed_below_5=count("floor",5.),
                urdf_outside=dict(before=int(va.sum()),after=int(vb.sum()),new=int((vb&~va).sum())))


def fit_with_reset(s,raw,method='joint'):
    """Fit training contacts in the valid region of all historical reset checks.

    The old model is feasible by construction. For old marginal poses, forbid
    degradation of positive separation. Do not use held-out contacts to decide.
    """
    from scipy.optimize import minimize
    p=HERE/'reset_reference.json'
    q=np.array(json.loads(p.read_bytes())['degrees'])
    old,mask=marks(q,ZERO)
    threshold=np.minimum(old['gap'],.81)
    floor=np.minimum(np.minimum(old['floor'],moving_floor(q)),5.01)
    shift=q[~mask,1:4]+arm.ZERO[1:4]
    low=np.maximum(-BOUND[:3],arm.LIMIT[1:4,0]-shift.min(0))
    high=np.minimum(BOUND[:3],arm.LIMIT[1:4,1]-shift.max(0))
    def safety(x):
        cur=arm.geometry(q,x)
        return np.r_[cur['gap']-threshold,np.minimum(cur['floor'],moving_floor(q,x))-floor]
    weight=np.array([1.,1.,1.,2.5])
    def energy(x):
        v=s.err(x,method)
        return np.sum(2*(np.sqrt(1+v*v)-1))+np.sum((x/weight)**2)
    best=minimize(energy,ZERO.copy(),method='SLSQP',bounds=[*zip(low,high),(-BOUND[3],BOUND[3])],
                  constraints=dict(type='ineq',fun=safety),options={'ftol':1.e-7,'maxiter':40})
    if not best.success or not np.isfinite(best.x).all() or safety(best.x).min() < -.00001:return None
    # An active constraint may disagree with the contact measurements.
    # Reject large departures from the unconstrained action-space fit.
    if max(abs(best.x[:3]-raw['d'][:3]))>.75 or abs(best.x[3]-raw['d'][3])>1.5:return None
    err=s.err(best.x,method)
    if np.mean(err**2)>2.25:return None
    sig=np.linalg.svd(s.jac(best.x,method),compute_uv=False)
    info=dict(raw['info'],singular=sig,rank=int(np.sum(sig>.18)),
              condition=float(sig[0]/max(sig[-1],1.e-10)),constrained=True,
              training_cost=float(best.fun),minimum_slack_mm=float(safety(best.x).min()))
    info.pop('linear_noise_scale',None)
    return best.x,info

def inspect_model(s,method,prior,fixed=False,solution=None):
    if solution is not None:
        d,info=solution
    elif fixed:
        # Retain the archived arm whenever a new zero model conflicts with reset.
        # Use only training heights from both methods, with equal weight per method.
        d=ZERO.copy()
        d[3]=.5*(np.median(s.y-arm.height(s.h))-np.median(arm.height(s.p)))
        info=dict(active=["height_mm"],rank=1)
    else:
        d,info=solve(s,method)
    new=s.evaluate(d)
    own=["height","point"] if method=="joint" else [method]
    why=[]
    if not fixed and (info["rank"]!=len(AXES[method]) or info["condition"]>100):
        why.append("姿态信息不足，需增加肩肘组合与俯仰差异")
    if (np.abs(d)>=BOUND-.001).any():
        why.append("修正碰到搜索边界")
    if method!="point":
        if np.ptp(s.y)<25 or len(np.unique(np.round(s.y,1)))<2:
            why.append("高度跨度不足")
        if min(np.ptp(s.h[:,1:4],axis=0))<12.:
            why.append("高度组肩肘腕变化不足")
    if method!="height":
        if np.ptp(s.p[:,1:4].sum(axis=1).reshape(2,3),axis=1).min()<25:
            why.append("同点组腕部俯仰跨度不足")
        xy=contact(s.p).reshape(2,3,3)[:,:,:2].mean(axis=1)
        radius=np.linalg.norm(xy-arm.JOINTS[0,:2,3],axis=1)
        if radius[1]-radius[0]<45.:
            why.append("近远点的伸展距离差不足 45 mm，或顺序颠倒")
        if prior["point_train"].max()>12:
            why.append("同点标记可能移动或找错")
    g,mask=marks(s.allq,d)
    if (moving_floor(s.allq,d)<g['floor']+1.).any():
        why.append("活动指可能影响固定指接触，请检查实际接触的是哪根手指")
    if mask.any() or (g['gap']<=0).any() or not g['distal'].all() or max(g['tilt'])>45:
        why.append("姿态超出模型范围、最低点异常或肩部间隙未确认")
    gains=[]
    for k in own:
        a,b=prior[k+"_check"],new[k+"_check"]
        gains.append(float((a-b).mean()))
        limit=1.5 if k=="height" else 2.
        if max(new[k+"_train"])>limit or max(b)>limit:
            why.append(("高度" if k=="height" else "同点")+"拟合或验证超差")
        elif max(b-a)>.5:
            why.append(("高度" if k=="height" else "同点")+"相对退化，需独立复核")
    if min(gains)<-.15 or max(gains)<.4:
        why.append("验证改善不足或另一组退化")
    return dict(d=d,info=info,errors_mm=new,reasons=why)


def evaluate(rows, historical=True, constrained=False, *, field=False):
    s=Samples(rows)
    old=s.evaluate(ZERO)
    methods=[m for m,v in (("height",s.h),("point",s.p)) if len(v)]
    both=len(methods)==2
    if both:
        methods.append("joint")
    fits={m:inspect_model(s,m,old) for m in methods}
    main=methods[-1]
    best=fits[main]
    d=best['d']
    checks=reset_comparison(d) if historical else dict(state="skipped")
    raw_checks=checks
    def risk(summary):
        return summary['state']=='simulation_only' and any(summary[k]["new"] for k in
                    ("urdf_outside","shoulder_nonpositive","either_below_5","shoulder_under_0_8"))
    selected=main
    if not field and constrained and main in ('height','joint') and risk(checks):
        trial=fit_with_reset(s,best,main)
        if trial is not None:
            trial_reset=reset_comparison(trial[0])
            if not risk(trial_reset):
                selected=main+'_constrained'
                best=fits[selected]=inspect_model(s,main,old,solution=trial)
                d=best['d']
                checks=trial_reset
    if not field and both and risk(checks):
        # Decide the model family solely from the historical reset replay.
        # No validation sample is used to switch between families.
        best=fits['height_only']=inspect_model(s,main,old,fixed=True)
        selected='height_only'
        d=best['d']
        checks=reset_comparison(d)
    issues=best["reasons"].copy()
    comparison={}
    if both:
        # The two separate fits constitute cross-predictions, never inputs to joint selection.
        h,p=fits["height"],fits["point"]
        diff=abs(h['d'][:3]-p['d'][:3])
        comparison['q234_disagreement_deg']=diff
        comparison['height_fit_point_check_mm']=h['errors_mm']['point_check']
        # Point fit has no height origin. Align just this constant on the
        # training heights, never the check heights, before cross-prediction.
        shifted=p['d'].copy()
        shifted[3]=np.median(s.y-arm.height(s.h,shifted))
        comparison['point_fit_height_check_mm']=abs(arm.height(s.v,shifted)-s.z)
        comparison['point_fit_training_height_alignment_mm']=float(shifted[3])
        hcheck=h['errors_mm']['table_check']
        comparison["height_fit_bare_table_mm"]=hcheck
        # A wrong block stack height can bias both training and validation
        # heights. Bare-table contacts provide a separate height reference.
        cross=np.r_[h['errors_mm']['table_train'],hcheck]
        comparison["bare_table_median_mm"]=float(np.median(cross))
        if abs(np.median(cross))>.8 or abs(hcheck.mean())>1. or max(abs(hcheck))>1.6:
            issues.append("高度单独拟合与裸桌留出点不一致，请核实接触和参照高度")
        if abs(best["errors_mm"]["table_check"]).max()>1.5:
            issues.append("联合拟合未通过独立桌面检查")
        for m in ("height","point"):
            if any(reason in fits[m]["reasons"] for reason in
                   ("修正碰到搜索边界","同点标记可能移动或找错")):
                issues.append("分组拟合异常，复测后再比较")
        if max(diff)>1.5 and all(fits[m]['info']['condition']<100 for m in ('height','point')):
            issues.append("两组独立拟合对肩肘腕修正的分歧超过 1.5°")
        if p["info"]["rank"]<3 or p["info"]["condition"]>100:
            issues.append("同点组有效信息不足，调整近远点距离或腕部方向")
        if selected in ("joint","joint_constrained") and h["info"]["rank"]<4:
            issues.append("高度组不能独立区分四项修正")
    warnings=[]
    if field:
        if checks['state']!='simulation_only':
            warnings.append('无本机历史起姿对照')
        elif risk(checks):
            warnings.append('历史起姿出现新增间隙或限位风险')
    elif historical:
        if checks["state"]!='simulation_only':
            issues.append("缺少历史起姿对照")
        elif risk(checks):
            issues.append("历史复位姿态出现新的模型限位或间隙风险")
    else:
        issues.append("缺少历史复位姿态复核")
    try_review=not issues
    return dict(version=SCHEMA,station="241",valid_for_hardware=False,reference=REFERENCE,
                n=len(rows),mode=main,baseline_mm=old,fits=fits,comparison=comparison,
                selected=selected,reset=checks,raw_reset=raw_checks,reasons=issues,warnings=warnings,
                status=("review_candidate" if both else "single_method_only") if try_review else "retain_baseline",
                candidate=dict(joint_zero_deg=-(arm.ZERO+np.r_[0.,d[:3],0.]),
                               table_z_mm=arm.REF['table']-d[3]) if try_review and both else None)


def encode(obj):
    if isinstance(obj,np.ndarray):
        return obj.tolist()
    if isinstance(obj,np.generic):
        return obj.item()
    raise TypeError(str(type(obj)))


def write(path,data):
    body=json.dumps(data,default=encode,ensure_ascii=False,indent=2,allow_nan=False)
    with path.open("x",encoding="utf8") as file:
        file.write(body+"\n")


HEIGHT_PROMPTS=[
    (0,"fit","近处，指尖略朝向基座"),
    (0,"fit","远处，指尖朝外"),
    (0,"check","中间距离，接近竖直，换一个位置"),
    (1,"fit","较近处，俯仰与第一点不同"),
    (1,"fit","较远处，指尖略朝向基座"),
    (1,"check","实际抓取区附近，接近竖直，换一个位置"),
    (2,"fit","较远处，指尖朝外"),
    (2,"fit","较近处，换一个俯仰角"),
    (2,"check","放置区附近，换一个位置")]
POINT_PROMPTS=[("fit","指尖朝外，保持该标记不动"),("fit","减少向外倾斜"),
               ("fit","换到另一侧，向基座方向倾斜"),("check","换一个未用过的倾角复测")]
LABEL={"height":"多高度","near":"同点·近","far":"同点·远"}
METHOD={"height":"多高度","point":"同点","joint":"联合","height_only":"冻结零位，仅估高度"}


def plan(mode,levels):
    seq=[]
    if mode in ("joint","height"):
        for i,role,text in HEIGHT_PROMPTS:
            seq.append((dict(kind="height",role=role,mm=levels[i]),text))
    if mode in ("joint","point"):
        for k in ("near","far"):
            for role,text in POINT_PROMPTS:
                seq.append((dict(kind=k,role=role,mm=0.),text))
    return seq


def check_levels(values):
    v=np.array(values,float)
    if (v.shape!=(3,) or not np.isfinite(v).all() or v[0]!=0 or v[1]<10.
            or v[2]-v[1]<10. or not 25.<=v[2]<=100.):
        raise ValueError("需要裸桌 0 和两个实测高度，组间至少相差 10 mm，总跨度 25–100 mm")
    return v.tolist()


def pose_quality(q,kind,previous):
    g,mask=marks(q[None],ZERO)
    if mask.any() or g["gap"][0]<=0 or not g["distal"][0] or g["tilt"][0]>45:
        raise ValueError("该姿态模型限位、肩部间距或固定指尖投影异常，换姿态")
    if not -10 <= (q[5]-JAW_ZERO)*JAW_SLOPE <= 100:
        raise ValueError("夹爪开度超出模型范围")
    if moving_floor(q)[0]-g["floor"][0]<1.:
        raise ValueError("活动指可能更低，核对开度和倾角，让固定指独自接触")
    group=[r for r in previous if r['kind']==kind]
    if not arm.unique_pose(q,group):
        raise ValueError("已采相似姿态，请改变肩肘或俯仰，单独改变基座旋转无效")
    if kind!="height" and group:
        t=q[1:4].sum()
        if any(abs(t-sum(r["q"][1:4]))<4. for r in group):
            raise ValueError("同点姿态角度过近，换一个俯仰角")
        if len(group)==2 and np.ptp([t]+[sum(r["q"][1:4]) for r in group])<25.:
            raise ValueError("同点三次俯仰合计跨度需达到 25°，请换方向")
    if kind=="far" and not group:
        near=[r["q"] for r in previous if r["kind"]=="near" and r["role"]=="fit"]
        dist=np.linalg.norm(contact(np.vstack([near,q]))[:,:2]-arm.JOINTS[0,:2,3],axis=1)
        if dist[-1]-np.mean(dist[:-1])<45:
            raise ValueError("远点需比近点离基座更远，建议相距约一掌")
    return float(g['tilt'][0])


def accepted(o,meta,rows,index):
    q,mismatch=arm.check_reading(o)
    h=o['head']
    if not np.isfinite(h['time']) or (rows and h['time']<=rows[-1]['timestamp']):
        raise ValueError("测量时间重复或次序错误")
    if abs(time.time()-o["end"]["time"])>120 or not h['time']<=o["end"]["time"]:
        raise ValueError("非当前操作，请重新 Check")
    spec=plan(meta["mode"],meta["levels"])[index][0]
    tilt=pose_quality(q,spec["kind"],rows)
    return dict(**spec,index=index,timestamp=h["time"],session=meta["session"],
                op=h["operation"],task=h['task'],simulated=h['simulated'],
                cal_id=h.get("arms",{}).get("right_arm",{}).get("calibration_id"),
                units=h["joint_units"],raw=o["read"][0],q=q.tolist(),mismatch=mismatch,
                tilt_deg=tilt)


def load_session(path):
    lines=path.read_text(encoding="utf-8-sig").splitlines()
    if not lines:
        raise ValueError("采集文件为空")
    meta,*rows=[json.loads(line) for line in lines]
    if (meta.get("schema")!=SCHEMA or meta["reference"]!=REFERENCE or
            meta["mode"] not in ("joint","point","height") or meta['station']!="241" or
            not meta["session"] or not meta["source"]):
        raise ValueError("标定版本、设备或会话不匹配")
    seq=plan(meta["mode"],check_levels(meta["levels"]))
    if len(rows)>len(seq):
        raise ValueError("超出本轮所需采样数")
    for i,r in enumerate(rows):
        expected=seq[i][0]
        spec=dict(task=r["task"],operation=r["op"],simulated=r["simulated"],
                  joint_units=r["units"],joint_order=arm.ORDER,
                  arms={"right_arm":{"calibration_id":r["cal_id"]}})
        q=arm.decode(spec,r["raw"])
        if (r['session']!=meta['session'] or r["index"]!=i or r['op']!='check' or
                not np.isfinite(r["timestamp"]) or (i and r["timestamp"]<=rows[i-1]["timestamp"]) or
                any(r[k]!=v for k,v in expected.items()) or np.shape(r["q"])!=(6,) or
                not np.allclose(q,r["q"],atol=1.e-6,rtol=0.)):
            raise ValueError(f"样本 {i+1} 的来源、顺序、单位或分组不符")
        pose_quality(q,r['kind'],rows[:i])
    return meta,rows,seq


def summary(result):
    print("以下为留出误差，单位 mm。各版本使用相同留出点。")
    fits=result["fits"]
    for name,x in [("原模型",result["baseline_mm"])]+[(METHOD[m],v["errors_mm"]) for m,v in fits.items()]:
        parts=[name]
        for key,label in (("height_check","高度"),("point_check","同点三维")):
            if key in x:
                a=np.asarray(x[key])
                parts.append(f"{label}平均 {a.mean():.2f}，最差 {a.max():.2f}")
        print(" | ".join(parts))
    for m,v in fits.items():
        if m=="height_only":continue
        print(METHOD[m],"可辨识秩",v["info"]["rank"],"/",len(AXES[m]),
              "，肩肘腕候选增量 °",np.round(v['d'][:3],3))
    if result['selected']=="height_only":
        print("原联合解与历史起姿冲突，已固定肩肘腕，仅复核高度。")
    best=fits[result["selected"]]["errors_mm"]
    if "height_check" in best:
        print("三个高度的独立误差 mm（低到高）",np.round(best["height_check"],2))
    if "point_check" in best:
        print("近、远标记的三维重复误差 mm",np.round(best["point_check"],2))
    if result['mode']=='joint':
        print("两种单独拟合的肩肘腕增量差 °",np.round(result["comparison"]["q234_disagreement_deg"],2))
        print("高度组预测裸桌接触的偏差中位数 mm",round(result["comparison"]["bare_table_median_mm"],2))
        hist=result['raw_reset']
        if hist['state']=='simulation_only':
            print("联合解回放新增的模型风险数，肩部不足 0.8 mm / 指尖不足 5 mm / 超限",
                  *(hist[k]["new"] for k in ("shoulder_under_0_8","either_below_5","urdf_outside")))
    outcome={"retain_baseline":"保留原模型","single_method_only":"单方法诊断，未生成联合参数",
             "review_candidate":"获得离线复核候选，未启用到实机"}
    print(outcome[result['status']],"。".join(result["reasons"]))
    if result['candidate']:
        print("候选 Geometry joint_zero_deg",np.round(result["candidate"]["joint_zero_deg"],4),
              "table_z_mm",round(float(result['candidate']['table_z_mm']),3))


def profile(base,result):
    if result["status"]!="review_candidate" or not result["candidate"]:
        raise ValueError("没有通过联合检查的候选")
    cfg=json.loads(base.read_text(encoding="utf-8-sig"))
    opt=cfg["stack_station"]
    spec=cfg["arms"]["right"]
    if (cfg["station"]!="241" or opt["station"]!="241" or opt["view"]!="raw" or
            cfg.get("tasks")!=["stack"] or cfg["calibration_ids"]["right_arm"]!=arm.REF["arm"] or
            list(cfg["encoder_spans"]["right"])!=list(arm.SPANS[:5]) or spec["joint_sign"]!=[1]*5 or
            not np.allclose(spec["joint_zero_deg"],-arm.ZERO,atol=.0001,rtol=0) or
            not np.isclose(opt["table_z_mm"],arm.REF["table"],atol=.0001,rtol=0)):
        raise ValueError("需同一套 241 基线，不能叠加到已修正或其他机台的配置")
    path=(base.parent/cfg["urdf"]).resolve(strict=True)
    if hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=arm.REF["urdf_hash"]:
        raise ValueError("URDF 版本不匹配")
    cfg.update(urdf=str(path),valid_for_hardware=False,offline_only=True,domain="offline")
    opt.update(table_z_mm=result['candidate']['table_z_mm'],verified=False)
    spec.update(joint_zero_deg=result['candidate']['joint_zero_deg'])
    return cfg


def finish(path,out=None,base=None):
    meta,rows,seq=load_session(path)
    if len(rows)!=len(seq):
        raise ValueError(f"只采到 {len(rows)}/{len(seq)}，保持同一会话后使用 resume 续采")
    result=evaluate(rows)
    result.update(session=meta["session"],levels=meta["levels"],
                  survey_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    summary(result)
    dest=out or path.with_suffix(".result.json")
    if dest.suffix!=".json" or dest.name.startswith("console-"):
        raise ValueError("结果请使用独立的 .json 文件名")
    write(dest,result)
    print("已保存",dest)
    if base and result["candidate"]:
        target=dest.with_suffix(".geometry.offline.json")
        write(target,profile(base,result))
        print("Geometry 离线副本",target)
    return result


def wait_check(log,offset,identity):
    """Read fresh completed operations only. Ignore other controls, never reuse a stale Check."""
    warned=False
    started=time.monotonic()
    while True:
        current=log.stat()
        if current.st_ino!=identity or current.st_size<offset:
            raise ValueError("日志已切换或缩短，核对控制台并新开采集")
        if current.st_size>offset:
            try:
                events=list(arm.operations(log,offset))
            except (KeyError,TypeError,ValueError):
                print("无法解析新日志，丢弃本批。请核对控制台后重新 Check。",flush=True)
                offset=current.st_size
                continue
            if events and events[-1]['end'] is not None:
                # Do not acknowledge a partly appended record.
                with log.open("rb") as f:
                    f.seek(-1,2)
                    complete=f.read(1)==b"\n"
                if complete and log.stat().st_size==current.st_size:
                    return current.st_size,events
        if not warned and time.monotonic()-started>25:
            print("仍在等 Check，核对控制台启动时的 Console log 路径。Ctrl+C 可暂停。",flush=True)
            warned=True
        time.sleep(.15)


def collect(log,path,meta,rows,seq):
    print("只读 241 当前控制台。仅限现场允许的静态准备，按现场流程支撑和释放力矩，不点 Run。")
    print("旧版日志可能缺标定 ID，核对控制台为右臂 so101_rf。固定指接触，活动指悬空。")
    print("保存到",path.resolve(),"，Ctrl+C 暂停，继续请用 resume。")
    stat=log.stat()
    offset=stat.st_size
    if stat.st_ino!=meta['inode'] or str(log.resolve())!=meta['source']:
        raise ValueError("日志已替换，不能续采到本轮")
    with path.open("a",encoding="utf8") as f:
        while len(rows)<len(seq):
            i=len(rows)
            spec,hint=seq[i]
            k=spec["kind"]
            level=f"{spec['mm']:g} mm" if k=="height" else "裸桌同一标记"
            label="拟合" if spec["role"]=="fit" else "留出"
            if k!="height" and not any(r["kind"]==k for r in rows):
                print("本组 4 次都对准同一裸桌标记。近、远两组沿伸展方向相距约一掌。")
            print(f"[{i+1}/{len(seq)}] {LABEL[k]} {level} {label}，{hint}。等待新 Check …",flush=True)
            offset,events=wait_check(log,offset,stat.st_ino)
            try:
                if len(events)!=1:
                    raise ValueError("有多次操作，请单独做一次新 Check")
                row=accepted(events[0],meta,rows,i)
                print("实测肩肘腕 °",np.round(row["q"][1:4],2),
                      "模型估计倾斜 °",round(row["tilt_deg"],1),
                      "起姿不符，仅读取本次测量" if row["mismatch"] else "")
                if input("确认本次姿态静止、接触正确且没有挤压或滑动？y 确认，回车重采 > ").strip().lower()!='y':
                    continue
                if log.stat().st_size!=offset:
                    offset=log.stat().st_size
                    raise ValueError("确认期间有新的控制台操作，避免错配，请重采")
                f.write(json.dumps(row,default=encode,allow_nan=False)+"\n")
                f.flush()
                rows.append(row)
                if len(rows)==9 and meta["mode"]=="joint":
                    single=evaluate(rows)
                    print("高度组已保存，接下来用两个裸桌标记独立检查。")
                    summary(single)
            except (ValueError,TypeError,KeyError,IndexError) as exc:
                print("未计入本次采集。",exc)


def session(log,mode,levels):
    return dict(schema=SCHEMA,station="241",session=uuid4().hex,source=str(log.resolve()),
                inode=log.stat().st_ino,mode=mode,levels=check_levels(levels),reference=REFERENCE)


def join(height_file,point_file,dest):
    h,hr,hs=load_session(height_file)
    p,pr,ps=load_session(point_file)
    if h["mode"]!="height" or p["mode"]!="point" or len(hr)!=len(hs) or len(pr)!=len(ps):
        raise ValueError("需先完整采集多高度 9 次，再采同点 8 次")
    if (h["source"]!=p["source"] or h["inode"]!=p["inode"] or
            hr[-1]['timestamp']>=pr[0]['timestamp'] or h["session"]==p["session"]):
        raise ValueError("仅合并同一控制台日志中先高度后同点的两组连续测量")
    meta=dict(h,mode="joint",session=uuid4().hex,parent_sessions=[h['session'],p['session']])
    combined=[meta]+[dict(r,session=meta["session"],index=i) for i,r in enumerate(hr+pr)]
    with dest.open("x",encoding="utf8") as f:
        for row in combined:
            f.write(json.dumps(row,default=encode,allow_nan=False)+"\n")


def main():
    ap=argparse.ArgumentParser(description="241 右臂静态接触校准，仅读取日志")
    sub=ap.add_subparsers(dest="cmd",required=True)
    for cmd in ("survey","resume","fit","join"):
        p=sub.add_parser(cmd)
        if cmd in ("survey","resume"):
            p.add_argument("log",type=Path,help="当前控制台的 jsonl 路径或目录")
            p.add_argument("--cal",type=Path,help="右臂实际使用的 so101_rf.json")
        if cmd=="join":
            p.add_argument("height",type=Path)
            p.add_argument("point",type=Path)
        p.add_argument("survey",type=Path,help="采集文件 .jsonl")
        if cmd=="survey":
            p.add_argument("--mode",choices=["joint","height","point"],default="joint")
            p.add_argument("--levels",type=float,nargs=2,metavar=("LOW_MM","HIGH_MM"),
                           help="实测的两级高度，默认另有裸桌 0 mm")
        p.add_argument("--base",type=Path,help="可选，同基线 Geometry 配置供导出离线副本")
        p.add_argument("--result",type=Path,help="另存新的结果 .json，不覆盖旧文件")
    args=ap.parse_args()
    path=args.survey
    if path.suffix!=".jsonl" or path.name.startswith("console-"):
        raise ValueError("采样文件应另取 .jsonl 文件名，不以 console- 开头")
    if args.cmd=="join":
        join(args.height,args.point,path)
    if args.cmd in ("survey","resume"):
        arm.active_cal(args.cal)
        log=arm.logpath(args.log)
        if log.resolve()==path.resolve():
            raise ValueError("采样文件与控制台日志必须分开")
        if args.cmd=="survey":
            if args.mode!="point" and not args.levels:
                raise ValueError("请用 --levels 填入两个已经测量的参照高度")
            meta=session(log,args.mode,[0.,*(args.levels or (30.,60.))])
            with path.open("x",encoding="utf8") as f:
                f.write(json.dumps(meta)+"\n")
        meta,rows,seq=load_session(path)
        collect(log,path,meta,rows,seq)
    finish(path,args.result,args.base)


if __name__=="__main__":
    try:
        main()
    except (EOFError,KeyboardInterrupt):
        print("暂停采集。完整样本已保存，状态和设备未由本工具修改。")
    except (ValueError,KeyError,TypeError,IndexError,OSError,np.linalg.LinAlgError) as exc:
        print("操作未完成，保留原有文件。",exc)
        raise SystemExit(1)
