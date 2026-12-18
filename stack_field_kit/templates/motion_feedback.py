"""Append-only benchmark diagnostics. Never read by the controller."""
import json
import logging
import time
import uuid
from contextlib import contextmanager

import numpy as np


def _encode(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    return str(value)


def emit(root,event,**data):
    try:
        row=dict(v=1,ts=time.time(),event=event,**data)
        line=json.dumps(row,default=_encode,ensure_ascii=False,allow_nan=False,separators=(',',':'))
        with (root/'events.jsonl').open('a',encoding='utf8') as stream:
            stream.write(line+'\n')
    except Exception as exc:
        # Logging is never a reason to change the result of Check or Run.
        try:print('Session log error',exc,flush=True)
        except Exception:pass


def log_joint_limit(trace, side, phase, source, model, q, *, upper=None,
                    jaw_range=None, tolerance=0.):
    """Record the bounds used by a rejected check. Never alter a decision."""
    try:
        from track1.arm_spec import JOINT_NAMES
        hi = model.upper if upper is None else upper
        for k,angle in enumerate(q[:5]):
            if model.lower[k]-tolerance <= angle <= hi[k]+tolerance:
                continue
            value,low,high = np.rad2deg([angle, model.lower[k], hi[k]])
            trace.log('joint_limit', arm=side+'_arm', phase=phase, source=source,
                      joint=JOINT_NAMES[k], console_deg=value*model.sign[k]+model.zero[k],
                      model_deg=value, lower_deg=low, upper_deg=high,
                      excess_deg=max(low-value,value-high,0.))
        if jaw_range is not None and not jaw_range[0] <= q[5] <= jaw_range[1]:
            low,high = jaw_range
            trace.log('joint_limit',arm=side+'_arm',phase=phase,source=source,
                      joint=JOINT_NAMES[5],jaw_pct=q[5],lower_pct=low,upper_pct=high,
                      excess_pct=max(low-q[5],q[5]-high,0.))
    except Exception as exc:
        trace.log('diagnostic_error',detail='joint_limit',error=repr(exc))


def observe(callback,*args):
    try:callback(*args)
    except Exception as exc:
        emit(callback.__self__.root,'diagnostic_error',error=repr(exc))


class ConsoleCopy(logging.Handler):
    """Keep the lab logger intact. Write the duplicate records in batches."""
    def __init__(self,root,ctx):
        super().__init__()
        self.root=root
        self.ctx=ctx
        self.pending=[]

    def emit(self,record):
        try:
            trace=self.ctx.get('trace')
            self.pending.append((record.created,getattr(trace,'id',None),record.getMessage()))
            if len(self.pending)>=96:self.flush()
        except Exception:
            pass

    def flush(self):
        with self.lock:
            if not self.pending:return
            batch,self.pending=self.pending,[]
            try:
                rows=[]
                for ts,uid,message in batch:
                    try:payload=json.loads(message)
                    except ValueError:payload=message
                    rows.append(json.dumps(dict(v=1,ts=ts,id=uid,event='console',data=payload),
                                           ensure_ascii=False,separators=(',',':'))+'\n')
                with (self.root/'events.jsonl').open('a',encoding='utf8') as stream:
                    stream.write(''.join(rows))
            except Exception as exc:
                emit(self.root,'console_copy_error',error=repr(exc))


@contextmanager
def mirror(mod,root,ctx):
    logger=getattr(mod,'RUN_LOG',None)
    if not isinstance(logger,logging.Logger):
        emit(root,'console_copy_unavailable')
        yield
        return
    copy=ConsoleCopy(root,ctx)
    logger.addHandler(copy)
    try:
        yield
    finally:
        logger.removeHandler(copy)
        copy.flush()
        copy.close()


class Attempt:
    def __init__(self,root,operation,task,side='right_arm',parent=None):
        self.root=root
        self.side=side
        self.operation=operation
        self.started=parent.started if parent else time.monotonic()
        self.id=parent.id if parent else uuid.uuid4().hex[:12]
        self.first=self.last=None
        self.sent=self.observations=0
        self.arm_target=self.arm_read=self.jaw_target=self.jaw_read=0.
        self.phase='startup'
        self.reason=''
        self.issue=''
        self.detail={}
        self.last_event=None
        self.last_print=self.started
        self.sent_available=False
        if not parent:self.log('start',task=task)

    def log(self,event,**data):
        if event in ('initial_state','driver_return','encoder_change'):
            data['arm']=self.side
        emit(self.root,event,op=self.operation,id=self.id,
             elapsed_s=round(time.monotonic()-self.started,3),**data)

    def capture(self,controller,reading=None):
        # Observe ActionValues after the console's existing send_policy_target.
        # Do not wrap motor writes or request additional reads.
        values=getattr(controller,'action_values',{}).get(self.side)
        scale=np.asarray(controller.scales[self.side])
        if self.first is None:
            if reading is None:return
            self.first=np.asarray(reading)*scale
            self.last=values
            self.log('initial_state',degrees_jaw_pct=self.first,scales=scale)
        if values is not None and hasattr(values,'sent'):self.sent_available=True
        if values is not self.last and getattr(values,'sent',None) is not None:
            diff=abs(np.asarray(values.sent)*scale-self.first)
            before=self.arm_target
            self.arm_target=max(self.arm_target,float(max(diff[:5])))
            self.jaw_target=max(self.jaw_target,float(diff[5]))
            self.sent+=1
            self.last=values
            if self.sent==1 or before<=.2<self.arm_target:
                self.log('driver_return',n=self.sent,raw=values.raw,limited=values.limited,sent=values.sent)
        if reading is not None and self.sent:
            diff=abs(np.asarray(reading)*scale-self.first)
            before=self.arm_read
            self.arm_read=max(self.arm_read,float(max(diff[:5])))
            self.jaw_read=max(self.jaw_read,float(diff[5]))
            self.observations+=1
            if before<=.2<self.arm_read:
                self.log('encoder_change',degrees_jaw_pct=np.asarray(reading)*scale)

    def tick(self,impl):
        self.phase=impl.phase
        self.reason=impl.reason or ''
        c=impl.controller
        gate=getattr(c,'frame_gate',None)
        self.detail={}
        if gate is not None:
            self.detail.update(repeated_frames=dict(gate.age),invalid_views=sorted(gate.invalid),
                               settled=gate.settled,consistent_xy=getattr(c,'consecutive',None))
        if self.reason=='fold_next_segment' and c.fold is not None:
            self.detail['segment_stop']=c.fold.segment_stop
        if self.reason=='unverified_swept_clearance' and c.fold is not None:
            best=getattr(c.fold,'closest_rejected',None)
            if best:
                self.detail.update(closest_rejected=best,path_mm=best['minimum_mm'])
            elif np.isfinite(c.fold.minimum).all():
                self.detail['path_mm']=np.round(1000*c.fold.minimum,2)
        now=time.monotonic()
        key=(self.phase,self.reason)
        if key!=self.last_event or now-self.last_print>=2:
            self.last_event=key
            self.last_print=now
            self.log('policy',phase=self.phase,reason=self.reason,**self.detail,**self.stats())

    def stats(self):
        return dict(driver_returns=self.sent if self.sent_available else None,
                    post_send_reads=self.observations,
                    peak_target_deg=round(self.arm_target,4) if self.sent else None,
                    peak_encoder_deg=round(self.arm_read,4) if self.observations else None,
                    peak_target_jaw_pct=round(self.jaw_target,4) if self.sent else None,
                    peak_encoder_jaw_pct=round(self.jaw_read,4) if self.observations else None)

    def motion(self):
        # 0.2 degrees is a reporting threshold only, not a controller setting.
        if self.operation!='run':motion='not_applicable'
        elif not self.sent_available:motion='no_send_evidence'
        elif not self.sent:motion='no_policy_send'
        elif not self.observations:motion='no_followup_read'
        elif self.arm_read>.2:motion='encoder_change'
        elif self.arm_target>.2:motion='target_changed_no_encoder_change'
        else:motion='hold'
        return motion

    def finish(self,error,result,ctx):
        status='error' if error else 'returned'
        if error and 'sample saved.' in error:status='sample_saved'
        info={k:ctx[k] for k in ('binding','checked','expected','gap_mm','path_mm','limit_detail',
                                  'partial','edge_arc','home_ok','driver_attempted') if k in ctx}
        self.log('end',status=status,motion=self.motion(),issue=self.issue,phase=self.phase,
                 reason=self.reason or ctx.get('reason',''),error=error,result=result,
                 **self.stats(),**self.detail,context=info)
