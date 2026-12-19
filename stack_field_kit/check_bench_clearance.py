"""Offline lab guard tests. No drivers or camera devices are loaded."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


def audit(kit,root,replay=False):
    sys.path.insert(0,str(kit.resolve()))
    import field
    from field_units import bind_limits
    from bench_policy import DummyPolicy, DummyPolicyConfig
    from bench_clearance import Obstruction, separation
    from track1.scripted_lift import Waypoint
    from track1.stack_startup import segment_samples

    bind_limits([[-110,110],[-100,100],[-97,97],[-95,95],[-158,163],[-10,100]])
    rows = []
    trace = SimpleNamespace(operation='check',id='test',root=root,
                            log=lambda event,**kw:rows.append((event,kw)))
    # Uploaded console's mean target poses. These are not measured encoders.
    homes = {'lift':{'right':[8.16,-89.46,88.48,71.62,7.98,22.41]},
             'sort':{'right':[8.83,-87.42,89.96,70.31,3.60,22.48],
                     'left':[-4.34,-93.55,91.68,70.69,-2.18,14.37]}}
    for task,targets in homes.items():
        trace.operation = 'check'
        dual = task=='sort'
        cfg = dict(front_K=[[600,0,320],[0,600,240],[0,0,1]],
                   front_from_base=[[1,0,0,-.23],[0,-1,0,.179 if dual else 0],[0,0,-1,.5]],
                   visual_feedback=True)
        p = DummyPolicy(DummyPolicyConfig('dual_arm' if dual else 'single_arm'))
        p.enable_normalized()
        scales = dict(right_arm=field.arm.SCALE,
                      left_arm=np.r_[np.array([2555,2386,2203,2280,4095])*360/4095/200,1.])
        p.set_normalized_scales(scales)
        assert not p.arms
        p.prepare(cfg,scales,None,trace)
        original = p.arms.copy()
        p.set_normalized_scales(scales)
        assert p.arms == original
        p.reset()
        p.enable_normalized()
        p.set_normalized_scales(dict(scales,right_arm=scales['right_arm']*0.9))
        assert not p.arms
        try:
            p.prepare(cfg,scales,None,trace)
        except ValueError as exc:
            assert 'scales disagree' in str(exc)
        else:
            raise AssertionError('Unexpected scale mismatch accepted')
        p.reset()
        p.enable_normalized()
        p.prepare(cfg,scales,None,trace)
        p.rgb = np.zeros((480,640,3),np.uint8)
        p.side,p.phase = 'right','right_approach'
        guard = p.guard

        def convert(side,raw):
            return np.r_[p._model_angles(side,np.array(raw[:5])),raw[5]]

        def status(side,raw):
            q = convert(side,raw)
            try:
                guard.geometry[side].check(q,np.empty((0,2)),None)
                return 'pass'
            except Obstruction as exc:
                return exc.name
            except ValueError:
                return 'joint'

        print(task,'static mean', {s:status(s,x) for s,x in targets.items()})
        archived = json.loads((kit/'reset_reference.json').read_bytes())['degrees']
        print(task,'static right resets',dict(Counter(status('right',r) for r in archived)))
        p.q = dict(right=convert('right',field.arm.REF['demo_initial']))
        guard.centers['right'] = np.array([.23,.14 if dual else 0.])
        if dual:
            p.q['left'] = convert('left',[-4.34,-92.,80.,69.,-2.18,14.37])
            guard.centers['left'] = np.array([.23,.218])
        p.command = {s:q.copy() for s,q in p.q.items()}
        g = guard.geometry['right']
        start = p.q['right']
        if field.arm.REF['station']=='241':
            from motion_feedback import Attempt
            with patch.object(p,'trace',Attempt(root,'check',task)):
                for raw in (archived[i] for i in (9,10,13,61)):
                    p.q['right'] = convert('right',raw)
                    try:
                        guard.check_command(p.command)
                    except ValueError as exc:
                        assert 'Joint outside planner limits' in str(exc)
                    else:
                        raise AssertionError('Expected archived joint rejection')
                    events = [json.loads(line) for line in (root/'events.jsonl').read_text(encoding='utf8').splitlines()]
                    row = events[-2]
                    assert row['event']=='joint_limit' and row['source']=='measured'
                    assert row['arm']=='right_arm' and row['joint']=='shoulder_lift'
                    np.testing.assert_allclose(row['console_deg'],raw[1])
                    np.testing.assert_allclose(row['excess_deg'],-100-raw[1])
                    assert events[-1]['event']=='no_clear_path'
                    guard.blocked = None
            p.q['right'] = start
            print('PASS',task,'four archived shoulder rejections logged')
        guard.check_command(p.command)
        assert not guard.blocked
        idle = guard.idle_boxes(p.command)
        if dual:
            boxes = g.boxes(g.pose(start))
            assert separation(boxes,idle)>.008
            assert separation(boxes,boxes)==0.
            try:
                g.check(start,np.empty((0,2)),boxes)
            except Obstruction as exc:
                assert exc.name=='other_arm'
            else:
                raise AssertionError('Overlapping link boxes accepted')

        # Make a real mesh obstruction at the lowest vertex of the folded gripper.
        fold = g.fold
        hand,jaw = fold.transforms(g.pose(start))
        vertices = np.concatenate([v @ m[:3,:3].T + m[:3,3]
                                   for m,v in ((hand,fold.fixed),(jaw,fold.moving))])
        obstacle = vertices[vertices[:,2].argmin(),:2]
        guard.centers['right'] = obstacle
        try:
            guard.route(Waypoint('approach',np.r_[start[:5],.6],10))
        except ValueError as exc:
            assert 'block clearance' in str(exc),str(exc)
        else:
            raise AssertionError('Blocked start accepted')
        assert guard.blocked and rows[-1][0]=='no_clear_path'
        assert (root/'last_check.png').is_file(),rows[-3:]
        hint = json.loads((root/'last_check.json').read_bytes())['placement_hint']
        assert len(hint['suggested_mm'])==len(targets)
        assert hint['minimum_mm']['block']>=8
        (root/'last_check.png').unlink()
        guard.blocked = None
        guard.centers['right'] = np.array([.23,.14 if dual else 0.])

        # Lagged encoder path, with a synthetic obstacle only at the midpoint.
        end = start.copy()
        end[2] -= np.deg2rad(2)
        midpoint = .5*(start+end)
        samples = segment_samples(start,end)
        assert any(np.allclose(x,midpoint) for x in samples)
        assert np.max(abs(np.diff(np.vstack((start,samples)),axis=0))) <= np.deg2rad(.375)
        old = g.check
        def middle(q,*args):
            if np.allclose(q,midpoint):
                raise Obstruction('table',.001)
            return old(q,*args)
        with patch.object(g,'check',middle):
            commands = dict(p.command,right=end)
            try:
                guard.check_command(commands)
            except ValueError as exc:
                assert 'table clearance' in str(exc)
            else:
                raise AssertionError('Missed midpoint')
            assert guard.blocked
            try:
                p.get_action({})
            except RuntimeError as exc:
                assert 'table clearance' in str(exc)
            else:
                raise AssertionError('Failed to latch')
        print('PASS',task,'obstruction, hint, intermediate stop and latch')

        if replay:
            # Fixed synthetic target and an unobstructed, stationary left fixture.
            # Replan from each archived right-arm reading without sending a command.
            trace.operation = 'run'
            results = Counter()
            for raw in archived:
                guard.blocked = None
                p.q['right'] = convert('right',raw)
                p.command['right'] = p.q['right'].copy()
                waypoint = next(p._path_for_hint(p.arms['right'],guard.centers['right']))
                try:
                    stage = guard.route(waypoint)
                    results['direct' if stage is None else 'staged'] += 1
                except ValueError as exc:
                    assert guard.blocked, str(exc)
                    results['blocked'] += 1
            assert sum(results.values())==len(archived)
            print(task,'archived right approach',dict(results),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kit',type=Path,required=True)
    parser.add_argument('--archive',action='store_true')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        audit(args.kit,Path(tmp),args.archive)
