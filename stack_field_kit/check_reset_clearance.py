"""Replay stored joint readings with hypothetical block layouts. No motor I/O."""
import argparse
import json
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


def audit(kit):
    sys.path.insert(0, str(kit.resolve()))
    import field  # binds the packaged geometry modules
    from first_run import ArmMap, COURSE_URDF, FoldedStart, PreviewStack, station_prior
    from station241 import arm, top
    from track1.kinematics import UrdfKinematics

    # Geometry-only. No pixels are localized. Use the same mock limits as check_lab.py.
    cfg = station_prior()
    cfg['front_from_base'] = np.c_[top.AXES, -top.AXES@[.232,.179,.42]]
    limits = np.array([[-110,110],[-100,100],[-97,97],[-95,95],[-158,163],[-10,100]],float)
    model = PreviewStack(COURSE_URDF,cfg,arm.SCALE,limits)
    model.station_z = -cfg['table_z_mm']/1000.
    model.estimated = True
    mapper = ArmMap(cfg['arms']['right'])
    fk = UrdfKinematics(COURSE_URDF)
    archived = json.loads((field.HERE/'reset_reference.json').read_bytes())['degrees']
    nominal = [3.14,-93.87,92.35,71.37,3.92,22.72]
    times = []
    result = dict(station=arm.REF['station'], archived_count=len(archived), layouts={})
    for name,centers in [('demo',[[202,34],[248,-10]]),('suggested',[[215,52],[228,-53]]),
                         ('obstructed',[[162,5],[230,60]])]:
        xy = np.asarray(centers)/1000
        outcomes = Counter()
        gaps = []
        for i,raw in enumerate([nominal]+archived):
            q = np.r_[mapper.to_model(np.asarray(raw))[:5],raw[5]]
            fold = FoldedStart(model,COURSE_URDF,mapper)
            gap = 1000*fold.clearance(q,xy)
            if not fold.valid(q): status='joint'
            elif gap[0]<5: status='table'
            elif gap[1]<=0: status='shoulder'
            elif gap[2]<3: status='block'
            elif fk.transform(q[:5])[2,3]>.03: status='high_start'
            elif fold.plan(q,xy):
                status='fold'
                # Echo each command immediately. There is no actuator model here.
                for step in range(len(fold.path)+1):
                    t = perf_counter()
                    nxt = fold.advance(q)
                    times.append((perf_counter()-t)*1000)
                    if fold.blocked:
                        status=fold.blocked
                        break
                    if nxt is None: break
                    q = nxt
                else: raise AssertionError('Unfold did not finish')
            elif not np.isfinite(fold.minimum).all(): status='no_arc'
            elif fold.minimum[1]<fold.MIN_GAPS[1]: status='arc_shoulder'
            elif fold.minimum[2]<fold.MIN_GAPS[2]: status='arc_block'
            else: status='other'
            if i:
                outcomes[status]+=1
                gaps.append(gap)
            else:
                nominal_result=dict(status=status,gap_mm=gap.round(3).tolist())
        assert sum(outcomes.values())==len(archived)
        result['layouts'][name]=dict(centers_mm=centers, nominal=nominal_result, archived=outcomes,
                                     minimum_table_mm=round(min(g[0] for g in gaps),3))
    if times:
        result['advance_ms_median_p95_max']=np.percentile(times,[50,95,100]).round(3).tolist()
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kit',type=Path,required=True)
    print(json.dumps(audit(parser.parse_args().kit),indent=2))
