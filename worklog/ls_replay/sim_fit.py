from scenario import *
def simulated_sort(sid,cfg,sim,truth):
    from ls_fit import solve_sort,top,arm
    from scipy.spatial.transform import Rotation
    from station241 import review_camera,silhouette
    from rehearse241 import draw
    from test_contacts import setup
    rot=Rotation.from_rotvec([1,-2,2],degrees=True).as_matrix()@top.AXES
    if not os.getenv('LS_WIDE'):
        truth['front_from_base']=np.c_[rot,-rot@np.array([.23,.179,.41])].tolist()
    m=review_camera(truth)
    def contacts(s,v):
        params=sim[s]
        span=np.array(cfg['spans'][s])
        b=params['base']
        res=[]
        for i,(x,y,t,*roll) in enumerate(v):
            f=top.rz(b[2]).T@np.r_[np.array([x,y])-b[:2],30.]
            d=np.r_[0.,0.,0.,arm.REF['table']-params['table']]
            if roll:
                from joint241 import contact
                from scipy.optimize import least_squares
                def compose(u):
                    return np.r_[u,arm.REF.get('pitch_offset',96.5)+t-u[1]-u[2],
                                 roll[0]-arm.ZERO[4],60.]
                fit=least_squares(lambda u:contact(compose(u),d)[0]-f,[0,-6+t*1.4,27-t*1.5])
                assert abs(fit.fun).max()<.001, (f,t,roll,fit.fun)
                q=compose(fit.x)
            else:
                q=setup([*f,t],d)
            q[:5]+=arm.ZERO+params['zero']
            mid=span[:5]/2
            q[:5]=(np.rint(q[:5]*4095/360+mid)-mid)*360/4095
            q[5]=60
            uv=m.project(top.cube([x,y,[-13,21,-7,6,13,-18,-4,11][i]]))
            res.append(dict(q=q,uv=silhouette(draw(uv)),image=draw(uv)))
        return res
    if os.getenv('LS_FULL'):
        right=contacts('right',[(148,93,-21),(147,262,-22),(255,235,-30),(315,94,-25),(196,143,-15),(232,195,-22)])
        left=contacts('left',[(149,264,2),(152,100,-24),(315,263,-33),(264,126,-29),(211,230,9),(243,185,-16),(203,159,-17),(277,207,-22)])
    else:
        points=[(150,98),(150,260),(307,256),(307,102),(278,212),(205,163)]
        right=contacts('right',[(*p,t) for p,t in zip(points,[-16,-20,-43,-22,-27,-21])])
        # Optional measurement design experiment, never issued as joint targets.
        tilt,roll=[-16,-23],[0,0]
        if os.getenv('LS_INNER')=='spread':
            tilt,roll=[-50,-7],[30,0]
        left=contacts('left',[(*p,t,r) for p,t,r in zip(points,[-23,2,-32,-43,*tilt],
                              [-30,30,30,-30,*roll])])
    n=cfg['spans']['left'][-1]
    e=9.1 if sid=='241' else 7.5
    w=e+26/(n*360/4095/100)
    reuse=bool(os.getenv('LS_REUSE'))
    kwargs=dict(reuse=True) if reuse else {}
    result,r=solve_sort(cfg,right[:4] if reuse else right,left,[e,e+.09,w-.07,w+.07],cfg['spans']['left'],**kwargs)
    if reuse:
        assert result['front_from_base']==cfg['front_from_base']
    if os.getenv('CHECK_GUI'):
        globals()['samples']=(right,left,[e,e+.09,w-.07,w+.07])
        globals()['report']=r
    return result
