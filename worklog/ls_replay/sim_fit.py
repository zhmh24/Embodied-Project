from scenario import *
def simulated_sort(sid,cfg,sim,truth):
    from ls_fit import solve_sort,top,arm
    from scipy.spatial.transform import Rotation
    from station241 import review_camera,silhouette
    from rehearse241 import draw
    from test_contacts import setup
    rot=Rotation.from_rotvec([1,-2,2],degrees=True).as_matrix()@top.AXES
    truth['front_from_base']=np.c_[rot,-rot@np.array([.23,.179,.41])].tolist()
    m=review_camera(truth)
    def contacts(s,v):
        params=sim[s]
        span=np.array(cfg['spans'][s])
        b=params['base']
        res=[]
        for i,(x,y,t) in enumerate(v):
            f=top.rz(b[2]).T@np.r_[np.array([x,y])-b[:2],30.]
            q=setup([*f,t],np.r_[0.,0.,0.,arm.REF['table']-params['table']])
            q[:5]+=arm.ZERO+params['zero']
            mid=span[:5]/2
            q[:5]=(np.rint(q[:5]*4095/360+mid)-mid)*360/4095
            q[5]=60
            uv=m.project(top.cube([x,y,[-13,21,-7,6,13,-18,-4,11][i]]))
            res.append(dict(q=q,uv=silhouette(draw(uv)),image=draw(uv)))
        return res
    right=contacts('right',[(148,93,-21),(147,262,-22),(255,235,-30),(315,94,-25),(196,143,-15),(232,195,-22)])
    left=contacts('left',[(149,264,2),(152,100,-24),(315,263,-33),(264,126,-29),(211,230,9),(243,185,-16),(203,159,-17),(277,207,-22)])
    n=cfg['spans']['left'][-1]
    e=9.1 if sid=='241' else 7.5
    w=e+26/(n*360/4095/100)
    result,r=solve_sort(cfg,right,left,[e,e+.09,w-.07,w+.07],cfg['spans']['left'])
    if os.getenv('CHECK_GUI'):
        globals()['samples']=(right,left,[e,e+.09,w-.07,w+.07])
    return result
