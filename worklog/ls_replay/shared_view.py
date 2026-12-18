"""Offline evaluation utilities for a wide, fixed top view shared by all three tasks."""
from scenario import *
def view():
    from scipy.spatial.transform import Rotation
    from station241 import top
    angle,pos={'wide':([1,-2,2],[.23,.09,.485]),
               'tilt':([3,-12,6],[.226,.008,.445])}[os.getenv('LS_VIEW','wide')]
    rot=Rotation.from_rotvec(angle,degrees=True).as_matrix()@top.AXES
    return np.c_[rot,-rot@np.array(pos)].tolist()

def make(sid,folder):
    init(sid,folder)
    from station241 import survey,review_camera,top
    from rehearse241 import simulate,draw
    src=read(base/(sid+'_rig.json'))
    d=src['truth_delta']
    rows,ja,pts,rig,_=simulate(410,d,far=315)
    truth=src['truth']
    truth['front_from_base']=view()
    cam=review_camera(truth)
    for i,(x,y) in enumerate([(151,-82),(151,82),(315,82),(315,-82),(205,34),(251,-32)]):
        pts[i]['front']=draw(cam.project(top.cube([x,y,[-13,21,-7,6,13,-18][i]])))
    c,rep=survey(rows[:4],ja,pts,'wide',compact=True)
    print(sid,'top',rep['mount_mm'],'errors',c['stack_station']['check_mm'],'joint delta',rep['joints']['delta'])
    check=review_camera(c)
    for x,y in [(150,98),(150,260),(307,256),(307,102),(278,212),(205,163)]:
        from station241 import silhouette
        xy,e=check.locate(silhouette(draw(cam.project(top.cube([x,y,18])))))
        print(x,y,xy[:2]-[x,y],e)
    c.update(urdf='offline')
    # Mimic a top-only refit: retain the original held-out jaw, wrist and arm model.
    src['profile']['front_from_base']=c['front_from_base']
    src['profile']['stack_station']['check_mm']=c['stack_station']['check_mm']
    save(results/(sid+'_wide.json'),src)
if __name__=='__main__':make(*sys.argv[1:])
