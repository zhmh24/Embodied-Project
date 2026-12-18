"""Deterministic pixel-level rehearsal. Does not import a robot driver."""
from station241 import *
from test_contacts import setup,sample,test_rows

def draw(uv,color=(210,25,25),canvas=None):
    img=np.full((480,640,3),187,np.uint8) if canvas is None else canvas
    cv2.fillConvexPoly(img,cv2.convexHull(np.rint(uv).astype('i')),color)
    return img

def quant(q):
    tick=np.r_[np.repeat(360/4095,5),100/arm.SPANS[5]]
    mid=np.r_[arm.SPANS[:5]*.5,0.]
    return (np.rint(q/tick+mid)-mid)*tick

def simulate(height=0,delta=None,far=300):
    rig=json.loads((HERE/'sim_truth.json').read_bytes())
    if height:
        rig.update(PRIORS)
        rot=Rotation.from_rotvec([3,-4,6],degrees=True).as_matrix()@top.AXES
        rig['front_from_base']=np.c_[rot,-rot@np.array([.226,.008,height/1000])].tolist()
    d=np.zeros(4) if delta is None else np.array(delta)
    with np.load(HERE/'synthetic_geometries.npz') as a:
        rows=test_rows(sample((a['h'],a['hi']),d,[0,0]),sample((a['p'],a['pi']),d,[0,0]))
    rows=[rows[i] for i in [0,1,6,2,3,7,4,5,8,9,10,11,12,13,14,15,16]]
    T=wrist_matrix(rig['front_from_base'])
    K=np.asarray(rig['front_K'])
    D=np.asarray(rig['front_dist'])
    def overhead(xyy):
        return cv2.projectPoints(top.cube(xyy),cv2.Rodrigues(T[:3,:3])[0],T[:3,3],K,D)[0][:,0]
    points=[]
    for i,(x,y) in enumerate([(151,-82),(151,82),(far,82),(far,-82),(205,34),(251,-32)]):
        q=quant(setup([x,y,30,-20],d))
        wq=quant(setup([x-14 if x>300 else x,y,(88 if x>280 else 72+(i%3)*8),(-23 if x>280 else -14+2*(i%3))],d))
        verts=[x,y,[-13,21,-7,6,13,-18][i]]
        if arm.REF['station']=='233':
            # Center the synthetic close-up by changing yaw and wrist pitch.
            # This is a simulated viewpoint, never a hardware target.
            def center(a):
                uv=projection(wrist_matrix(rig['wrist_from_tip'])@camera(a,d),
                              np.asarray(rig['wrist_K']))(np.array([[x,y,15.]]))
                return np.r_[(uv[0]-[320,240])/10,(a-wq)/12]
            raw=least_squares(center,wq,bounds=(np.maximum(wq-25,-100*arm.SCALE),
                np.minimum(wq+25,np.array([98,94,95,94,155,85]))))
            wq=quant(raw.x)
        cam=wrist_matrix(rig['wrist_from_tip'])@camera(wq,d)
        points.append(dict(q=q,front=draw(overhead(verts)),wq=wq,
            wrist=draw(projection(cam,np.array(rig['wrist_K']))(top.cube(verts)))))
    rgb=draw(overhead([203,35,0]))
    draw(overhead([243,-36,0]),(25,183,25),rgb)
    return rows,arm.REF['demo_jaw'],points,rig,rgb

def run(height=0,delta=None):
    rows,jaw,points,rig,img=simulate(height,delta)
    optics={k:v for k,v in rig.items() if k!='front_from_base'}
    profile,report=survey(rows,jaw,points,'rehearsal',rig=optics)
    print(height,report['joints']['method'],np.round(report['mount_mm'],2),
          'holdout top mm',np.round(profile['stack_station']['check_mm'],3),
          'wrist mm',np.round([w['xy_mm'] for w in report['wrist']['checks'][4:]],3))
    return profile,report,img

if __name__=='__main__':
    for height in (0,300,400,500):
        cfg,report,_=run(height)
        if height==0: (HERE.parent/'field_sim_only.json').write_text(json.dumps(cfg,indent=2,default=j.encode))
