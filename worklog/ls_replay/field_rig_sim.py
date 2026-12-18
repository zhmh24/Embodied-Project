"""Physics-only camera generation with different scene mounts, separate from the estimator."""
import numpy as np
from scipy.spatial.transform import Rotation

def rig_projection(truth):
    # Only the monotone branch can be inverted. Fill out-of-lens areas with neutral pixels.
    a,b,p,q,c=truth['front_dist']
    k=np.array(truth['front_K'])
    v,u=np.indices((480,640))
    xd=(u-k[0,2])/k[0,0]
    yd=(v-k[1,2])/k[1,1]
    r=np.linspace(0,1.5,5001)
    rd=r*(1+r*r*(a+r*r*(b+r*r*c)))
    n=np.argmax(rd)+1
    assert .5<r[n-1]<1
    x,y=xd,yd
    for _ in range(5):
        s=x*x+y*y
        xx=xd-2*p*x*y-q*(s+2*x*x)
        yy=yd-p*(s+2*y*y)-2*q*x*y
        rad=np.hypot(xx,yy)
        fac=np.interp(rad,rd[:n],r[:n])/np.maximum(rad,1e-9)
        x,y=xx*fac,yy*fac
    uv=np.stack([x*330+320,y*330+240],axis=-1)
    uv[rad>rd[n-1]]=-1.
    return np.float32(uv)

def mount(worker,scene,nominal,truth):
    def homog(a):return np.vstack([a,[0,0,0,1]])
    cv=homog(np.c_[scene.CV,np.zeros(3)])
    change=cv.T@homog(nominal)@np.linalg.inv(homog(truth['wrist_from_tip']))@cv
    initial=worker.w.get_local_pose().to_transformation_matrix()
    pose=initial@change
    worker.w.set_local_pose(scene.sapien.Pose(pose[:3,3],Rotation.from_matrix(pose[:3,:3]).as_quat(scalar_first=True)))
    k=np.array(truth['wrist_K'])
    worker.w.set_perspective_parameters(.01,5.,k[0,0],k[1,1],k[0,2],k[1,2],0.)
