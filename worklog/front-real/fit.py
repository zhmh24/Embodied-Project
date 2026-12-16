"""Estimate front camera pose using centers of measured table stripes."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

# Intrinsics and Brown coefficients from course scripts/undistort.py.
K = np.array([[570.21740069,0,327.45975405],[0,570.1797441,260.83642155],[0,0,1]])
D = np.array([-.735413911,.949258417,.000189059234,-.00200351391,-.864150312])
R0 = np.array([[0.,1,0],[1,0,0],[0,0,-1]])
ROOT = Path("runs/front-real")


def stripes(rgb, dual, late=False):
    gray = rgb.mean(axis=2)
    lines = []
    for axis, pos, approx in [(0,.141,115 if dual else 95),(0,.323,356 if dual else 335),
                              (1,-.092,5 if dual else 38),(1,.092,191 if dual else 232),
                              (1,.266,436 if dual else 476),(1,.450,620 if dual else 675)]:
        if late and axis:
            approx = {-.092: 25, .092: 220, .266: 463, .45: 645}[pos]
        if approx>640:
            continue
        samples = []
        for i in (range(50 if dual else 95,580,5) if axis==0 else range(153,316,4)):
            row = gray[:,i] if axis==0 else gray[i]
            edges = np.flatnonzero(np.diff(np.r_[False,row<118,False].astype(int))).reshape(-1,2)
            for lo,hi in edges:
                if 8<=hi-lo<=29 and lo>0 and hi<len(row) and abs((lo+hi)/2-approx)<(34 if not axis else 15):
                    samples.append([i+.5,(lo+hi)/2])
        if len(samples)>8:
            lines.append((axis,pos,np.array(samples)))
    return lines


def errors(p,lines):
    r = Rotation.from_rotvec(p[3:6]).as_matrix()@R0
    out = []
    for axis,pos,obs in lines:
        xyz = np.zeros((301,3))
        xyz[:,axis] = pos
        xyz[:,1-axis] = np.linspace(-.13,.52,301)
        uvw = (xyz-p[:3])@r.T
        x,y = (uvw[:,:2]/uvw[:,2:]).T
        k,h = p[6:]
        a,b = D[2:4]
        l = 0
        s = x*x+y*y
        q = 1+s*(k+s*(h+s*l))
        u = K[0,2]+K[0,0]*(x*q+2*a*x*y+b*(s+2*x*x))
        v = K[1,2]+K[1,1]*(y*q+2*b*x*y+a*(s+2*y*y))
        if axis:
            u,v = v,u
        keep = s<2.5
        out.extend(np.interp(obs[:,0],u[keep],v[keep])-obs[:,1])
    return np.array(out)


def measure(task, idx):
    frames = [np.asarray(Image.open(ROOT/task.split("_")[0]/f"{i:03d}.png")) for i in idx]
    return stripes(np.median(frames,axis=0),task.startswith("sort"),task=="sort_late")


if __name__=="__main__":
    profiles = {}
    for task in ("lift","stack","sort","sort_late"):
        first = 50 if task=="sort_late" else 0
        lines = measure(task,range(first,first+10))
        p = least_squares(errors,[.25,.19 if task=="sort" else .16,.407,0,0,0,-.60,.26],
                          args=(lines,),loss="soft_l1",bounds=([.18,.1,.34,-.2,-.2,-.15,-.79,.16],
                                                             [.32,.26,.48,.2,.2,.15,-.3,.58])).x
        r = Rotation.from_rotvec(p[3:6]).as_matrix()@R0
        cfg = dict(front_K=K.tolist(),front_dist=[*p[6:],*D[2:4],0.],front_from_base=np.c_[r,-r@p[:3]].tolist(),
                   rectified_K=[[330.,0,320],[0,330.,240],[0,0,1]])
        profiles[task] = cfg
        print(task,p.round(5),[(round(pos,3),len(obs)) for _,pos,obs in lines])
        for start in (first,40 if task in ("lift","sort") else 90):
            e = errors(p,measure(task,range(start,start+10)))
            print(start,np.percentile(abs(e),[50,90,100]).round(2))
    Path("track1/front_profiles.json").write_text(json.dumps(profiles,indent=2)+"\n")
