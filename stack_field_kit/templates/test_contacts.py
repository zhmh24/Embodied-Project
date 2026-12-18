"""Synthetic contacts and real Reset replay. Test data never drives a robot."""
from joint241 import *
from scipy.optimize import least_squares

TICK=360./4095
rng=np.random.default_rng(2411218)
# Target contacts for the mathematical test only. These are not arm commands.
# First three coordinates describe a point in mm, the last an inclination.
H=np.array([[152,8,0,22],[280,10,0,-27],[171,1,30,-30],[211,26,30,14],
            [278,18,60,-22],[168,13,60,-12],
            [182,-13,0,-6],[247,22,30,-12],[232,14,60,-8]],float)
P=np.array([[x,10,0,t] for x,tilts in ((173,(-22,-9,19,9)),(260,(-25,-12,10,-19))) for t in tilts],float)


def setup(v, d):
    def compose(x):
        return np.array([*x,arm.REF.get('pitch_offset',96.5)+v[3]-x[1]-x[2]-sum(d[:3]),arm.REF.get('roll_offset',0.),76.])
    def loss(x):
        return contact(compose(x),d)[0]-v[:3]
    res=least_squares(loss, [0,-6+v[3]*1.4,27-v[3]*1.5],xtol=1e-11)
    q=compose(res.x)
    if max(abs(loss(res.x)))>.001:
        raise ValueError((v,res.fun))
    return q


def make(v):
    q=np.array([setup(k,ZERO) for k in v])
    eye=np.eye(6)[:3]*.01
    # Independent perturbations in mm use each point's local inverse Jacobian at fixed pitch.
    eye[:,3]=-eye[:,1]-eye[:,2]
    j=np.stack([(contact(q+u)-contact(q-u))/.02 for u in eye],axis=2)
    return q,np.linalg.inv(j)


def sample(data,d,noise=(.35,.5),quantize=True):
    q,j=data
    a=q.copy()
    a[:,1:4]-=d[:3]
    jitter=rng.normal(size=(len(q),3))*np.array([noise[1],noise[1],noise[0]])
    jitter[:,2]-=d[3]
    change=np.einsum("nij,nj->ni",j,jitter)
    a[:,:3]+=change
    a[:,3]-=change[:,1]+change[:,2]
    if quantize:
        center=np.r_[arm.SPANS[:5]*.5,0.]
        tick=np.r_[np.repeat(TICK,5),100./arm.SPANS[5]]
        a=(np.rint(a/tick+center)-center)*tick
    return a


def test_rows(h,p):
    return [dict(q=q.tolist(),mm=float(H[i,2]) if k=='height' else None,kind=k,
                 role='fit' if i<n else 'check')
            for k,v,n in [('height',h,6),('near',p[:4],3),('far',p[4:],3)] for i,q in enumerate(v)]


if __name__=='__main__':
    h,p=make(H),make(P)
    np.savez(HERE/'synthetic_geometries.npz',h=h[0],hi=h[1],p=p[0],pi=p[1])
    print('pose diagnostics')
    for data in [h,p]:
        q=data[0]
        print(np.round(np.c_[q[:,:4],arm.geometry(q)['gap'],arm.geometry(q)['tilt']],1))
    d=np.array([.6,-.85,.75,-1.4])
    samples=test_rows(sample(h,d,[0.,0.],False),sample(p,d,[0.,0.],False))
    r=evaluate(samples)
    for m,model in r['fits'].items():
        print(m,model['d'].round(3),model['info'],model['reasons'])
    print(r['status'],r['reasons'],r['reset'])
