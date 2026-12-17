"""Closed sphere. Compare permanent supports on identical routes and clip sets.
Coordinates are normalized by sphere radius. Run from the repository root:
python3 -m surface_study.sphere_anchors output.csv --checks

wave fixes the 8 fiber ends plus 44 intermediate reversals. shift6 and shift12
move each intermediate pin back by 6 or 12 deposited steps respectively.
The 12-step positions lie on two orthogonal great circles. full_mid pins
all 48 pass midpoints and the same ends. polar adds the nearest interior
vertex to each pole. mixed moves alternating reversals back six steps.
sparse/spread select 12/44 further vertices by farthest-point sampling.

tv is the mean total variation error (%) against uniform volume in the
entire ball over four azimuthal offsets. outside means material beyond
|z|=.45R. hull is the fixed points' convex hull as a percent of ball volume,
not occupied volume. reach is the centered inscribed ball radius relative
to R. core and shell refer to r<.5R and r>=.8R. iso is the principal RMS
spread ratio, and shrink is the percent reduction in geometric arc length.
Anchor locations are prescribed constraints. Support fixtures are not
counted as fiber. The model does not simulate frame stiffness or collisions.
"""
from pathlib import Path
import argparse
import numpy as np
from scipy.spatial import ConvexHull
from surface_study.geometry import B,K,RS,walk,on_mold,settle,hybrid_ids
from surface_study.joining_rate import select

def flattened(x):
    return np.concatenate((x[:,:-1].reshape(-1,B,K,3).transpose(1,0,2,3).reshape(B,-1,3),
                           x[-B:,-1:, :]),axis=1)

def layout(mold):
    a=flattened(mold)
    n=a.shape[1]
    start=np.arange(B)*n
    ends=np.sort(np.r_[start,start+n-1])
    turns=(start[:,None]+np.arange(K,n-1,K)).ravel()
    ring=np.sort(np.r_[ends,turns])
    # Eligible support sites are deposited whole-step vertices, never half-step clips.
    sites=np.arange(B*n)
    sites=sites[((sites%n)%2==0)&((sites%n)%K!=0)]
    pts=a.reshape(-1,3)
    poles=[sites[np.argmax(s*pts[sites,2])] for s in (1,-1)]
    # Global, post-deposition farthest-point sampling, independent of release and joining.
    near=np.max(np.einsum('ij,kj->ik',pts[sites],pts[ends]),axis=1)
    extra=[]
    for _ in turns:
        i=sites[near.argmin()]
        extra.append(i)
        near=np.maximum(near,np.einsum('ij,j->i',pts[sites],pts[i]))
    mid=np.arange(K//2,n,K)
    on_rings=(start[:,None]+mid).ravel()
    assert np.max(np.min(np.abs(pts[on_rings,:2]),axis=1))<1e-10
    return dict(full_mid=np.sort(np.r_[ends,on_rings]),wave=ring,polar=np.sort(np.r_[ring,poles]),
        shift6=np.sort(np.r_[ends,turns-12]),shift12=np.sort(np.r_[ends,turns-24]),
        mixed=np.sort(np.r_[ends,turns-12*((np.arange(len(turns))%2)==1)]),
        spread=np.sort(np.r_[ends,extra]),sparse=np.sort(np.r_[ends,extra[:12]]))

def release(h,m,chosen,fix):
    """Continuity at turns, half-step Laplacian, exact pins. Eliminate free chains."""
    n=K*(len(m)//B)+1
    def number(i,t):return (i%B)*n+(i//B)*K+t
    parent={}
    def find(i):
        while i in parent:
            i=parent[i]
        return i
    for k in chosen:
        c=h.contacts[k]
        u,v=find(number(c.i,c.a)),find(number(c.j,c.b))
        if u!=v: parent[v]=u
    nodes=sorted(set(parent)|set(parent.values()))
    roots=sorted({find(x) for x in nodes})
    idx=dict(zip(roots,range(len(roots))))
    free={x:idx[find(x)] for x in nodes}
    assert not set(fix).intersection(free)
    assert len(fix)==len(set(fix))
    p=flattened(m).reshape(-1,3)
    y=np.zeros_like(p)
    y[fix]=p[fix]
    grid=np.sort(np.array(list(fix)+nodes))
    assert all(r*n in fix and (r+1)*n-1 in fix for r in range(B))
    A=np.zeros((len(roots),len(roots)))
    b=np.zeros((len(roots),3))
    for u,v in zip(grid[:-1],grid[1:]):
        if u//n!=v//n:continue
        w=1./(v-u)
        for r,s in [(u,v),(v,u)]:
            if r in free:
                j=free[r]
                A[j,j]+=w
                if s in free:A[j,free[s]]-=w
                else:b[j]+=w*y[s]
    if roots:
        xx=np.linalg.solve(A,b)
        if np.max(abs(np.einsum('ij,jk->ik',A,xx)-b))>1e-9:raise ArithmeticError('residual')
        y[nodes]=xx[[free[k] for k in nodes]]
    allpts=np.stack([np.interp(np.arange(len(p)),grid,y[grid,j]) for j in range(3)],axis=1)
    result=np.stack([allpts[number(i,0):number(i,K)+1] for i in range(len(m))])
    assert np.max(abs(result[B:,0]-result[:-B,-1]))<1.e-9
    return result

def radial(x,w,bound):
    u=x[:,:-1].reshape(-1,3)
    d=np.diff(x,axis=1).reshape(-1,3)
    a=(d*d).sum(1); b=(d*u).sum(1); c=(u*u).sum(1)-bound**2
    v=np.sqrt(np.maximum(0,b*b-a*c))
    aa=np.maximum(1e-20,a)
    span=np.clip((-b+v)/aa,0,1)-np.clip((-b-v)/aa,0,1)
    return 100*np.sum(w*np.where(a>1e-20,span,c<0))

def sphere_grid(x,w,phase,edges=(2,4,4)):
    """Integrate original (unit-sum) material in equal-volume spherical cells.
    Ordering is radius cubed, azimuth, and z/r. Internal cut points have zero mass.
    """
    nr,na,nz=edges
    u=x[:,:-1].reshape(-1,3)
    d=np.diff(x,axis=1).reshape(-1,3)
    a=np.sum(d*d,axis=1); b=np.sum(u*d,axis=1); c=np.sum(u*u,axis=1)
    z,dz=u[:,2],d[:,2]
    cuts=[np.zeros_like(z),np.ones_like(z)]
    def div(v,k):
        return np.divide(v,k,out=np.zeros_like(v),where=np.abs(k)>1e-15)
    def roots(A,B,C):
        delta=B*B-A*C
        s=np.sqrt(np.maximum(0,delta))
        for sign in (-1,1):
            cuts.append(np.where(delta>=0,div(-B+sign*s,A),0.))
        cuts.append(np.where(np.abs(A)<=1e-15,div(-C,2*B),0.))
    for r in (np.arange(1,nr)/nr)**(1/3):
        roots(a,b,c-r*r)
    for v in np.arange(1,nz/2)*2/nz:
        roots(dz*dz-v*v*a,z*dz-v*v*b,z*z-v*v*c)
    if nz%2:raise ValueError('even polar count required')
    cuts.append(div(-z,dz))
    for theta in phase+np.arange(na//2 if na%2==0 else na)*2*np.pi/na:
        cs,sn=np.cos(theta),np.sin(theta)
        cuts.append(div(u[:,0]*sn-u[:,1]*cs,d[:,1]*cs-d[:,0]*sn))
    ts=np.sort(np.clip(np.column_stack(cuts),0,1),axis=1)
    df=np.diff(ts,axis=1)
    i,j=np.where(df>1.e-13)
    p=u[i]+(ts[i,j]+ts[i,j+1])[:,None]*d[i]/2
    r=np.linalg.norm(p,axis=1)
    ir=np.floor(np.round(nr*r**3,11)).astype(int).clip(0,nr-1)
    ia=np.floor(np.round(na*(np.arctan2(p[:,1],p[:,0])-phase)/(2*np.pi),11)).astype(int)%na
    iz=np.floor(np.round(nz*(1+div(p[:,2],r))/2,11)).astype(int).clip(0,nz-1)
    vals=np.bincount((ir*na+ia)*nz+iz,weights=w[i]*df[i,j],minlength=nr*na*nz)
    assert abs(vals.sum()-1)<1.e-9
    return vals.reshape(nr,na,nz)

def assess(m,x,fix):
    w=np.linalg.norm(np.diff(m,axis=1),axis=-1).ravel()
    w=w/w.sum()
    pts=flattened(m).reshape(-1,3)[fix]
    unique=np.unique(pts.round(10),axis=0)
    hull=ConvexHull(unique)
    dist=-hull.equations[:,3]
    z0=x[:,:-1,2].ravel()
    z1=x[:,1:,2].ravel()
    a,b=np.minimum(z0,z1),np.maximum(z0,z1)
    outside=np.where(b-a>1.e-10,1-np.maximum(0,np.minimum(b,.45)-np.maximum(a,-.45))/np.maximum(1.e-10,b-a),np.abs(a)>.4500000001)
    y=.5*(x[:,:-1]+x[:,1:]).reshape(-1,3)
    d=np.diff(x,axis=1).reshape(-1,3)
    Y=y-np.sum(y*w[:,None],axis=0)
    cov=np.einsum('ij,ik,i->jk',Y,Y,w)+np.einsum('ij,ik,i->jk',d,d,w)/12
    eig=np.linalg.eigvalsh(cov)
    errors=[]
    for phase in np.arange(4)*np.pi/8:
        q=sphere_grid(x,w,phase)
        errors.append(50*np.abs(q-1/q.size).sum())
    return dict(tv=np.mean(errors),tv0=errors[0],tv45=errors[2],fixes=len(fix),unique=len(unique),hull=100*hull.volume/(4*np.pi/3),
         reach=max(0.,dist.min()),outside=100*np.sum(w*outside),core=radial(x,w,.5),
         shell=100-radial(x,w,.8),iso=np.sqrt(eig[0]/eig[2]),
         shrink=100*(1-np.linalg.norm(np.diff(x,axis=1),axis=-1).sum()/np.linalg.norm(np.diff(m,axis=1),axis=-1).sum()))

def run(seed,mode='M',policy='random',variants=None):
    h=walk(seed,'closed',mode,passes=12)
    m=on_mold(h,'sphere')/RS
    ids=dict(random=select(h,.30),no=[],hybrid=hybrid_ids(h))[policy]
    outs={}
    rows=[]
    for name,f in layout(m).items():
        if variants and name not in variants:continue
        x=release(h,m,ids,f)
        assert np.isfinite(x).all()
        if name=='wave':
            np.testing.assert_allclose(x,settle(m[:,[0,-1]],h.contacts,ids),atol=1e-9,rtol=0)
        outs[name]=(x,f)
        rows.append(dict(seed=seed,mode=mode,policy=policy,variant=name,clips=len(ids),**assess(m,x,f)))
    return rows,m,outs


def summarize(df):
    return df.groupby(['mode','policy','variant']).agg(
        n=('seed','size'), constraints=('fixes','mean'), sites=('unique','mean'),
        hull_pct=('hull','mean'), above_band_pct=('outside','mean'),
        uniform_volume_tv=('tv','mean'), isotropy=('iso','mean'),
        outer_shell_pct=('shell','mean'), shortening_pct=('shrink','mean'))


def batch(args):
    seed,mode,policy=args
    return run(seed,mode,policy)[0]

if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    import pandas as pd
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('--n',type=int,default=500)
    p.add_argument('--first',type=int,default=162100)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--checks',action='store_true')
    args=p.parse_args()
    tests=[('M','random')]
    if args.checks:tests.extend([('M','no'),('M','hybrid'),('MaskOld','random')])
    tasks=[(s,m,p) for m,p in tests for s in range(args.first,args.first+args.n)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        df=pd.DataFrame([r for rows in pool.map(batch,tasks,chunksize=5) for r in rows])
    args.dest.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(args.dest,index=False,float_format='%.7f')
    summarize(df).to_csv(args.dest.with_name(args.dest.stem+'_means.csv'),float_format='%.5f')
    print(df.groupby(['mode','policy','variant']).mean(numeric_only=True).iloc[:,2:].round(3).to_string())
