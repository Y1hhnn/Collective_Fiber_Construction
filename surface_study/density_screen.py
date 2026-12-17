"""Design-scale material fractions and a separate projection-resolution check.

Run python3 -m surface_study.density_screen <out> in the repository root. No policy is fit.
The mass proxy is deposited arclength, conserved after the network shortens.
"""
from pathlib import Path
import argparse
import json
from functools import lru_cache
import numpy as np
from .geometry import R, on_mold, walk, hybrid_ids
from .pilot import save, features, solution
from .interaction import EXTRA
from .measure import Sensor

@lru_cache(None)
def weights():
    """Frozen projection-model weights for the A0 measurement check only."""
    path = Path(__file__).with_name('data') / 'cylinder.json'
    return np.asarray(json.loads(path.read_text())['weights'])[:, 1]


GRIDS = ((2,4,4),(3,4,4),(4,4,4),(4,8,8),(8,16,16))
TAU=2*np.pi

def material_grid(mold, released, shape):
    """Integrate conserved material along the released polyline in equal-volume cells.

    Returns amounts in (radius, azimuth, height) order. Shape and threshold have
    no effect on the simulated actions. Coordinates use the unit-area cylinder.
    """
    nr,na,nz=shape
    if min(shape)<1 or mold.shape!=released.shape or released.shape[-1]!=3:
        raise ValueError('Incompatible geometry')
    length=np.linalg.norm(np.diff(mold,axis=1),axis=-1).ravel()
    a=released[:,:-1].reshape(-1,3)/R
    b=released[:,1:].reshape(-1,3)/R
    if not np.all(np.isfinite(released)) or np.max(np.linalg.norm(released[...,:2],axis=-1))>R+1e-9 or np.max(np.abs(released[...,2]))>2.4*R+1e-9:
        raise ValueError('Outside reference domain')
    d=b-a
    cuts=[np.zeros(len(a)),np.ones(len(a))]
    def ratio(x,y):
        return np.divide(x,y,out=np.zeros(len(a)),where=np.abs(y)>1.e-14)
    for z in 4.8*(np.arange(1,nz)/nz-.5):
        cuts.append(ratio(z-a[:,2],d[:,2]))
    for theta in TAU*np.arange(na//2 if na%2==0 else na)/na:
        c,s=np.cos(theta),np.sin(theta)
        cuts.append(ratio(a[:,0]*s-a[:,1]*c,d[:,1]*c-d[:,0]*s))
    x,y=a[:,:2].T
    dx,dy=d[:,:2].T
    A=dx*dx+dy*dy
    B=x*dx+y*dy
    for radius_sq in np.arange(1,nr)/nr:
        disc=B*B-A*(x*x+y*y-radius_sq)
        for sign in (-1,1):
            cuts.append(np.where(disc>=0,ratio(-B+sign*np.sqrt(np.maximum(0,disc)),A),0.))
    cuts=np.sort(np.clip(np.stack(cuts,axis=1),0,1),axis=1)
    dt=np.diff(cuts,axis=1)
    i,j=np.where(dt>0)
    t=cuts[i,j]+dt[i,j]/2
    x,y,z=(a[i]+d[i]*t[:,None]).T
    ir=np.minimum(nr-1,np.floor(np.round((x*x+y*y)*nr,11)).astype(int))
    ia=np.floor(np.round(np.arctan2(y,x)*na/TAU,11)).astype(int)%na
    iz=np.clip(np.floor(np.round((z/4.8+.5)*nz,11)).astype(int),0,nz-1)
    amount=np.bincount((ir*na+ia)*nz+iz,length[i]*dt[i,j],minlength=nr*na*nz)
    if abs(amount.sum()-length.sum())>1.e-9:
        raise ArithmeticError('Lost material')
    return amount.reshape(shape)

def density_error(amount,target_share):
    """100 times total variation. Targets are predeclared mass fractions."""
    q=np.asarray(target_share,dtype=float)
    if (q.shape!=amount.shape or not np.isclose(q.sum(),1.,rtol=0,atol=1.e-9)
        or np.any(q<0) or amount.sum()<=0 or np.any(amount<0) or not np.all(np.isfinite(amount))):
        raise ValueError('Expected positive material and a normalized target')
    return 50*np.abs(amount/amount.sum()-q).sum()

def proxy_segments(xyz,n):
    # Separate *measurement* grid with uniform radial widths and sparse storage.
    # Sample at 24n points per H, then mark occupied bins by a sphere of known radius
    # at the bin center. This lossy reconstruction uses no density multiplicity.
    t=(np.arange(24*n)+.5)/(24*n)*(xyz.shape[1]-1)
    i=np.floor(t).astype(int)
    f=(t-i)[None,:,None]
    x,y,z=(((1-f)*xyz[:,i,:]+f*xyz[:,i+1,:])/R).reshape(-1,3).T
    r=np.clip(np.floor(np.hypot(x,y)*n),0,n-1)
    a=np.floor(np.arctan2(y,x)*6*n/TAU)%(6*n)
    h=np.floor((z/4.8+.5)*5*n)
    keys=np.unique(((r*6*n+a)*5*n+h).astype(np.int64))
    ir=keys//(30*n*n)
    ia=keys//(5*n)%(6*n)
    ih=keys%(5*n)
    rad=(ir+.5)/n
    ang=(ia+.5)*TAU/(6*n)
    centers=R*np.stack([rad*np.cos(ang),rad*np.sin(ang),4.8*((ih+.5)/(5*n)-.5)],axis=1)
    return np.repeat(centers[:,None,:],2,axis=1)

def main(folder):
    folder.mkdir(parents=True,exist_ok=True)
    records,checks=[],[]
    sensor=Sensor('cylinder',128,R)
    for seed in EXTRA:
        h=walk(seed,'periodic','M')
        mold=on_mold(h,'cylinder')
        pj=np.flatnonzero(np.einsum('ij,j->i',features(h,'cylinder'),weights())>0)
        for name,ids in [('none',[]),('hybrid',hybrid_ids(h)),('pj',pj)]:
            xyz,segs=solution(h,mold,ids)
            assert np.max(abs(mold[...,2]-xyz[...,2]))<1.e-10
            for shape in GRIDS:
                m=material_grid(mold,xyz,shape)
                q=m/m.sum()
                d=np.max(np.abs(q.sum(axis=(0,1))-1/shape[2]))
                assert d<1.e-10
                records.append(dict(seed=seed,policy=name,nr=shape[0],nt=shape[1],nz=shape[2],
                      grid='x'.join(map(str,shape)),axial_error=d,empty_pct=100*(q<1.e-12).mean(),
                      inner_pct=100*q[0].sum(),uniform_tv=density_error(m,np.full(shape,1/m.size))))
            if seed<EXTRA.start+10:
                ref=sensor.hits(segs)
                for n in (8,32,128):
                    pred=sensor.hits(proxy_segments(xyz,n))
                    checks.append(dict(seed=seed,policy=name,nr=n,nt=6*n,nz=5*n,
                        ray_disagreement_pct=100*(ref!=pred).mean(),original=100*ref.mean(),rebuilt=100*pred.mean()))
    save(folder,'material_cells',records)
    save(folder,'reconstructed_shade',checks)
    import pandas as pd
    a=pd.DataFrame(records)
    print(a.groupby(['grid','policy'])[['empty_pct','inner_pct','uniform_tv']].mean().round(2))
    print('max axial share error',a.axial_error.max())
    print(pd.DataFrame(checks).groupby('nr')[['ray_disagreement_pct','original','rebuilt']].mean())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    main(p.parse_args().out)
