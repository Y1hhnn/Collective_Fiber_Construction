"""A4 inputs are immutable. A5 uses fresh, non-overlapping seed blocks."""
from pathlib import Path
import json
from functools import lru_cache
import numpy as np
from ..a1.validate import protocol
from ..a4.simulate import inputs
from ..geometry import B,H,K,walk,on_mold,RS,settle
from ..joining_rate import select
from ..sphere_anchors import sphere_grid,radial

ROOT = Path(__file__).parent
DATA = ROOT.parent/'data/a5'
PASSES = 12
PAIRS = (('A','B'),('C','D'),('C','E'),('C','F'))


@lru_cache(None)
def seeds(part):
    blocks = json.loads((ROOT/'protocol.json').read_text())['seeds_inclusive']
    taken = set()
    for a,b in [*protocol()['seed_ranges_inclusive'].values(),*blocks.values()]:
        for shift in (0,91301,400000,800000,1200000,1600000,2000000,2400000,2300000):
            group = set(range(a+shift,b+1+shift))
            if not group or taken & group:
                raise ValueError('Overlapping A1–A5 seed tapes')
            taken.update(group)
    a,b = blocks[part]
    return range(a,b+1)


@lru_cache(None)
def policies():
    _,_,gain,model = inputs()
    return gain,model


def sphere_field(h,ids):
    m = on_mold(h,'meridians')/RS
    if m.shape!=(B*PASSES,K+1,3) or not np.allclose(m[B:,0],m[:-B,-1],atol=1e-10):
        raise ValueError('Broken sphere seam')
    ends = m[:,[0,-1]]
    axes = np.argmin(abs(ends[:,:,:2]),axis=2)
    if ((axes[:,0]==axes[:,1]).any() or np.max(abs(ends[:,:,:2]).min(2))>1e-10
            or not np.allclose(np.linalg.norm(m,axis=2),1,rtol=0,atol=1e-10)):
        raise ValueError('Off-ring endpoints or invalid radius')
    x = settle(ends,h.contacts,ids,audit=True)
    if (not np.isfinite(x).all() or np.linalg.norm(x,axis=2).max()>1+1e-10
            or not np.allclose(x[:,[0,-1]],ends,rtol=0,atol=1e-10)):
        raise ValueError('Material escaped convex domain or pins moved')
    # The ball is convex and every segment endpoint is inside. Outside mass is zero.
    lengths = np.linalg.norm(np.diff(m,axis=1),axis=2).ravel()
    weights = lengths/lengths.sum()
    mass = sphere_grid(x,weights,0.)
    if not np.isclose(mass[0].sum()*100,radial(x,weights,.5**(1/3)),atol=1e-7,rtol=0):
        raise ValueError('Radial integrals disagree')
    return mass,dict(core_pct=radial(x,weights,.5),length=lengths.sum()*RS)
