"""Union coverage by finite normal segments. Compiles helper outside the repository."""
import ctypes as ct
import subprocess
import tempfile
from pathlib import Path
from functools import lru_cache
import numpy as np
from .geometry import samples, family, L, WIDTH

@lru_cache(None)
def backend():
    with tempfile.TemporaryDirectory() as d:
        lib=Path(d)/'dist.so'
        subprocess.run(['c++','-std=c++14','-shared','-fPIC','-O3',str(Path(__file__).with_name('distance.cpp')),'-o',str(lib)],check=True)
        dll=ct.CDLL(str(lib))
    ptr=ct.c_void_p
    for name,ret,args in [('make_tree',ptr,[ct.c_int,ptr]),('destroy_tree',None,[ptr]),('measure',None,[ptr,ct.c_int,ptr,ct.c_double,ptr])]:
        f=getattr(dll,name)
        f.argtypes=args
        f.restype=ret
    return dll

class Sensor:
    def __init__(self,g,n,depth=L):
        self.n=n
        self.g=g
        self.depth=depth
        p,d,a,ids=samples(g,n)
        self.ids=ids.ravel()
        self.w=a.ravel()
        self.areas=np.bincount(self.ids,self.w)
        self.rays=np.ascontiguousarray(np.stack((p-depth*d,p+(depth if family(g)=='open' else 0.)*d),axis=2))
        self.lib=backend()
        self.tree=self.lib.make_tree(n,self.rays.ctypes.data)
    def __del__(self):
        if getattr(self,'tree',None):
            self.lib.destroy_tree(self.tree)
    def hits(self,segs,width=WIDTH):
        lines=np.require(segs,dtype=np.float64, requirements='C')
        if lines.ndim!=3 or lines.shape[1:]!=(2,3):
            raise ValueError('Need segments with shape (N,2,3)')
        out=np.zeros(self.n*self.n,dtype=np.uint8)
        self.lib.measure(self.tree,len(lines),lines.ctypes.data,width/2,out.ctypes.data)
        return out
    def __call__(self,segs):
        return np.bincount(self.ids,self.w*self.hits(segs))/self.areas
