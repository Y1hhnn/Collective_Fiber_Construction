"""Within-geometry experiments and paired reruns after imposing motion constraints."""
from functools import lru_cache
from hashlib import sha256
import json
import numpy as np
from ..geometry import walk, on_mold, panel
from ..a1.model import TARGETS, evaluate, check_path, reactive, targets, clip_ids
from ..a3.local import steer, fasten
from ..a3.rollout import rejoin
from ..a3.trials import event, coupled_rj
from ..joining_rate import coins
from .common import ROOT, PASSES, policies, sphere_field
from .motion import Stopped


@lru_cache(None)
def design(shape):
    if shape=='cylinder':
        return targets()
    if shape!='sphere':
        raise ValueError('Unexpected domain')
    fields = json.loads((ROOT/'sphere.json').read_text())['targets']
    q = np.array([fields[k] for k in TARGETS])
    np.testing.assert_allclose(q.sum((1,2,3)),1,atol=1e-10)
    if np.min(q)<0 or not np.array_equal(np.sign(q[:,0]-q[0,0]),np.sign(targets()[:,0]-targets()[0,0])):
        raise ValueError('Design modulation mismatch')
    return q


def origin(slot,x,ref):
    # Saturate displacement at the last signed cylinder offset before wraparound.
    return slot-max(-17,min(17,x-ref))


class Meridian:
    """Adapt the lateral chart to polar cosine, with the current quadrant as longitude."""
    def __init__(self,rule,model):
        self.rule,self.model = rule,model
        self.views = [tuple((value,)*4 for value in row) for row in rule.contrast]

    def bonus(self,page,anchor,x,s):
        level = self.rule.contrast[page][min(x,x+s)//6]
        return self.rule.gain*level*(abs(x+s-anchor)-abs(x-anchor))

    def route(self,page,p,r,x,anchor,home,pref,seen,default):
        if self.model is None:
            return default
        # Map each six-slot band into nine slots while retaining native sensor distances.
        v = 3*x//2
        f = steer(v,r,r,p,origin(v,x,anchor),origin(v,x,home),pref,
                  tuple(q+v-x for q in seen),self.views[page])
        return self.model.act(f,default,-1,1)

    def clip(self,h,c):
        v = int((c.u+.5)*1.5)
        x = c.u+.5
        a = origin(v+.5,x,int(h.uv[c.i,0,0]))
        b = origin(v+.5,x,int(h.uv[c.i%4,0,0]))
        return fasten(v,c.v,c.a//2,c.i//4,c.slope,c.count,a,b,
                      self.views[panel(c.i,'meridians')])


def spherical_ids(c,h,rule,adapter,pj):
    # Preserve common uniforms for shared contact addresses, as in A3.
    import random
    shared = dict(zip(map(event,c.contacts),coins(c)))
    rj,chosen = [],[]
    for n,v in enumerate(h.contacts):
        page = panel(v.i,'meridians')
        if panel(v.j,'meridians')!=page:
            raise ValueError('Cross-quadrant contact')
        u = shared.get(event(v))
        if u is None:
            key = ((v.i*49+v.a)*48+v.j)*49+v.b
            u = random.Random((31_000_000+h.seed)*10_000_000+key).random()
        base = u < .3*(1+rule.contrast[page][v.u//6])
        if base:
            rj.append(n)
        if pj.act(adapter.clip(h,v),base,True,False):
            chosen.append(n)
    return rj,chosen


def suite(seed,shape,platform,engine=None):
    gain,model = policies()
    sphere = shape=='sphere'
    if sphere and (platform!='mobile' or engine is not None):
        raise ValueError('The sphere has no fixed-workspace or hardware interpretation')
    fam = 'meridians' if sphere else 'periodic'
    records,fields,tracks = [],[],{}
    for key,pattern in [('A',None),('B',None)]+[(k,t) for t in TARGETS for k in ('C','D')]:
        mode = 'MaskOld' if key=='A' else 'M'
        move = engine() if engine else None
        rule = reactive(pattern,gain) if pattern else None
        adapter,choose = None,None
        if sphere and rule:
            adapter = Meridian(rule,model['PR'] if key=='D' else None)
        elif key=='D':
            def choose(i,p,r,x,band,anchor,home,pref,seen,default):
                features = steer(x,band,r,p,anchor,home,pref,seen,rule.contrast)
                return model['PR'].act(features,default,-1,1)
        conditions = {'C':'CE','D':'DF'}.get(key,key)
        try:
            h = walk(seed,fam,mode,passes=PASSES,platform=platform,chart=adapter,
                     bonus=None if sphere else rule,choose=choose,motion=move)
            if not sphere:
                check_path(h,platform,PASSES)
            status = 'complete'
        except Stopped as exc:
            h,status = None,str(exc)
        if key=='C':
            reference = h
        details = move.report() if move else {}
        if move:
            tracks[key+'_'+(pattern or 'blind')] = move.history
        if h is not None:
            mold = None if sphere else on_mold(h,'cylinder')
            source = reference if key=='D' and reference is not None else h
            if not rule:
                groups = [clip_ids(h,'random')]
            elif sphere:
                groups = spherical_ids(source,h,rule,adapter,model['PJ'])
            else:
                rj = coupled_rj(source,h,rule.contrast)
                groups = [rj,rejoin(h,rule.contrast,rj,model['PJ'])]
        for j,name in enumerate(conditions):
            item = dict(seed=seed,geometry=shape,platform=platform,condition=name,
                        target=pattern or 'blind',status=status,**details)
            if h is None:
                fields.append(np.full((2,4,4),np.nan))
            else:
                ids = groups[j]
                if sphere:
                    field,extra = sphere_field(h,ids)
                else:
                    field = evaluate(h,mold,ids)[1]
                    extra = dict(length=np.linalg.norm(np.diff(mold,axis=1),axis=2).sum())
                fields.append(field)
                item.update(**extra,clips=len(ids),crossings=len(h.contacts),
                            clips_per_length=len(ids)/extra['length'],
                            path=sha256(h.uv.astype('<i2').tobytes()).hexdigest())
            records.append(item)
    return records,np.asarray(fields),tracks
