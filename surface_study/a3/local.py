"""Local action features and frozen inference. No simulator state or global solver."""
from dataclasses import dataclass
from math import copysign

from fiber.task import W, H


def offset(x, origin):
    return (x-origin+W//2)%W-W//2


def steer(slot, band, step, lap, anchor, home, pref, seen, signs):
    """Candidate-local demand, own state, and positions of completed traces."""
    a = offset(slot,anchor)
    h = offset(slot,home)
    t = step/H
    end = float(band < 6 or band >= 18)
    left = signs[((slot-1)%W)//9][band//6]
    right = signs[slot//9][band//6]
    grad = right-left
    level = (left+right)/2
    balance = sum(1 if q>slot else -1 for q in seen)
    side = sum(int(2*(q-slot)) for q in seen)
    local = seen.count(slot+.5)-seen.count(slot-.5)
    turn = 0 if a==0 else copysign(1,a)
    edge = (slot%9)-4
    # Terms odd under reversal encourage left/right symmetry.
    return (a,h,pref,turn,edge,balance,side,local,grad,level*turn,level*a,
            level*balance,level*edge,t*a,t*turn,t*pref,t*balance,lap*a,lap*balance,
            end*a,end*balance,len(seen)*a,len(seen)*pref,a*abs(a),edge*abs(a),
            grad*t,grad*len(seen),pref*abs(a),balance*abs(a),turn*abs(h))


def fasten(u, band, step, lap, slope, count, anchor, home, signs):
    """A completed crossing. Only the depositing robot's state and local trace count."""
    q = signs[u//9][band//6]
    a = offset(u+.5,anchor)
    h = offset(u+.5,home)
    edge = abs(u%9-4)
    mid = abs(step+.5-H/2)
    end = float(band < 6 or band >= 18)
    return (q,abs(q),edge,mid,end,lap,step,count,abs(a),abs(h),a*slope,h*slope,
            a*a,h*h,mid*mid,count*count,q*abs(a),q*edge,q*count,q*end,
            q*mid,mid*abs(a),count*abs(a),end*count,lap*count,lap*abs(a),
            mid*count,lap*end,end*abs(a),a*h)


@dataclass(frozen=True)
class Policy:
    weights: tuple
    intercept: float
    threshold: float

    def predict(self,x):
        if len(x)!=len(self.weights):
            raise ValueError('Wrong feature dimension')
        return self.intercept+sum(w*v for w,v in zip(self.weights,x))

    def act(self,x,default,first,second):
        y = self.predict(x)
        return default if abs(y)<=self.threshold else (first if y<0 else second)
