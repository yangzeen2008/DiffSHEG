"""One closed-form inward correction under a fixed derivative-retention budget."""
import math
import numpy as np
from utils.c010_es_owned_process import require


def select(direction,normals,metrics,retention=.99):
    d=np.asarray(direction,dtype=np.float64);c=np.asarray(normals,dtype=np.float64)
    require(d.ndim==1 and c.shape==(2,len(d)) and np.isfinite(c).all() and abs(np.linalg.norm(d)-1)<1e-12,'One saved unit direction and two true normals')
    require(retention==.99 and len(metrics)==5,'Fixed99percent five-metric derivative budget')
    n=c/np.linalg.norm(c,axis=1)[:,None];v=-n.sum(axis=0)
    require(abs(float(d@v))<1e-12 and np.all(c@v<0),'Joint tangent and strictly inward ray')
    split=math.sqrt(retention);bounds={};before={}
    for name,g in metrics.items():
        g=np.asarray(g,dtype=np.float64);require(g.shape==d.shape and np.isfinite(g).all(),'Same full finite parameter coordinates')
        a=-float(g@d);b=float(g@v);require(a>0,'Original five descent signs')
        before[name]=-a
        if b>0:bounds[name]=(1-split)*a/b
    norm_bound=math.sqrt((1/retention-1)/float(v@v))
    bounds['normalization']=norm_bound;kappa=min(bounds.values())
    require(kappa>0 and np.isfinite(kappa),'One positive closed-form coefficient')
    raw=d+kappa*v;norm=float(np.linalg.norm(raw));candidate=raw/norm
    after={name:float(np.asarray(g,dtype=np.float64)@candidate) for name,g in metrics.items()}
    fractions={name:after[name]/before[name] for name in metrics}
    require(min(fractions.values())>=retention-1e-12 and np.all(c@candidate<0),'All five budgets and both strict cost slopes')
    return candidate,dict(retention_budget=retention,multiplicative_budget_split=split,
        formula='kappa=min((1-sqrt(.99))*(-g.dot(d))/(g.dot(v)) for g.dot(v)>0, sqrt((1/.99-1)/v.dot(v))); v=-(n_right+n_left); normalize once',
        coefficient_bounds=bounds,selected_kappa=kappa,limiting_budget=min(bounds,key=bounds.get),raw_norm=norm,
        original_unit_slopes=before,interior_unit_slopes=after,retained_slope_fractions=fractions,
        constrained_cost_unit_slopes=(c@candidate).tolist(),coefficient_candidates_evaluated=1,coefficient_scan=False,
        finite_margin_guaranteed=False,training_admitted=False)
