"""CPU-only finite parameter copies and local response decisions; no model API."""
import math
import numpy as np
from utils.c010_es_owned_process import require

OBS=('range','jerk_left','jerk_right','jerk_right_hand','arm_pose')
BLOCKS=('DC','AC')
SHAPES=((24,65),(24,64))


def points(theta,gradient,epsilon):
    require(type(epsilon) is float and epsilon==1/1024,'One fixed numerical radius')
    require(len(theta)==len(gradient)==2,'Two explicit parameter blocks')
    for q,g,shape in zip(theta,gradient,SHAPES):
        require(q.shape==g.shape==shape and q.dtype==np.float32
            and np.isfinite(q).all() and np.isfinite(g).all(),'Actual finite FP32 baseline and derivative blocks')
    norm=math.sqrt(math.fsum(float(a)*float(a) for g in gradient for a in g.flat))
    require(norm>0,'Nonzero saved range direction')
    direction=tuple(-g.astype(np.float64)/norm for g in gradient)
    result={'baseline':tuple(q.copy() for q in theta)}
    for name,sign in [('plus',1),('minus',-1)]:
        result[name]=tuple((q.astype(np.float64)+sign*epsilon*d).astype(np.float32) for q,d in zip(theta,direction))
    delta={name:tuple(q.astype(np.float64)-b.astype(np.float64) for q,b in zip(qs,theta)) for name,qs in result.items()}
    return result,delta,direction


def predictions(gradients,deltas):
    require(tuple(gradients)==OBS and set(deltas)=={'baseline','plus','minus'},'Fixed metric and point identities')
    return {point:{name:math.fsum(float(g)*float(d) for gg,dd in zip(gradients[name],delta) for g,d in zip(gg.flat,dd.flat))
        for name in OBS} for point,delta in deltas.items()}


def decide(values,predicted,gate):
    """Numerical gate only; capture identity/protection/state/resource proof is external."""
    require(set(values)==set(predicted)=={'baseline','plus','minus'},'All three full points required')
    for table in (values,predicted):
        require(all(set(row)==set(OBS) and all(math.isfinite(v) for v in row.values()) for row in table.values()),'Five finite scalars per point')
    require(all(v>=0 for row in values.values() for v in row.values()),'Nonnegative physical errors')
    rows={}
    for name in OBS:
        base=values['baseline'][name]
        tau=gate['tau_absolute']+gate['tau_relative']*abs(base)
        change=values['plus'][name]-base
        span=values['plus'][name]-values['minus'][name]
        linear_span=predicted['plus'][name]-predicted['minus'][name]
        limit=2*tau+gate['central_remainder_relative']*abs(linear_span)
        rows[name]=dict(tau=tau,plus_change=change,central_observed_span=span,central_predicted_span=linear_span,
            central_remainder=span-linear_span,central_remainder_limit=limit,
            central_resolved=abs(linear_span)>gate['span_resolution_factor']*2*tau,
            central_consistent=abs(span-linear_span)<=limit,plus_worse=change>tau)
    regression=any(v['plus_worse'] for v in rows.values())
    resolved=all(v['central_resolved'] for v in rows.values())
    consistent=all(v['central_consistent'] for v in rows.values())
    range_down=rows['range']['plus_change'] < -rows['range']['tau']
    status=('REGRESSION_STOP' if regression else 'INCONCLUSIVE_PREDICTION_UNRESOLVED' if not resolved
        else 'INCONCLUSIVE_NONLINEAR_RESPONSE' if not consistent else 'FINITE_LOCAL_SUPPORTED' if range_down
        else 'INCONCLUSIVE_RANGE_RESPONSE_TOO_SMALL')
    return dict(status=status,rows=rows,range_down=range_down,costs_not_worse=not any(rows[k]['plus_worse'] for k in OBS[1:]),
        central_resolved=resolved,central_consistent=consistent,quality_evaluated=False,training_admitted=False)
