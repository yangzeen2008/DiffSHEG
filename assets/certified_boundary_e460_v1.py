# coding: utf-8
"""Conservative binary64 readback of exact original slacks; no tolerance or solve."""
from fractions import Fraction as F
from decimal import Decimal as D
import math

def down(value):
    """Greatest binary64 not exceeding this exact rational, including signed zero."""
    v=float(value)
    if not math.isfinite(v):raise RuntimeError('Finite exact slack required')
    if F(v)>value:v=math.nextafter(v,-math.inf)
    if not math.isfinite(v) or F(v)>value:raise RuntimeError('Conservative slack conversion failed')
    return v

def all_slacks(model,values,primitive_scales,OR_scales):
    result=[]
    for i,row in enumerate(model['primitive_rows']):
        scale=F(float(primitive_scales[i]));upper=(F(D(row['upper_exact']))-values[i])*scale;lower=(values[i]-F(D(row['lower_exact'])))*scale
        result.extend([(2*i,upper,down(upper)),(2*i+1,lower,down(lower))])
    for k,g in enumerate(model['existential_obligations']):
        vs=[values[i] for i in g['candidate_primitive_indices']];ge=g['operator']=='some_cell_ge';extreme=(max if ge else min)(vs);bound=F(D(g['bound_exact']));slack=(extreme-bound if ge else bound-extreme)*F(float(OR_scales[k]))
        result.append((11970+k,slack,down(slack)))
    if len(result)!=11977:raise RuntimeError('All original11977 slacks required')
    return result

def upper_common_slack_bound(model,primitive_scales):
    """Any s_upper>=t and s_lower>=t imply 2t<=original scaled interval width."""
    return min((F(D(row['upper_exact']))-F(D(row['lower_exact'])))*F(float(primitive_scales[i]))/2 for i,row in enumerate(model['primitive_rows']))
