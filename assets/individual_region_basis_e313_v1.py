"""Exact linear bookkeeping for individual regions, without model execution."""
from assets.individual_activity_intervals_e310_v1 import KEYS,GROUPS
KNOWN='left_fingers/0:60'
def define_basis(interval_rows):
    rows={r['key']:r for r in interval_rows}
    if set(rows)!=set(KEYS):raise ValueError('All42 real anchor interval rows required')
    weights={k:float(rows[k]['aggregate_merit_weight']) for k in KEYS}
    # Fixed canonical selection. Coefficients are the old physical chain rule.
    pivots={g:next(k for k in KEYS if k.startswith(g+'/') and k!=KNOWN and weights[k]!=0.) for g in GROUPS}
    direct=[k for k in KEYS if k!=KNOWN and k not in pivots.values()]
    if len(direct)!=35 or len(set(pivots.values()))!=6:raise ValueError('Fixed35 direct plus6 derived plus1 known partition')
    basis=['merit:'+g for g in GROUPS]+['individual:'+KNOWN]+['individual:'+k for k in direct]
    coefficients={}
    for k in KEYS:
        if k==KNOWN or k in direct:coefficients[k]={'individual:'+k:1.}
        else:
            g=k.split('/')[0];w=weights[k];terms={'merit:'+g:1./w}
            terms.update({'individual:'+j:-weights[j]/w for j in KEYS if j.startswith(g+'/') and j!=k and weights[j]!=0.})
            coefficients[k]=terms
    return dict(region_order=list(KEYS),groups=list(GROUPS),known_region=KNOWN,
        weights=weights,pivots=pivots,direct_regions=direct,basis_order=basis,row_coefficients=coefficients,
        formula='a_p=(m_g-sum_nonpivot w_j*a_j)/w_p',pivot_rule='First canonical nonzero old merit coefficient excluding known region',
        no_gradient_norm_based_selection=True,no_parameter_projection=True)
def coefficient_matrices(spec,np):
    B=np.zeros((42,42),dtype=np.float64);index={k:i for i,k in enumerate(KEYS)}
    for i,g in enumerate(GROUPS):
        for k,w in spec['weights'].items():
            if k.startswith(g+'/'):B[i,index[k]]=w
    for i,label in enumerate(spec['basis_order'][6:],6):B[i,index[label.split(':',1)[1]]]=1.
    C=np.zeros((42,42),dtype=np.float64);basis_index={k:i for i,k in enumerate(spec['basis_order'])}
    for i,k in enumerate(KEYS):
        for label,value in spec['row_coefficients'][k].items():C[i,basis_index[label]]=value
    return B,C
def recover_chunk(key,spec,values,np):
    terms=spec['row_coefficients'][key];shape=None;result=None
    for label,coefficient in terms.items():
        value=values[label]
        if value.dtype!=np.float64 or not np.isfinite(value).all():raise ValueError('Actual finite Float64 basis coordinate chunk')
        if shape is None:shape=value.shape;result=np.zeros_like(value)
        if value.shape!=shape:raise ValueError('Every basis chunk shares the exact coordinate span')
        result+=coefficient*value
    return result
