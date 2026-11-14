"""CPU-only necessary contracts for v5 20-prefix/10-commit/4-lookahead arrays.

No smoothing, inference, cache access or candidate repair. History consistency
is necessary for an own-history rollout claim, but cannot prove a model ran.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def validate(windows):
    values=np.asarray(windows)
    if values.ndim!=4 or values.shape[0]<1 or values.shape[1]<2 or values.shape[2:]!=(34,192):
        raise ValueError('Expected nonempty [clips, windows>=2, 34, 192].')
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite window values.')
    return values


def committed_sequence(windows):
    values=validate(windows)
    return values[:,:,20:30].reshape(values.shape[0],10*values.shape[1],192).copy()


def history_contract(windows):
    values=validate(windows)
    actual=values[:,1:,:20]
    expected=values[:,:-1,10:30]
    equal=np.all(actual==expected,axis=(2,3))
    return {'status':'PASS' if equal.all() else 'SELF_HISTORY_MISMATCH',
            'edges':int(equal.size),'exact_edges':int(equal.sum()),
            'mismatched_edges':int((~equal).sum()),
            'max_abs_normalized':float(np.max(np.abs(actual.astype(np.float64)-expected.astype(np.float64)))),
            'edge_max_abs_normalized':np.max(np.abs(actual.astype(np.float64)-expected.astype(np.float64)),axis=(2,3)).tolist()}


def require_self_history(windows):
    result=history_contract(windows)
    if result['status']!='PASS':
        raise ValueError(f"SELF_HISTORY_MISMATCH: {result['mismatched_edges']}/{result['edges']} edges; not an own-history rollout.")
    return result


def boundary_supports(windows):
    """Return six physical frames per boundary, local vs actually emitted."""
    values=validate(windows)
    emitted=committed_sequence(values)
    physical=np.stack([emitted[:,b-3:b+3] for b in range(10,emitted.shape[1],10)],axis=1)
    return values[:,1:,17:23].copy(),physical


def rotations(values,bank):
    values=np.asarray(values,dtype=np.float64)
    raw=values[...,:141]*np.maximum(bank['aa_std'],.01)+bank['aa_mean']
    return Rotation.from_rotvec(raw.reshape(-1,3)).as_quat().reshape(*values.shape[:-1],47,4)


def relative(q0,q1):
    q0,q1=np.broadcast_arrays(q0,q1)
    r=Rotation.from_quat(q0.reshape(-1,4)).inv()*Rotation.from_quat(q1.reshape(-1,4))
    return np.rad2deg(r.as_rotvec()).reshape(*q0.shape[:-1],3)


def rms(values,angle=False):
    values=np.asarray(values,dtype=np.float64)
    return float(np.sqrt(np.mean(np.sum(values*values,axis=-1) if angle else values*values)))


def boundary_metrics(support,truth,bank,ids):
    p,g=rotations(support,bank),rotations(truth,bank)
    pv,gv=[relative(q[...,:-1,:,:],q[...,1:,:,:])[...,ids,:] for q in (p,g)]
    pj,gj=[np.diff(v,n=2,axis=-3) for v in (pv,gv)]
    return {'entry_angle_rms_deg':rms(pv[...,2,:,:],True),
            'gt_entry_angle_rms_deg':rms(gv[...,2,:,:],True),
            'jerk':rms(pj),'gt_jerk':rms(gj),'jerk_ratio':rms(pj)/max(rms(gj),1e-12),
            'matched_jerk_error':rms(pj-gj)}


def sequence_metrics(windows,target,bank,ids):
    p,g=[rotations(committed_sequence(x),bank) for x in (windows,target)]
    pv,gv=[relative(q[:,:-1],q[:,1:])[...,ids,:] for q in (p,g)]
    pj,gj=[np.diff(v,n=2,axis=1) for v in (pv,gv)]
    err=relative(g,p)[...,ids,:]
    # All 157 third-order stencils partition into 112 within-window and 45
    # boundary-crossing stencils for W=16; generalize by modulo 10.
    start=np.arange(pj.shape[1]);inside=(start%10)<=6
    return {'frames_per_clip':int(p.shape[1]),'velocity_stencils_per_clip':int(pv.shape[1]),
            'jerk_stencils_per_clip':int(pj.shape[1]),
            'interior_jerk_stencils_per_clip':int(inside.sum()),
            'boundary_jerk_stencils_per_clip':int((~inside).sum()),
            'pose_rms_deg':rms(err,True),'speed':rms(pv),'gt_speed':rms(gv),
            'speed_ratio':rms(pv)/max(rms(gv),1e-12),
            'jerk':rms(pj),'gt_jerk':rms(gj),'jerk_ratio':rms(pj)/max(rms(gj),1e-12),
            'matched_jerk_error':rms(pj-gj),
            'interior_jerk':rms(pj[:,inside]),'boundary_jerk':rms(pj[:,~inside])}


def activity_energy(base,changed,bank,ids):
    """Exact finite-vector energy identity, not a causal effect decomposition."""
    p,y=rotations(base,bank),rotations(changed,bank)
    supports={
        'speed':(relative(p[:,:,20:29],p[:,:,21:30])[...,ids,:],relative(y[:,:,20:29],y[:,:,21:30])[...,ids,:]),
        'excursion':(relative(p[:,:,20:21],p[:,:,20:30])[...,ids,:],relative(y[:,:,20:21],y[:,:,20:30])[...,ids,:])}
    rows={}
    for name,(v,u) in supports.items():
        delta=u-v
        # Match component RMS for speed and angle RMS for excursion.
        reduction=(lambda z:float(np.mean(np.sum(z,axis=-1)))) if name=='excursion' else (lambda z:float(np.mean(z)))
        before,after=reduction(v*v),reduction(u*u)
        cross=reduction(2*v*delta); added=reduction(delta*delta)
        np.testing.assert_allclose(after-before,cross+added,atol=1e-9,rtol=1e-9)
        rows[name]={'before_squared_rms':before,'after_squared_rms':after,
                    'energy_change':after-before,'cross_term':cross,'added_term':added}
    return rows
