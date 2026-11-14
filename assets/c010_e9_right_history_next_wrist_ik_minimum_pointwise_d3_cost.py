"""Bound the minimum worst endpoint D3 increase at fixed amplitude recovery."""

import os
from pathlib import Path
import time

from assets import c010_e9_right_history_next_wrist_ik_coordination_proxy_sensitivity as prior

pair, med, admission = prior.pair, prior.med, prior.admission
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_pointwise_and_robust_d3_bound_LOCAL_20261113_v2/final_state.json'
SOURCE_SHA = 'c95c465d8e02e344fd5580259a25e66f5199a5091ffbe0076e381f24c6ec7bc0'
PRIOR_CODE_SHA = '98bfb01e85cb0d9c4c26f1502c54d9ae6a1ac83fd71162a8db929d5bc069d5db'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_minimum_pointwise_d3_cost_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_MINIMUM_POINTWISE_D3_COST'
LIMIT = 45
GAIN_GATE = .016839
TARGET_D3 = dict(path='logs/c010_fm_e9_right_history_world_wrist_d3_LOCAL_20261113_v1/result.json',
                 bytes=4317, sha256='7e36e8adc9dbc832f25d0e44677cebe56d6924bc1e984a3d7c2b2bec506f596f')


def analyze(original, control, candidate, mean, std, skeleton, deps, dt, target_upper):
    from scipy.optimize import minimize, nnls

    np, fk = deps['np'], deps['fk']
    frames = list(prior.prior.FRAMES)
    node = skeleton['joint_nodes'][deps['names'].index('RHand')]
    base, four, old = [fk((motion[:, :141].astype(np.float64)*std+mean).reshape(60,47,3), skeleton)[2][:,node]*100
                       for motion in (original,control,candidate)]
    basis = np.zeros((60,3,12))
    basis[frames] = np.eye(12).reshape(4,3,12)
    ref = (four-base)[frames].ravel()
    zold = (old-base)[frames].ravel()
    i,j = (x+40 for x in np.triu_indices(10,1))
    A = (basis[j]-basis[i]).reshape(-1,12)/np.sqrt(len(i))
    a = (base[j]-base[i]).ravel()/np.sqrt(len(i))
    def amplitude(z):
        v = a+A@z
        return float(v@v), 2*v@A

    def derivative(value):
        return np.diff(value, n=3, axis=0)/(100*dt**3)

    L = derivative(basis)
    active = np.any(L != 0, axis=(1,2))
    support = deps['support']('cold_start',3)
    ends = support['endpoints'].numpy()
    pair.require(ends[active].tolist() == list(range(43,50)) and
                 np.all(support['masks']['interior'].numpy()[active]), 'Seven frozen interior stencils')
    d = derivative(four)[active]
    L = L[active]
    cap = .2
    count = int(support['masks']['interior'].sum())
    pair.require(count == 48, 'Frozen segment norm support')
    radius = target_upper * np.sqrt(count)
    norms = np.linalg.norm(d,axis=1)
    rms = np.sqrt(amplitude(ref)[0])
    threshold = (rms-GAIN_GATE)**2

    def robust(step):
        return float(((step*(2*d+step)).sum() + 2*radius*np.linalg.norm(step))/count)

    def values(x):
        z,t = x[:-1],x[-1]
        step = L@(z-ref)
        ball = np.square(z.reshape(4,3)).sum(axis=1)/cap**2-1
        costs = np.linalg.norm(d+step,axis=1)-norms
        return np.r_[ball, robust(step)/500, amplitude(z)[0]-threshold, costs-t]

    def jacobian(x):
        z = x[:-1]
        step = L@(z-ref)
        ball = 2*np.einsum('ij,ijk->ik',z.reshape(4,3),basis[frames])/cap**2
        dnew = d+step
        cost = np.einsum('ij,ijk->ik',dnew/np.linalg.norm(dnew,axis=1)[:,None],L)
        rg = 2*dnew
        if np.linalg.norm(step):
            rg = rg+2*radius*step/np.linalg.norm(step)
        rob = np.einsum('ij,ijk->k',rg,L)/(500*count)
        return np.column_stack((np.vstack((ball,rob,amplitude(z)[1],cost)), np.r_[np.zeros(6),-np.ones(7)]))

    t0 = float((np.linalg.norm(d+L@(zold-ref),axis=1)-norms).max())
    initial = np.r_[zold,t0]
    pair.require(np.max(values(initial))<=1e-10 and abs(t0-2.348894929)<1e-8, 'Feasible v973 starting point')
    obj_grad = np.r_[np.zeros(12),1.]
    fit = minimize(lambda x:float(x[-1]),initial,jac=lambda x:obj_grad,method='SLSQP',
        constraints=({'type':'ineq','fun':lambda x:-values(x),'jac':lambda x:-jacobian(x)},),
        options={'maxiter':120,'ftol':1e-12})
    x = fit.x
    pair.require(np.isfinite(x).all(), 'Finite epigraph solution')
    h,J = values(x),jacobian(x)
    near = h >= -1e-6
    weights = np.zeros(len(h))
    weights[near], _ = nnls(J[near].T,-obj_grad,maxiter=120)
    pair.require(weights[6:].sum()>0, 'Positive endpoint weights')
    weights /= weights[6:].sum()
    # Normalize endpoint weights to cancel the epigraph variable exactly.
    grad = weights@J[:,:12]
    lower = x[-1]+weights@h-grad@x[:-1]-cap*np.linalg.norm(grad.reshape(4,3),axis=1).sum()-1e-8

    for fraction in (1.,.999999,.9999,.99,.9,.5,0.):
        z = zold+fraction*(x[:-1]-zold)
        edited = base+basis@z
        dnew = derivative(edited)[active]
        gain = rms-np.sqrt(amplitude(z)[0])
        up = robust(dnew-d)
        if np.linalg.norm(z.reshape(4,3),axis=1).max()<=cap and gain>=GAIN_GATE and up<=0:
            break
    else:
        raise RuntimeError('No directly feasible replay')
    delta = np.linalg.norm(dnew,axis=1)-norms
    upper = float(delta.max())
    pair.require(0<lower<=upper and upper-lower<1e-4, 'Positive, tight global endpoint cost bound')
    pair.require(np.max(np.abs(derivative(edited)[~active]-derivative(four)[~active]))<1e-9, 'Outside support unchanged')
    center = float((np.square(dnew).sum()-np.square(d).sum())/count)
    def amplitude_stats(track, start, stop):
        p,q = (v+start for v in np.triu_indices(stop-start,1))
        distances = np.linalg.norm(track[q]-track[p],axis=1)
        return [float(np.sqrt(np.square(distances).mean())),float(distances.max())]

    return dict(case='04000/1234', cost_bracket_m_s3=[float(lower),upper], gain_gate_cm=GAIN_GATE,
        witness_gain_cm=float(gain), witness_d3_target_bounds_m2_s6=[2*center-up,up],
        endpoints=ends[active].tolist(), witness_d3_norm_delta_m_s3=delta.tolist(),
        witness_frame_shifts_cm=z.reshape(4,3).tolist(), max_frame_shift_cm=float(np.linalg.norm(z.reshape(4,3),axis=1).max()),
        old_worst_d3_delta_m_s3=t0, amplitude={name:[amplitude_stats(track,lo,hi) for track in (four,old,edited)]
                  for name,(lo,hi) in prior.WINDOWS.items()},
        solver_success=bool(fit.success), solver_iterations=int(fit.nit), multipliers=weights.tolist(),
        witness_fraction=fraction, max_candidate_constraint=float(h.max()),
        hypothesis_supported=bool(lower>0 and upper<t0), physical_witness='UNKNOWN', actual_contact='UNKNOWN')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(Path(prior.__file__)) == PRIOR_CODE_SHA,
                 'Frozen v997 and FK reconstruction')
    state = prior.prior.joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT / 'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE),
        implementation=admission.digest(Path(__file__)),
        case='04000/1234', frames=list(prior.prior.FRAMES),
        controls='Exact v958 fourfold and v973 reference arrays; optimize wrist coordinates on four frames only.',
        hypothesis='A positive worst-endpoint D3 increase is necessary at 0.016839 cm recovery under the robust segment target cap, with a lower maximum than v973 achievable.',
        supports='D3 endpoints 43 to 49; 45 unordered frame pairs in [40,50). Original cap measured from unedited right-history wrist.',
        target_norm=TARGET_D3, gain_gate_cm=GAIN_GATE, solver_maxiter=120, nnls_maxiter=120, wrist_displacement_cap_cm=.2, outward_allowance_m_s3=1e-8,
        cpu_threads=1, limit_seconds=LIMIT, training_steps=0, full_model_calls=0, label_reads=0, transfer_bytes=0,
        stop='Stop on source, identity, control, decomposition, finiteness or time failure. Retain claim and STOP.',
        recovery='Diagnose against the frozen prediction pair. No model or label fallback.'))
    try:
        v996 = med.bound_json(state['source_state'])
        prev = med.bound_json(v996['source_state'])
        local_tradeoff = med.bound_json(prev['source_state'])
        proximal = med.bound_json(local_tradeoff['source_state'])
        distal = med.bound_json(proximal['source_state'])
        lag = med.bound_json(distal['source_state'])
        sensitivity = med.bound_json(lag['source_state'])
        frozen = med.bound_json(med.bound_json(sensitivity['source_state'])['result'])
        deps = metric._dependencies()
        np, torch = deps['np'], deps['torch']
        rng = torch.get_rng_state()
        sources = state['sidecar_artifacts']
        original = np.load(pair.read_bound(sources['base_float32.npy']), allow_pickle=False)
        candidate = np.load(pair.read_bound(sources['reference_float64.npy']), allow_pickle=False)
        stats = []
        for row in med.bound_json(prior.STATS)['stats']:
            path = ROOT / row['path']
            binding = dict(path=row['path'], sha256=row['sha256'], bytes=path.stat().st_size)
            stats.append(np.load(pair.read_bound(binding), allow_pickle=False).reshape(141))
        mean, std = stats[0], np.maximum(stats[1], .01)
        info = pair.admission()
        skeleton = metric._source(med.bound_json(info['proposed_contract']['source_binding']), deps['names'], np)
        control = prior.restore_fourfold(original, (mean, std), skeleton, deps)
        pair.require(pair.array_hash(candidate) == frozen['candidate_array_sha256']
                     and pair.array_hash(control) == frozen['fourfold_array_sha256'], 'Exact frozen predictions')
        target = med.bound_json(TARGET_D3)['rows']['right']['interior']['target_intervals_m_s3'][0]
        result = analyze(original, control, candidate, mean, std, skeleton, deps, metric.DT, target[1])
        elapsed = time.monotonic() - start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU-only run')
        pair.save(OUT / 'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_MINIMUM_POINTWISE_D3_COST',
            **result, seconds=round(elapsed, 3), quality_rows=0, full_model_calls=0,
            label_reads=0, training_steps=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT / 'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic() - start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()





