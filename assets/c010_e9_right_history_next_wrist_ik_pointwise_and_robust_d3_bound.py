"""Bound amplitude under both pointwise and robust target D3 constraints."""

import os
from pathlib import Path
import time

from assets import c010_e9_right_history_next_wrist_ik_coordination_proxy_sensitivity as prior

pair, med, admission = prior.pair, prior.med, prior.admission
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_pointwise_d3_witness_target_cost_LOCAL_20261113_v2/final_state.json'
SOURCE_SHA = '798336f0f17122092c51abdb8c81b145db182a74c8c0b8a755816b923a07263a'
PRIOR_CODE_SHA = '98bfb01e85cb0d9c4c26f1502c54d9ae6a1ac83fd71162a8db929d5bc069d5db'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_pointwise_and_robust_d3_bound_LOCAL_20261113_v2'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_POINTWISE_AND_ROBUST_D3_BOUND'
LIMIT = 45
GAIN_GATE = .016839
TARGET_D3 = dict(path='logs/c010_fm_e9_right_history_world_wrist_d3_LOCAL_20261113_v1/result.json',
                 bytes=4317, sha256='7e36e8adc9dbc832f25d0e44677cebe56d6924bc1e984a3d7c2b2bec506f596f')


def analyze(original, control, candidate, mean, std, skeleton, deps, dt, target_upper, previous):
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
    scale = np.square(d).sum(axis=1)
    pair.require(np.all(scale > 0), 'Positive reference D3 norms')
    count = int(support['masks']['interior'].sum())
    pair.require(count == 48, 'Frozen segment norm support')
    radius = target_upper * np.sqrt(count)
    robust_scale = 500.
    flat = L.reshape(-1,12)

    def robust(step):
        return float(((step * (2*d+step)).sum() + 2*radius*np.linalg.norm(step)) / count)

    def constraints(z):
        zz = z.reshape(4,3)
        ball = np.square(zz).sum(axis=1)/cap**2-1
        step = L@(z-ref)
        difference = (step*(2*d+step)).sum(axis=1)/scale
        return np.r_[ball,difference,robust(step)/robust_scale]

    def jacobian(z):
        ball = 2*np.einsum('ij,ijk->ik',z.reshape(4,3),basis[frames])/cap**2
        cost = 2*np.einsum('ij,ijk->ik',d+L@(z-ref),L)/scale[:,None]
        step = L@(z-ref)
        length = np.linalg.norm(step)
        grad = 2*(d+step).ravel()@flat
        if length:
            grad += 2*radius*(step.ravel()@flat)/length
        return np.vstack((ball,cost,grad/(count*robust_scale)))

    pair.require(np.all(constraints(ref)<=0) and
                 abs(np.sqrt(amplitude(ref)[0])-np.sqrt(amplitude(zold)[0])-.0187100)<1e-7,
                 'Fourfold feasible and v973 amplitude parity')
    previous_x = np.asarray(previous['witness_frame_shifts_cm']).ravel()
    previous_upper = robust(L@(previous_x-ref))
    pair.require(abs(previous_upper - 88.57166622) < 1e-6, 'Reproduce v996 robust violation')
    fit = minimize(lambda z:amplitude(z)[0],ref,jac=lambda z:amplitude(z)[1],method='SLSQP',
                   constraints=({'type':'ineq','fun':lambda z:-constraints(z),
                                 'jac':lambda z:-jacobian(z)},),
                   options={'maxiter':120,'ftol':1e-12})
    pair.require(np.isfinite(fit.x).all(), 'Finite optimization result')
    x = fit.x
    h, J = constraints(x), jacobian(x)
    f, g = amplitude(x)
    near = h >= -1e-6
    mult = np.zeros(len(h))
    mult[near], _ = nnls(J[near].T,-g,maxiter=120)
    grad = g + mult@J
    lower = f + mult@h - grad@x - cap*np.linalg.norm(grad.reshape(4,3),axis=1).sum() - 1e-9
    # Any point feasible in the direct FK coordinate replay supplies a lower bound on gain.
    # Fixed interpolations handle boundary roundoff without changing the frozen optimization.
    best = ref
    for fraction in (1.,.999999,.9999,.99,.9,.5):
        z = ref+fraction*(x-ref)
        p = base+basis@z
        if np.max(constraints(z))<=0 and robust(derivative(p)[active]-d)<=0 and np.all(np.linalg.norm(derivative(p)[active],axis=1)<=np.linalg.norm(d,axis=1)):
            best = z
            break
    p = base+basis@best
    replay = derivative(p)-derivative(four)
    pair.require(np.max(np.abs(replay[~active]))<1e-9 and 0<lower<=amplitude(best)[0]+1e-8,
                 'Certified range and unchanged outside stencils')
    rms = np.sqrt(amplitude(ref)[0])
    bound = [float(rms-np.sqrt(amplitude(best)[0])),float(rms-np.sqrt(lower))]
    pair.require(bound[0]<=bound[1]+1e-9, 'Ordered certificate')
    def amplitude_stats(track, start, stop):
        p,q = (v+start for v in np.triu_indices(stop-start,1))
        distances = np.linalg.norm(track[q]-track[p],axis=1)
        return [float(np.sqrt(np.square(distances).mean())),float(distances.max())]

    changes = np.linalg.norm(derivative(p)[active],axis=1)-np.linalg.norm(d,axis=1)
    direct_step = derivative(p)[active]-d
    direct_upper = robust(direct_step)
    center = float((direct_step*(2*d+direct_step)).sum()/count)
    pair.require(np.max(changes)<=0 and direct_upper<=0 and np.linalg.norm(best.reshape(4,3),axis=1).max()<=cap,
                 'Direct coordinate feasibility')
    return dict(case='04000/1234', gain_bracket_cm=bound, old_gain_cm=float(rms-np.sqrt(amplitude(zold)[0])),
        hypothesis_supported=bound[0]>=GAIN_GATE, upper_excludes_gate=bound[1]<GAIN_GATE,
        gain_gate_cm=GAIN_GATE, witness_d3_target_bounds_m2_s6=[2*center-direct_upper,direct_upper],
        v995_d3_target_upper_m2_s6=previous_upper, witness_max_constraint=float(constraints(best).max()),
        endpoints=ends[active].tolist(), witness_d3_norm_delta_m_s3=changes.tolist(),
        witness_frame_shifts_cm=best.reshape(4,3).tolist(), max_frame_shift_cm=float(np.linalg.norm(best.reshape(4,3),axis=1).max()),
        old_d3_norm_delta_m_s3=(np.linalg.norm(derivative(old)[active],axis=1)-np.linalg.norm(d,axis=1)).tolist(),
        amplitude={name:[amplitude_stats(track,lo,hi) for track in (four,old,p)]
                   for name,(lo,hi) in prior.WINDOWS.items()},
        solver_success=bool(fit.success), solver_iterations=int(fit.nit), multipliers=mult.tolist(),
        candidate_max_constraint=float(h.max()), supporting_lower_cm2=float(lower),
        wrist_absolute_d3_scope='All seven pointwise norms and segment target MSE over the published target norm ball.',
        physical_witness='UNKNOWN', actual_contact='UNKNOWN')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(Path(prior.__file__)) == PRIOR_CODE_SHA,
                 'Frozen v996 and FK reconstruction')
    state = prior.prior.joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT / 'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE),
        implementation=admission.digest(Path(__file__)), prior_stop=admission.digest(OUT.with_name(OUT.name[:-1]+'1')/'STOP.json'),
        case='04000/1234', frames=list(prior.prior.FRAMES),
        controls='Exact v958 fourfold and v973 reference arrays; optimize wrist coordinates on four frames only.',
        hypothesis='At least 0.016839 cm is attainable under all seven pointwise D3 caps and the robust segment target D3 cap.',
        supports='D3 endpoints 43 to 49; 45 unordered frame pairs in [40,50). Original cap measured from unedited right-history wrist.',
        target_norm=TARGET_D3, gain_gate_cm=GAIN_GATE, solver_maxiter=120, nnls_maxiter=120, wrist_displacement_cap_cm=.2, outward_allowance_cm2=1e-9,
        cpu_threads=1, limit_seconds=LIMIT, training_steps=0, full_model_calls=0, label_reads=0, transfer_bytes=0,
        stop='Stop on source, identity, control, decomposition, finiteness or time failure. Retain claim and STOP.',
        recovery='Diagnose against the frozen prediction pair. No model or label fallback.'))
    try:
        prev = med.bound_json(state['source_state'])
        previous = med.bound_json(prev['result'])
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
        result = analyze(original, control, candidate, mean, std, skeleton, deps, metric.DT, target[1], previous)
        elapsed = time.monotonic() - start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU-only run')
        pair.save(OUT / 'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_POINTWISE_AND_ROBUST_D3_BOUND',
            **result, seconds=round(elapsed, 3), quality_rows=0, full_model_calls=0,
            label_reads=0, training_steps=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT / 'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic() - start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()




