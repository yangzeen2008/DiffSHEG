"""Certify amplitude recovery under a robust world-wrist D3 constraint."""

import os
import time

from assets import c010_e9_right_history_next_wrist_amplitude_reach_bound as prior
from assets import c010_e9_right_history_next_wrist_ik_locked_scale_screen as scale_screen


pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
FRAMES, JOINTS, LIMIT = prior.FRAMES, prior.JOINTS, prior.LIMIT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '27da023f6b41f7495b36cdf56d4a8a57259e724b8c567f8d07c21305a084a5bb'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_d3_constrained_amplitude_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_D3_CONSTRAINED_AMPLITUDE'


def analyze(trajectories, stats, skeleton, anchors, published, metric, deps):
    from scipy.optimize import minimize, minimize_scalar

    np = deps['np']
    cap = .2
    frames = list(FRAMES)
    node = skeleton['joint_nodes'][deps['names'].index('RHand')]
    positions = {}
    for key,motion in trajectories.items():
        aa = (motion[:,:141].astype(np.float64)*np.maximum(stats[1],.01)+stats[0]).reshape(60,47,3)
        positions[key] = deps['fk'](aa,skeleton)[2][:,node]*100
    original = positions[RIGHT]
    basis = np.zeros((60,3,12))
    basis[frames] = np.eye(12).reshape(4,3,12)
    i,j = (x+40 for x in np.triu_indices(10,1))
    pair.require(len(i)==45 and frames==[43,44,45,46], 'Frozen support')
    vectors = (original[j]-original[i]).ravel()
    mapping = (basis[j]-basis[i]).reshape(-1,12)

    def objective(z):
        v = vectors+mapping@z
        return float(v@v/45),2*(v@mapping)/45

    masks = {k:v.numpy() for k,v in deps['support']('cold_start',3)['masks'].items()}
    n = int(masks['interior'].sum())
    pair.require(n==48 and int(masks['seam'].sum())==9, 'Original derivative support')
    derivative = lambda p: np.diff(p/100,n=3,axis=0)/metric.DT**3
    baseline_d3 = derivative(original)
    d = baseline_d3[masks['interior']].ravel()
    diff_basis = derivative(basis)
    L = diff_basis[masks['interior']].reshape(-1,12)
    pair.require(not diff_basis[masks['seam']].any() and np.linalg.matrix_rank(L)==12, 'Exact seams and injective derivative map')
    anchor = anchors[936]['rows']['right']['interior']
    band, = anchor['target_intervals_m_s3']
    radius = band[1]*np.sqrt(n)
    pair.require(abs(np.linalg.norm(d)/np.sqrt(n)-anchor['prediction_rms_m_s3'][RIGHT])<2e-8, 'v936 D3 RMS parity')

    def d3_constraint(z):
        v = L@z
        length = np.linalg.norm(v)
        center = float((2*d+v)@v/n)
        half = float(2*radius*length/n)
        linear = 2*(d+v)@L/n
        norm_grad = 2*radius*(v@L)/(n*length) if length else np.zeros_like(z)
        return center+half,linear+norm_grad,[center-half,center+half]

    def balls(z):
        return cap**2-np.square(z.reshape(4,3)).sum(axis=1)

    seed = np.asarray(anchors[949]['finite_witness']['frame_shifts_cm']).ravel()
    pair.require(balls(seed).min()>0 and d3_constraint(seed)[0]<0, 'Strict feasible v949 witness')
    amplitude_only = np.asarray(anchors[959]['witness_shifts_cm']).ravel()
    before = float(np.sqrt(objective(np.zeros(12))[0]))
    pair.require(abs(before-anchors[959]['original_rms_cm'])<2e-8 and
                 abs(np.sqrt(objective(amplitude_only)[0])-anchors[959]['attainable_min_rms_bracket_cm'][1])<2e-8,
                 'v959 objective parity')

    fit = minimize(lambda z:objective(z)[0],seed,jac=lambda z:objective(z)[1],method='SLSQP',
        constraints=({'type':'ineq','fun':balls,'jac':lambda z:-2*np.einsum('ij,ijk->ik',z.reshape(4,3),basis[frames])},
                     {'type':'ineq','fun':lambda z:-d3_constraint(z)[0]/500,
                      'jac':lambda z:-d3_constraint(z)[1]/500}),
        options={'maxiter':120,'ftol':1e-12})
    pair.require(np.isfinite(fit.x).all(), 'Finite optimizer candidate')
    # Move an infinitesimal amount toward a strictly feasible seed if the numerical solution touches a constraint.
    for fraction in (0.,1e-8,1e-7,1e-6,1e-5):
        z = (1-fraction)*fit.x+fraction*seed
        if balls(z).min()>0 and d3_constraint(z)[0]<0:
            break
    else:
        raise ValueError('No feasible repair within frozen tolerance')
    f,g = objective(z)
    cost,jac,bounds = d3_constraint(z)
    # For a nonnegative multiplier, a tangent to f+lambda*D3 lower-bounds
    # the feasible minimum. Its minimum on the four independent balls is explicit.
    def lower(multiplier):
        tangent = g+multiplier*jac
        return float(f+multiplier*cost-tangent@z-cap*np.linalg.norm(tangent.reshape(4,3),axis=1).sum())

    multiplier = minimize_scalar(lambda t:-lower(t),bounds=(0.,1.),method='bounded',
                                 options={'xatol':1e-15,'maxiter':120})
    dual = max(lower(0.),lower(multiplier.x),0.)
    lo,hi = float(np.sqrt(dual)),float(np.sqrt(f))
    pair.require(0<=hi-lo<1e-5 and lo+1e-10>=anchors[959]['attainable_min_rms_bracket_cm'][0],
                 'Certified primal-dual gap within frozen tolerance')
    modified = original+basis@z
    changed = derivative(modified)
    pair.require(np.array_equal(baseline_d3[masks['seam']],changed[masks['seam']]) and
                 np.allclose((changed-baseline_d3)[masks['interior']].ravel(),L@z,rtol=1e-12,atol=1e-10),
                 'Finite seam and interior D3 replay')
    peak_before,peak_after = [float(np.linalg.norm(p[j]-p[i],axis=1).max()) for p in (original,modified)]
    pair.require(abs(peak_before-anchors[942]['rows']['40:50']['right']['peaks_cm'][RIGHT])<2e-8 and
                 abs(peak_before-peak_after)<1e-10, 'Witness retains peak amplitude')
    pair.require(lo>anchors[935]['rows']['40:50']['right']['target_interval_cm'][1], 'Amplitude remains above target')
    pose_mask = deps['support']('cold_start',0)['masks']['interior'].numpy()
    position = scale_screen.position_change(positions,modified,pose_mask,published,np)
    old = anchors[959]
    four = anchors[958]['rows']['4']['v957_costs']
    full_i,full_j = np.triu_indices(60,1)
    full_distances = [np.linalg.norm(p[full_j]-p[full_i],axis=1) for p in (original,modified)]
    full_rms = [float(np.sqrt(np.square(v).mean())) for v in full_distances]
    full_peak = [float(v.max()) for v in full_distances]
    target_full = anchors[935]['rows']['0:60']['right']['target_interval_cm'][1]
    pair.require(min(full_rms)>target_full, 'Full amplitude stays above target')
    return dict(minimum_rms_bracket_cm=[lo,hi],recovery_bracket_cm=[before-hi,before-lo],
                remaining_gap_vs_baseline_bracket_cm=[lo-old['baseline_rms_cm'],hi-old['baseline_rms_cm']],
                amplitude_only_recovery_bracket_cm=old['recoverable_gap_bracket_cm'],
                amplitude_only_witness_d3_bounds_m2_s6=d3_constraint(amplitude_only)[2],
                factor_four_recovery_cm=old['factor_four_gain_cm'],
                factor_four_d3_bounds_m2_s6=four['wrist_interior_d3_target_bounds_m2_s6'],
                witness_interior_d3_bounds_m2_s6=bounds,witness_full_d3_bounds_m2_s6=[x*48/57 for x in bounds],
                witness_position_interior_mse_bounds_cm2=position,
                witness_position_full_mse_bounds_cm2=[x*57/60 for x in position],
                witness_full_rms_error_change_cm=full_rms[1]-full_rms[0],
                witness_full_peak_change_cm=full_peak[1]-full_peak[0],
                witness_frame_shifts_cm=z.reshape(4,3).tolist(),
                witness_max_shift_cm=float(np.linalg.norm(z.reshape(4,3),axis=1).max()),
                witness_next_peak_change_cm=peak_after-peak_before,exact_seams=True,
                dual_multiplier=float(multiplier.x),solver_iterations=int(fit.nit),solver_success=bool(fit.success),
                hypothesis_supported=before-hi>old['factor_four_gain_cm'],
                scope='One case in world wrist coordinates. Angular pose, bone feasibility and coordination remain untested.')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v959 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_d3_constrained_amplitude.py'),
        contract=state['contract'], case='04000/1234', frames=FRAMES, joints=(*JOINTS,'RHand'), window=(40,50), wrist_displacement_cap_cm=.2, solver_maxiter=120, certificate_gap_cap_cm=1e-5,
        hypothesis='A four-frame coordinate edit with robust interior D3 nonincrease can exceed the frozen fourfold IK amplitude recovery, preserving seams and peak.',
        controls='Use v949 as a strictly feasible seed; certify a primal witness and a supporting lower bound for the v959 objective under the v936 target norm.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop', 'ik_angular_first_attempt_stop','ik_scale_first_attempt_stop'):
            pair.read_bound(state[key])
        score_state = joint.read(scores.SCORES)
        versions = {959:state}
        for version in range(958,934,-1):
            versions[version] = med.bound_json(versions[version+1]['source_state'])
        anchors = {v:med.bound_json(versions[v]['result']) for v in (935,936,942,949,958,959)}
        published = med.bound_json(score_state['result'])['results']['04000']
        previous = state
        for _ in range(44):
            previous = med.bound_json(previous['source_state'])
        evidence = med.bound_json(previous['claim'])['evidence']
        states = {875: med.bound_json(evidence['history_tradeoff']['state'])}
        for version in range(874, 832, -1):
            states[version] = med.bound_json(states[version+1]['source_state'])
        deps = metric._dependencies()
        np, torch = deps['np'], deps['torch']
        rng = torch.get_rng_state()
        info = pair.admission()
        _, _, right, _, receipt = warm.verified_inputs(info, states, np)
        base, own, _ = warm.prior.oracle.load_pair(info, pair.CASE, joint.support.SOURCE, states[833]['new_capture_barrier'],
                                                   med.current_run.factorial.OUT, states[837]['generation'], np)
        trajectories = {BASE:np.concatenate((own[:30], base[30:]), axis=0), OWN:own, RIGHT:right}
        saved = np.load(pair.read_bound(score_state['diagnostic_capture_bindings']['04000']), allow_pickle=False)
        pair.require(np.array_equal(saved, trajectories[BASE]), 'Exact v839 baseline capture')
        audit = med.bound_json(evidence['history']['evidence'])
        plan = med.bound_json(med.bound_json(state['contract'])['result'])
        pair.require(audit['capture'] == receipt and receipt['draws'][1] == plan['design']['draws'] and
                     pair.array_hash(right[40:50]) == plan['design']['native_commit_sha256'], 'Exact open capture identities')
        stats = [np.load(pair.read_bound(dict(path=row['path'], sha256=row['sha256'],
                    bytes=(ROOT / row['path']).stat().st_size)), allow_pickle=False).reshape(141) for row in audit['stats']]
        skeleton = metric._source(med.bound_json(info['proposed_contract']['source_binding']), deps['names'], np)
        result = analyze(trajectories, stats, skeleton, anchors, published, metric, deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_D3_CONSTRAINED_AMPLITUDE', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
