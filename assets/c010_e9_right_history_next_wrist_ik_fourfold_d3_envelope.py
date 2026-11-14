"""Bound next-window wrist amplitude under a robust fourfold D3 constraint."""

import os
import time

from assets import c010_e9_right_history_next_wrist_ik_fixed_blend_screen as prior
from assets import c010_e9_right_history_world_wrist_seam_localization as world
from assets import c010_e9_right_history_next_wrist_ik_locked_scale_screen as scale_screen


pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
FRAMES, JOINTS, LIMIT = prior.FRAMES, prior.JOINTS, prior.LIMIT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '6782947a349cfb1f2bbcbf1353e00f8014cef55d7b5344a9fe82769b33144990'
FIRST = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_fourfold_d3_envelope_LOCAL_20261113_v1'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_fourfold_d3_envelope_LOCAL_20261113_v2'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_FOURFOLD_D3_ENVELOPE'
SEED_MAX_STEP_CM = .05
REPAIR_FRACTIONS = (0.,1e-8,1e-7,1e-6,1e-5)


def analyze(trajectories, stats, skeleton, anchors, published, metric, deps):
    from scipy.optimize import minimize, minimize_scalar

    np,rotation,fk = deps['np'],deps['Rotation'],deps['fk']
    cap = .2
    frames = list(FRAMES)
    names = deps['names']
    node = skeleton['joint_nodes'][names.index('RHand')]
    ids = [names.index(joint_name) for joint_name in JOINTS]
    mean,std = stats[0],np.maximum(stats[1],.01)
    angles = {name:(motion[:,:141].astype(np.float64)*std+mean).reshape(60,47,3)
              for name,motion in trajectories.items()}
    positions = {name:fk(value,skeleton)[2][:,node]*100 for name,value in angles.items()}
    original = positions[RIGHT]
    rotated = angles[RIGHT].copy()
    q = rotation.from_rotvec(rotated[np.ix_(frames,ids)].reshape(-1,3))
    increments = 4*np.asarray([anchors[950]['frames'][str(f)]['local_increment_rad'] for f in frames])
    rotated[np.ix_(frames,ids)] = (q*rotation.from_rotvec(increments.reshape(-1,3))).as_rotvec().reshape(4,2,3)
    four = fk(rotated,skeleton)[2][:,node]*100
    ref = (four-original)[frames].ravel()
    basis = np.zeros((60,3,12))
    basis[frames] = np.eye(12).reshape(4,3,12)
    i,j = (x+40 for x in np.triu_indices(10,1))
    vectors = (original[j]-original[i]).ravel()
    mapping = (basis[j]-basis[i]).reshape(-1,12)

    def objective(z):
        value = vectors+mapping@z
        return float(value@value/len(i)),2*(value@mapping)/len(i)

    masks = {key:value.numpy() for key,value in deps['support']('cold_start',3)['masks'].items()}
    inner,seam = (masks[key] for key in ('interior','seam'))
    count = int(inner.sum())
    pair.require((count,int(seam.sum()),len(i),frames)==(48,9,45,[43,44,45,46]),'Frozen supports')

    def derivative(value):
        return np.diff(value/100,n=3,axis=0)/metric.DT**3

    d_original,d_four = map(derivative,(original,four))
    diff_basis = derivative(basis)
    L = diff_basis[inner].reshape(-1,12)
    d = d_four[inner].ravel()
    pair.require(np.array_equal(d_four[seam],d_original[seam]) and not diff_basis[seam].any()
                 and np.linalg.matrix_rank(L)==12, 'Exact seams and full-rank derivative map')
    radius = anchors[936]['rows']['right']['interior']['target_intervals_m_s3'][0][1]*np.sqrt(count)
    anchor = anchors[958]['rows']['4']['v957_costs']
    four_bounds = world.compare(d_four[inner],d_original[inner],radius,np)['bounds']
    pair.require(np.allclose(four_bounds,anchor['wrist_interior_d3_target_bounds_m2_s6'],rtol=1e-11,atol=1e-7),
                 'Fourfold derivative parity')
    original_rms,four_rms = (float(np.sqrt(objective(z)[0])) for z in (np.zeros(12),ref))
    gain_four = original_rms-four_rms
    pair.require(abs(gain_four+anchor['wrist_amplitude_error_changes_cm']['40:50']['rms'][RIGHT][1])<1e-8,
                 'Fourfold amplitude parity')

    def constraint(z):
        value = L@(z-ref)
        length = np.linalg.norm(value)
        center = float((2*d+value)@value/count)
        half = float(2*radius*length/count)
        grad = 2*(d+value)@L/count
        if length:
            grad += 2*radius*(value@L)/(count*length)
        return center+half,grad,[center-half,center+half]

    def balls(z):
        return cap**2-np.square(z.reshape(4,3)).sum(axis=1)

    # Project the reference D3 vector onto the editable subspace to get a strict direction.
    direction = -np.linalg.lstsq(L,d,rcond=None)[0]
    direction /= np.linalg.norm(direction.reshape(4,3),axis=1).max()
    velocity = L@direction
    slope = float(2*(d@velocity+radius*np.linalg.norm(velocity))/count)
    pair.require(slope<0 and balls(ref).min()>0,'Fourfold admits a strict D3 descent')
    reference_slack = cap-np.linalg.norm(ref.reshape(4,3),axis=1).max()
    curvature = float(velocity@velocity/count)
    seed_step = min(SEED_MAX_STEP_CM,reference_slack/2,-slope/(2*curvature))
    seed = ref+seed_step*direction
    pair.require(balls(seed).min()>0 and constraint(seed)[0]<0,'Analytically feasible seed')
    fit = minimize(lambda z:objective(z)[0],seed,jac=lambda z:objective(z)[1],method='SLSQP',
        constraints=({'type':'ineq','fun':balls,'jac':lambda z:-2*np.einsum('ij,ijk->ik',z.reshape(4,3),basis[frames])},
                     {'type':'ineq','fun':lambda z:-constraint(z)[0]/500,
                      'jac':lambda z:-constraint(z)[1]/500}),
        options={'maxiter':120,'ftol':1e-12})
    pair.require(np.isfinite(fit.x).all(),'Finite coordinate solution')
    z = next((fit.x+t*(seed-fit.x) for t in REPAIR_FRACTIONS
              if balls(fit.x+t*(seed-fit.x)).min()>1e-12 and constraint(fit.x+t*(seed-fit.x))[0]<-1e-7),None)
    pair.require(z is not None,'Strictly feasible certified witness')
    f,g = objective(z)
    cost,jac,bounds = constraint(z)

    def lower(multiplier):
        tangent = g+multiplier*jac
        return float(f+multiplier*cost-tangent@z-cap*np.linalg.norm(tangent.reshape(4,3),axis=1).sum())

    fit_dual = minimize_scalar(lambda t:-lower(t),bounds=(0.,1.),method='bounded',
                               options={'xatol':1e-15,'maxiter':120})
    # An outward allowance keeps rounding from tightening the supporting lower bound.
    lower_sq = max(0.,max(lower(0.),lower(fit_dual.x))-1e-10)
    lo,hi = float(np.sqrt(lower_sq)),float(np.sqrt(f))
    pair.require(0<=hi-lo<1e-5 and lo+1e-8>=anchors[959]['attainable_min_rms_bracket_cm'][0],
                 'Frozen certificate gap and unrestricted amplitude bound')
    modified = original+basis@z
    changed = derivative(modified)
    replay = world.compare(changed[inner],d_four[inner],radius,np)['bounds']
    pair.require(np.array_equal(d_original[seam],changed[seam]) and
                 np.allclose(replay,bounds,rtol=1e-10,atol=1e-8) and replay[1]<0,'Finite robust D3 and seam replay')
    direct_original = world.compare(changed[inner],d_original[inner],radius,np)['bounds']
    pair.require(lo>anchors[935]['rows']['40:50']['right']['target_interval_cm'][1],
                 'Next-window amplitude remains above target')
    amplitude = {}
    for start,stop in ((40,50),(0,60)):
        p,q = (x+start for x in np.triu_indices(stop-start,1))
        distances = [np.linalg.norm(value[q]-value[p],axis=1) for value in (original,four,modified)]
        rms = [float(np.sqrt(np.square(value).mean())) for value in distances]
        peaks = [float(value.max()) for value in distances]
        span = f'{start}:{stop}'
        pair.require(max(peaks)-min(peaks)<1e-9 and
                     abs(peaks[0]-anchors[942]['rows'][span]['right']['peaks_cm'][RIGHT])<2e-8 and
                     min(rms)>anchors[935]['rows'][span]['right']['target_interval_cm'][1],
                     'Preserved peaks and amplitude remains above target')
        amplitude[span] = dict(rms_cm=rms,peak_cm=peaks,rms_change_vs_four_cm=rms[2]-rms[1])
    pose_mask = deps['support']('cold_start',0)['masks']['interior'].numpy()
    pos_four = scale_screen.position_change({**positions,RIGHT:four},modified,pose_mask,published,np)
    pos_original = scale_screen.position_change(positions,modified,pose_mask,published,np)
    return dict(next_minimum_rms_bracket_cm=[lo,hi], next_additional_recovery_vs_four_bracket_cm=[four_rms-hi,four_rms-lo],
                next_remaining_gap_vs_full_baseline_bracket_cm=[lo-anchors[959]['baseline_rms_cm'],hi-anchors[959]['baseline_rms_cm']],
                witness_frame_shifts_cm=z.reshape(4,3).tolist(), reference_frame_shifts_cm=ref.reshape(4,3).tolist(),
                witness_interior_d3_vs_four_m2_s6=replay,witness_full_d3_vs_four_m2_s6=[value*48/57 for value in replay],
                witness_interior_d3_bounds_m2_s6=direct_original,witness_full_d3_bounds_m2_s6=[value*48/57 for value in direct_original],
                witness_position_interior_mse_vs_four_cm2=pos_four,witness_position_full_mse_vs_four_cm2=[value*57/60 for value in pos_four],
                witness_position_interior_mse_bounds_cm2=pos_original,witness_position_full_mse_bounds_cm2=[value*57/60 for value in pos_original],
                recovery_bracket_cm=[original_rms-hi,original_rms-lo], wrist_cap_cm=cap,
                witness_max_shift_cm=float(np.linalg.norm(z.reshape(4,3),axis=1).max()),
                amplitude=amplitude, strict_seed_directional_derivative_m2_s6=slope,
                strict_seed_step_cm=float(seed_step),strict_seed_D3_upper_m2_s6=constraint(seed)[0],
                dual_multiplier=float(fit_dual.x),dual_iterations=int(fit_dual.nfev),
                solver_iterations=int(fit.nit),solver_success=bool(fit.success),exact_seams=True,
                hypothesis_supported=four_rms-hi>0,
                scope='One case, four frozen frames, wrist coordinates only. IK, pose, angular D3 and coordination pending.')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v965 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    first_stop = FIRST / 'STOP.json'
    pair.require(pair.file_hash(first_stop) == '032205d3062deedb7142caf2945f45cfaba1e90a0b58f651cf5e64e2aa4ce176',
                 'Preserved first attempt: fixed seed steps miss the strict feasible region')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_ik_fourfold_d3_envelope.py'),
        first_stop=admission.digest(first_stop), contract=state['contract'], case='04000/1234', frames=FRAMES, joints=(*JOINTS,'RHand'), window=(40,50), wrist_displacement_cap_cm=.2, solver_maxiter=120, dual_maxiter=120, certificate_gap_cap_cm=1e-5,
        strict_seed_max_step_cm=SEED_MAX_STEP_CM, repair_fractions=REPAIR_FRACTIONS,
        full_pose_rms_cap_rad=.001, coordinate_only=True,
        hypothesis='At least one four-frame wrist displacement improves amplitude while keeping interior D3 no higher than the fourfold edit for all compatible targets.',
        controls='Use the fourfold position and the projection D3 descent direction; take half the lesser of displacement slack and the exact positive D3 root, capped at 0.05 cm. Certify a feasible witness and convex lower bound, verifying the original seams and peak.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop', 'ik_angular_first_attempt_stop','ik_scale_first_attempt_stop', 'ik_scaled_witness_first_attempt_stop', 'ik_fixed_blend_first_attempt_stop'):
            pair.read_bound(state[key])
        score_state = joint.read(scores.SCORES)
        versions = {965:state}
        for version in range(964,934,-1):
            versions[version] = med.bound_json(versions[version+1]['source_state'])
        anchors = {v:med.bound_json(versions[v]['result']) for v in (935,936,942,950,958,959)}
        published = med.bound_json(score_state['result'])['results']['04000']
        previous = state
        for _ in range(50):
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
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_FOURFOLD_D3_ENVELOPE', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
