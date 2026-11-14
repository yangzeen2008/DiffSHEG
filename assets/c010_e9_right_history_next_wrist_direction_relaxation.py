"""Test right-wrist directional freedom with fixed seam coordinates."""

import os
import time

from assets import c010_e9_right_history_next_wrist_nullspace_feasibility as prior
from assets import c010_e9_right_history_world_wrist_seam_localization as seam
from assets import c010_e9_right_history_wrist_amplitude as amplitude


pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
LIMIT, SPAN, EPS = prior.LIMIT, prior.SPAN, prior.EPS
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = 'db201d25186d462e14be21f47a2892a58044a28cfd8067223f0af1c78a5ca369'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_direction_relaxation_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_DIRECTION_RELAXATION'


def analyze(trajectories, stats, skeleton, anchors, metric, deps):
    np = deps['np']
    own = trajectories[OWN]
    pair.require(all(np.array_equal(m[:30],own[:30]) and np.array_equal(m[:,141:],own[:,141:])
                     for m in trajectories.values()), 'Fixed prefix and face in original captures')
    start, stop = SPAN
    node = skeleton['joint_nodes'][deps['names'].index('RHand')]
    positions = {}
    for name, motion in trajectories.items():
        aa = (motion[:,:141].astype(np.float64)*np.maximum(stats[1],.01)+stats[0]).reshape(60,47,3)
        positions[name] = deps['fk'](aa,skeleton)[2][:,node]*100
    vectors = np.diff(positions[RIGHT][start:stop],axis=0)
    lengths = {name:np.linalg.norm(np.diff(p[start:stop],axis=0),axis=1) for name,p in positions.items()}
    pair.require(all(np.allclose(val,anchors[945]['step_lengths_cm'][name],rtol=1e-12,atol=1e-9)
                     for name,val in lengths.items()) and lengths[RIGHT].min() > EPS, 'v945 step-length parity')
    directions = vectors / lengths[RIGHT][:,None]
    support = deps['support']('cold_start',3)
    endpoints = support['endpoints'].numpy()
    seam_mask = support['masks']['seam'].numpy()
    interior_mask = support['masks']['interior'].numpy()
    masks = {'entry':seam_mask & (endpoints >= start) & (endpoints < start+3),
             'exit':seam_mask & (endpoints >= stop) & (endpoints < stop+3),
             'interior':interior_mask}
    pair.require([int(mask.sum()) for mask in masks.values()] == [3,3,48], 'Original D3 endpoint supports')
    target = anchors[936]['rows']['right']
    radii = {name:target[name]['target_intervals_m_s3'][0][1]*np.sqrt(int(support['masks'][name].sum()))
             for name in ('seam','interior')}
    derivative = {name:np.diff(p/100,n=3,axis=0)/metric.DT**3 for name,p in positions.items()}
    for name, d3 in derivative.items():
        pair.require(all(abs(np.linalg.norm(d3[mask])/np.sqrt(int(mask.sum())) -
                             target[region]['prediction_rms_m_s3'][name]) <= amplitude.TOLERANCE
                         for region,mask in (('seam',seam_mask),('interior',interior_mask))),
                     'v936 reference derivative parity')

    fixed = np.ones(len(positions[RIGHT]), dtype=bool)
    fixed[start+3:stop-3] = False
    peak_anchor = anchors[942]['rows']['40:50']['right']
    pair.require(peak_anchor['peak_frames'][RIGHT] == [40,49], 'Fixed original peak pair')
    shifts = np.zeros((60,3,12))
    shifts[~fixed] = np.eye(12).reshape(4,3,12)
    i,j = np.triu_indices(stop-start,1)
    i,j = i+start,j+start
    p = positions[RIGHT]
    pair_vectors = p[j]-p[i]
    pair_map = shifts[j]-shifts[i]
    base_rms_sq = float(np.square(pair_vectors).sum(axis=1).mean())
    rms_anchor = anchors[935]['rows']['40:50']['right']
    pair.require(abs(np.sqrt(base_rms_sq)-rms_anchor['predictions_cm'][RIGHT]) <= amplitude.TOLERANCE,
                 'v935 RMS parity')
    target_hi = rms_anchor['target_interval_cm'][1]
    d3 = derivative[RIGHT][interior_mask].ravel()
    d3_map = (np.diff(shifts/100,n=3,axis=0)/metric.DT**3)[interior_mask].reshape(-1,12)
    pair.require(np.linalg.matrix_rank(d3_map)==12 and not np.diff(shifts,n=3,axis=0)[seam_mask].any(),
                 'Injective interior D3 map and zero seam response')
    n = len(d3)//3
    g_amp = 2*np.einsum('ijk,ij->k',pair_map,pair_vectors)/len(i)
    g_d3 = 2*d3@d3_map/n
    scale = 2*radii['interior']/n
    gram = d3_map.T@d3_map
    certificate, direction = shared_descent(g_amp,g_d3,gram,scale,np)
    witness = None
    if direction is not None:
        direction /= np.linalg.norm((shifts@direction)[~fixed],axis=1).max()
        for step in 0.05*0.5**np.arange(20):
            z = step*direction
            modified = p+shifts@z
            pair.require(np.array_equal(modified[fixed],p[fixed]), 'Exact fixed coordinates')
            edited = np.diff(modified[start:stop],axis=0)
            new_lengths = np.linalg.norm(edited,axis=1)
            pair.require(new_lengths.min()>EPS, 'All step directions remain defined')
            old_directions = vectors/lengths[RIGHT][:,None]
            new_directions = edited/new_lengths[:,None]
            turns = np.degrees(np.arctan2(np.linalg.norm(np.cross(old_directions,new_directions),axis=1),
                                          np.sum(old_directions*new_directions,axis=1)))
            dist = np.linalg.norm(modified[j]-modified[i],axis=1)
            rms = float(np.sqrt(np.square(dist).mean()))
            peak = float(dist.max())
            delta_d3 = np.diff(modified/100,n=3,axis=0)/metric.DT**3
            pair.require(np.array_equal(delta_d3[seam_mask],derivative[RIGHT][seam_mask]), 'Exact seam D3')
            d3_cost = seam.compare(delta_d3[interior_mask],derivative[RIGHT][interior_mask],radii['interior'],np)
            if (target_hi<rms<np.sqrt(base_rms_sq) and
                abs(peak-peak_anchor['peaks_cm'][RIGHT]) <= EPS and d3_cost['bounds'][1]<0):
                a,b = np.triu_indices(60,1)
                full_dist = np.linalg.norm(modified[b]-modified[a],axis=1)
                full_rms, full_peak = float(np.sqrt(np.square(full_dist).mean())),float(full_dist.max())
                all_rms = anchors[935]['rows']['0:60']['right']
                all_peak = anchors[942]['rows']['0:60']['right']
                witness = dict(parameter_cm=float(step), length_changes_cm=(new_lengths-lengths[RIGHT]).tolist(),
                    max_step_turn_deg=float(turns.max()), step_turns_deg=turns.tolist(),
                    max_shift_cm=float(np.linalg.norm(modified-p,axis=1).max()), next_rms_cm=rms,
                    next_rms_error_change_cm=float(rms-np.sqrt(base_rms_sq)), next_peak_cm=peak,
                    interior_d3_difference=d3_cost, full_rms_cm=full_rms,full_peak_cm=full_peak,
                    full_rms_error_change_bounds_cm=amplitude.error_difference_bounds(full_rms,
                        all_rms['predictions_cm'][RIGHT],all_rms['target_interval_cm']),
                    full_peak_error_change_bounds_cm=amplitude.error_difference_bounds(full_peak,
                        all_peak['peaks_cm'][RIGHT],all_peak['target_intervals_cm'][0]),
                    full_d3_difference_bounds_m2_s6=[x*n/57 for x in d3_cost['bounds']],
                    frame_shifts_cm=(modified-p)[~fixed].tolist())
                break
        pair.require(witness is not None, 'Finite witness must confirm certified infinitesimal descent')
    return dict(direction_certificate=certificate, finite_witness=witness, hypothesis_supported=witness is not None,
                rms_gradient=g_amp.tolist(), d3_linear_gradient=g_d3.tolist(), d3_gram=gram.tolist(),
                d3_radius_term_scale=scale,
                scope='Fixed-seam right-wrist coordinates with four free frames; joint feasibility untested.')


def shared_descent(g_amp,g_d3,gram,scale,np):
    # In coordinates with unit D3 norm, minimize the linear D3 term over the amplitude half-sphere.
    chol = np.linalg.cholesky(gram)
    a = np.linalg.solve(chol,g_amp)
    b = np.linalg.solve(chol,g_d3)
    a_hat = a/np.linalg.norm(a)
    u = -b/np.linalg.norm(b)
    if a@u >= 0:
        projected = b-(b@a_hat)*a_hat
        norm = np.linalg.norm(projected)
        u = -projected/norm if norm > EPS else np.zeros_like(b)
    minimum = float(b@u+scale)
    certificate = dict(minimum_robust_slope_on_amplitude_half_sphere=minimum)
    if minimum >= 0:
        return certificate,None
    if a@u >= -EPS:
        # Move into the strict amplitude half-space while preserving the D3 margin.
        eps = min(0.1,-minimum/(4*(np.linalg.norm(b)+scale)))
        u = u-eps*a_hat
        u /= np.linalg.norm(u)
    pair.require(a@u < 0 and b@u+scale < 0, 'Strict shared descent in whitened coordinates')
    direction = np.linalg.solve(chol.T,u)
    certificate.update(rms_squared_slope=float(g_amp@direction),
                       robust_d3_slope=float(g_d3@direction+scale*np.linalg.norm(u)))
    return certificate,direction


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v948 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_direction_relaxation.py'),
        contract=state['contract'], case='04000/1234', span=SPAN, step_direction_threshold_cm=EPS, max_frame_displacement_cm=0.05, max_witness_halvings=20,
        hypothesis='Relaxing the fixed step directions admits a bounded edit lowering next-window RMS and robust interior D3, preserving peak and seam D3.',
        controls='Use only right-wrist coordinates at frames 43–46; certify a strict shared direction in D3-norm coordinates, then validate the first admissible finite step.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop'):
            pair.read_bound(state[key])
        score_state = joint.read(scores.SCORES)
        packets = {948: state}
        for version in range(947,934,-1):
            packets[version] = med.bound_json(packets[version+1]['source_state'])
        anchors = {version: med.bound_json(packets[version]['result']) for version in (935,936,941,942,945)}
        previous = state
        for _ in range(33):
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
        result = analyze(trajectories, stats, skeleton, anchors, metric, deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_DIRECTION_RELAXATION', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
