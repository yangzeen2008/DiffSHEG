"""Certify or exclude joint wrist descent with fixed seam coordinates."""

import os
import time

from assets import c010_e9_right_history_next_wrist_boundary_fixed_lengths as prior
from assets import c010_e9_right_history_world_wrist_seam_localization as seam
from assets import c010_e9_right_history_wrist_amplitude as amplitude


pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
LIMIT, SPAN, EPS = prior.LIMIT, prior.SPAN, prior.EPS
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '42703af96ae9b20aa30e1ec5e302eb53b56bc55dfb9cc3c3c0327dcc4070766e'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_nullspace_feasibility_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_NULLSPACE_FEASIBILITY'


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

    middle = slice(2,7)  # steps ending at 43 through 47
    basis = directions[middle].T
    _, singular, vh = np.linalg.svd(basis, full_matrices=True)
    rank = int((singular > EPS).sum())
    pair.require(rank == 3, 'Full spatial rank of five free steps')
    nullspace = vh[rank:].T
    fixed = np.ones(len(positions[RIGHT]), dtype=bool)
    fixed[start+3:stop-3] = False
    peak_anchor = anchors[942]['rows']['40:50']['right']
    pair.require(peak_anchor['peak_frames'][RIGHT] == [40,49], 'Fixed original peak pair')
    # The two coordinates are coefficients of the orthonormal length basis.
    shifts = np.zeros((60,3,2))
    shifts[~fixed] = np.cumsum(directions[middle,:,None]*nullspace[:,None,:],axis=0)[:-1]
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
    d3_map = (np.diff(shifts/100,n=3,axis=0)/metric.DT**3)[interior_mask].reshape(-1,2)
    pair.require(np.linalg.matrix_rank(d3_map)==2 and not np.diff(shifts,n=3,axis=0)[seam_mask].any(),
                 'Injective interior D3 map and zero seam response')
    n = len(d3)//3
    g_amp = 2*np.einsum('ijk,ij->k',pair_map,pair_vectors)/len(i)
    g_d3 = 2*d3@d3_map/n
    scale = 2*radii['interior']/n
    gram = d3_map.T@d3_map
    quadratic = np.outer(g_d3,g_d3)-scale**2*gram
    sectors, unit = descending_sectors(g_amp,g_d3,quadratic,gram,scale,np)
    witness = None
    if unit is not None:
        for step in 0.05*0.5**np.arange(20):
            z = step*unit
            modified = p+shifts@z
            length_delta = nullspace@z
            pair.require(np.linalg.norm(basis@length_delta)<=EPS and
                         np.array_equal(modified[fixed],p[fixed]), 'Boundary closure')
            edited = np.diff(modified[start:stop],axis=0)[middle]
            pair.require(np.allclose(edited,directions[middle]*(lengths[RIGHT][middle]+length_delta)[:,None],
                                     rtol=1e-12,atol=1e-9), 'Direction preservation')
            dist = np.linalg.norm(modified[j]-modified[i],axis=1)
            rms = float(np.sqrt(np.square(dist).mean()))
            peak = float(dist.max())
            delta_d3 = np.diff(modified/100,n=3,axis=0)/metric.DT**3
            pair.require(np.array_equal(delta_d3[seam_mask],derivative[RIGHT][seam_mask]), 'Exact seam D3')
            d3_cost = seam.compare(delta_d3[interior_mask],derivative[RIGHT][interior_mask],radii['interior'],np)
            if (min(lengths[RIGHT][middle]+length_delta)>EPS and
                target_hi<rms<np.sqrt(base_rms_sq) and
                abs(peak-peak_anchor['peaks_cm'][RIGHT]) <= EPS and d3_cost['bounds'][1]<0):
                a,b = np.triu_indices(60,1)
                full_dist = np.linalg.norm(modified[b]-modified[a],axis=1)
                full_rms, full_peak = float(np.sqrt(np.square(full_dist).mean())),float(full_dist.max())
                all_rms = anchors[935]['rows']['0:60']['right']
                all_peak = anchors[942]['rows']['0:60']['right']
                witness = dict(parameter_cm=float(step), coordinate=z.tolist(), length_changes_cm=length_delta.tolist(),
                    max_shift_cm=float(np.linalg.norm(modified-p,axis=1).max()), next_rms_cm=rms,
                    next_rms_error_change_cm=float(rms-np.sqrt(base_rms_sq)), next_peak_cm=peak,
                    interior_d3_difference=d3_cost, full_rms_cm=full_rms,full_peak_cm=full_peak,
                    full_rms_error_change_bounds_cm=amplitude.error_difference_bounds(full_rms,
                        all_rms['predictions_cm'][RIGHT],all_rms['target_interval_cm']),
                    full_peak_error_change_bounds_cm=amplitude.error_difference_bounds(full_peak,
                        all_peak['peaks_cm'][RIGHT],all_peak['target_intervals_cm'][0]),
                    frame_shifts_cm=(modified-p)[~fixed].tolist())
                break
        pair.require(witness is not None, 'Finite witness must confirm certified infinitesimal descent')
    return dict(sectors=sectors, finite_witness=witness, hypothesis_supported=witness is not None,
                rms_gradient=g_amp.tolist(), d3_linear_gradient=g_d3.tolist(), d3_gram=gram.tolist(),
                d3_radius_term_scale=scale, d3_descent_quadratic=quadratic.tolist(), nullspace=nullspace.tolist(),
                scope='Direction-circle certificate for fixed-seam right-wrist coordinates and all admissible target directions.')


def descending_sectors(g_amp,g_d3,quadratic,gram,scale,np):
    # Signs can change only at a perpendicular to a linear form or a zero of the quadratic form.
    angle_points = [0.,2*np.pi]
    for g in (g_amp,g_d3):
        pair.require(np.linalg.norm(g)>EPS, 'Nonzero linear form')
        normal = np.arctan2(g[1],g[0])
        angle_points.extend((normal+np.array([0.5,1.5])*np.pi)%(2*np.pi))
    eigen, vectors = np.linalg.eigh(quadratic)
    if eigen[0]<0<eigen[1]:
        center = np.arctan2(vectors[1,1],vectors[0,1])
        half = np.arctan(np.sqrt(eigen[1]/-eigen[0]))
        angle_points.extend((center+np.array([-half,half,np.pi-half,np.pi+half]))%(2*np.pi))
    points = sorted(set(angle_points))
    sectors, unit = [],None
    for lo,hi in zip(points,points[1:]):
        mid = (lo+hi)/2
        direction = np.array([np.cos(mid),np.sin(mid)])
        amp = float(g_amp@direction)
        d3 = float(g_d3@direction+scale*np.sqrt(direction@gram@direction))
        both = amp<0 and d3<0
        sectors.append(dict(radians=[float(lo),float(hi)],rms_squared_slope=amp,robust_d3_slope=d3,both=both))
        if both and (unit is None or hi-lo>unit[0]):
            unit = (hi-lo,direction)
    return sectors,None if unit is None else unit[1]


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v947 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_nullspace_feasibility.py'),
        contract=state['contract'], case='04000/1234', span=SPAN, step_direction_threshold_cm=EPS, max_step_parameter_cm=0.05, max_witness_halvings=20,
        hypothesis='There is a direction in the two-dimensional closed-length subspace lowering next-window RMS and the robust interior D3 error, preserving peak and seam D3.',
        controls='Partition the full direction circle by exact sign changes of two linear forms and one quadratic form; test one finite positive step on a certified sector.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop'):
            pair.read_bound(state[key])
        score_state = joint.read(scores.SCORES)
        packets = {947: state}
        for version in range(946,934,-1):
            packets[version] = med.bound_json(packets[version+1]['source_state'])
        anchors = {version: med.bound_json(packets[version]['result']) for version in (935,936,941,942,945)}
        previous = state
        for _ in range(32):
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
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_NULLSPACE_FEASIBILITY', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
