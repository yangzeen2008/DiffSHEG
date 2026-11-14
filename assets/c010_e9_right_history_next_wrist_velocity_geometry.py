"""Decompose next-window right wrist pairwise amplitude into lengths and directions."""

import os
import time

from assets import c010_e9_right_history_next_wrist_frame_leverage as prior


pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.prior.warm, prior.prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
LIMIT, SPAN = prior.prior.LIMIT, prior.prior.SPAN
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '695c392f4798de721dac140a1ec46e1f29d8ff5ac7a3f703bfeae0ad3e7c9888'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_velocity_geometry_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_VELOCITY_GEOMETRY'
EPS = 1e-12


def analyze(trajectories, stats, skeleton, anchor, deps):
    np = deps['np']
    own = trajectories[OWN]
    pair.require(all(np.array_equal(m[:30],own[:30]) and np.array_equal(m[:,141:],own[:,141:])
                     for m in trajectories.values()), 'Fixed prefix and face')
    start, stop = SPAN
    node = skeleton['joint_nodes'][deps['names'].index('RHand')]
    i,j = np.triu_indices(stop-start,1)
    steps = np.arange(stop-start-1)
    support = (i[:,None] <= steps) & (steps < j[:,None])
    counts = support.astype(int).T @ support.astype(int)
    expected = (np.minimum.outer(steps,steps)+1)*(len(steps)-np.maximum.outer(steps,steps))
    pair.require(counts.shape == (9,9) and np.array_equal(counts,expected), 'Pair coverage weights')
    geometry = {}
    for name, motion in trajectories.items():
        aa = (motion[:,:141].astype(np.float64)*np.maximum(stats[1],.01)+stats[0]).reshape(60,47,3)
        positions = deps['fk'](aa,skeleton)[2][start:stop,node]*100
        vectors = np.diff(positions,axis=0)
        lengths = np.linalg.norm(vectors,axis=1)
        pair.require(float(lengths.min()) > EPS, 'All nine directions are defined above threshold')
        products = np.outer(lengths,lengths)
        gram = vectors@vectors.T
        distances_sq = np.square(positions[j]-positions[i]).sum(axis=1)
        pair.require(np.allclose(np.square(support@vectors).sum(axis=1),distances_sq,rtol=1e-12,atol=1e-9),
                     'Every pair reconstructs from its contiguous steps')
        pair.require(np.isclose(np.sum(counts*gram),distances_sq.sum(),rtol=1e-12,atol=1e-9) and
                     abs(np.sqrt(distances_sq.mean())-anchor['full_rms_cm'][name]) <= prior.prior.TOLERANCE,
                     'v943 amplitude and Gram reconstruction')
        geometry[name] = (lengths,products,gram/products,distances_sq)

    rows = {}
    _, right_products, right_cosines, right_distances = geometry[RIGHT]
    for name in (BASE,OWN):
        _, products, cosines, distances = geometry[name]
        prev = anchor['comparisons'][name]
        pairs = prev['all_pair_changes_cm2']
        pair.require([x['frames'] for x in pairs] == [[int(a+start),int(b+start)] for a,b in zip(i,j)] and
                     np.allclose(right_distances-distances,[x['delta'] for x in pairs],rtol=1e-12,atol=1e-9),
                     'All 45 v943 squared-distance deltas reproduced')
        lengths = counts*(right_products-products)*(right_cosines+cosines)/2
        directions = counts*(right_cosines-cosines)*(right_products+products)/2
        length_change = float(lengths.sum())
        direction_change = float(directions.sum())
        total = length_change+direction_change
        pair.require(np.isclose(total,prev['total_sum_change_cm2'],rtol=1e-12,atol=1e-9) and total > 0.,
                     'Length and direction terms close against v943')
        rows[name] = dict(length_total_cm2=length_change, direction_total_cm2=direction_change,
                          total_change_cm2=total, length_diagonal_cm2=float(np.trace(lengths)),
                          length_off_diagonal_cm2=length_change-float(np.trace(lengths)),
                          dominant='lengths' if abs(length_change)>abs(direction_change) else 'directions',
                          length_terms_cm2=lengths.tolist(), direction_terms_cm2=directions.tolist())
    return dict(comparisons=rows, weights=counts.tolist(), step_endpoints=list(range(start+1,stop)),
                step_lengths_cm={name:val[0].tolist() for name,val in geometry.items()},
                face_exact=True, first_30_exact=True,
                hypothesis_supported=rows[BASE]['dominant']==rows[OWN]['dominant'])


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v944 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_velocity_geometry.py'),
        contract=state['contract'], case='04000/1234', span=SPAN, step_direction_threshold_cm=EPS,
        hypothesis='The same component, step lengths or direction cosines, is positive and larger in magnitude than the other in both contrasts.',
        controls='Three open predictions, fixed draws, 45 original pair costs reconstructed from nine steps and decomposed symmetrically.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop'):
            pair.read_bound(state[key])
        score_state = joint.read(scores.SCORES)
        v943 = med.bound_json(state['source_state'])
        pairs = med.bound_json(v943['result'])
        previous = state
        for _ in range(29):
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
        result = analyze(trajectories, stats, skeleton, pairs, deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_VELOCITY_GEOMETRY', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
