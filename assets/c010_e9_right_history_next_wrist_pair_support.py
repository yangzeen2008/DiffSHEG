"""Test whether one peak pair explains the next-window wrist RMS increase."""

import os
import time

from assets import c010_e9_right_history_world_wrist_peak_amplitude as prior


pair, med, joint, warm = prior.pair, prior.med, prior.joint, prior.warm
admission, scores = prior.admission, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
LIMIT, TOLERANCE = prior.LIMIT, prior.TOLERANCE
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = 'f97e245ebf0a5c4e27fdb8af4c3d591455d86d8ec058b1b14969c9790d440489'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_pair_support_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_PAIR_SUPPORT'
SPAN = (40,50)
PEAK = (40,49)


def analyze(trajectories, stats, skeleton, peak, rms, deps):
    np = deps['np']
    own = trajectories[OWN]
    pair.require(all(np.array_equal(m[:30],own[:30]) and np.array_equal(m[:,141:],own[:,141:])
                     for m in trajectories.values()), 'Fixed prefix and face')
    start, stop = SPAN
    node = skeleton['joint_nodes'][deps['names'].index('RHand')]
    i,j = np.triu_indices(stop-start,1)
    peak_mask = (i+start == PEAK[0]) & (j+start == PEAK[1])
    pair.require(len(i) == 45 and int(peak_mask.sum()) == 1, 'Original unordered pair support')
    reference_rms = rms['rows']['40:50']['right']
    reference_peak = peak['rows']['40:50']['right']
    squared, rms_all, rms_other = {}, {}, {}
    for name, motion in trajectories.items():
        angles = (motion[:,:141].astype(np.float64)*np.maximum(stats[1],.01)+stats[0]).reshape(60,47,3)
        positions = deps['fk'](angles,skeleton)[2][:,node]
        distances = np.linalg.norm(positions[start+i]-positions[start+j],axis=-1)*100
        squared[name] = np.square(distances)
        rms_all[name] = float(np.sqrt(squared[name].mean()))
        rms_other[name] = float(np.sqrt(squared[name][~peak_mask].mean()))
        pair.require(abs(rms_all[name]-reference_rms['predictions_cm'][name]) <= TOLERANCE and
                     abs(distances.max()-reference_peak['peaks_cm'][name]) <= TOLERANCE and
                     peak_mask[np.argmax(distances)], 'v935 RMS and v942 peak parity')

    rms_low, rms_high = reference_rms['target_interval_cm']
    (_, peak_high), = reference_peak['target_intervals_cm']
    # The removed ground-truth pair has unknown distance between zero and the known peak upper bound.
    reduced_target = [float(np.sqrt(max(0.,45*rms_low**2-peak_high**2)/44)),
                      float(np.sqrt(45*rms_high**2/44))]
    pair.require(min(rms_other.values()) > reduced_target[1], 'All reduced predictions exceed the reduced target outer bound')
    comparisons = {}
    for name in (BASE,OWN):
        changes = squared[RIGHT]-squared[name]
        peak_change = float(changes[peak_mask].sum())
        other_change = float(changes[~peak_mask].sum())
        total = float(changes.sum())
        pair.require(total > 0 and np.isclose(total,peak_change+other_change,rtol=1e-12,atol=1e-9) and
                     np.isclose(total/45,rms_all[RIGHT]**2-rms_all[name]**2,rtol=1e-12,atol=1e-9),
                     'Original increase and squared-sum closure')
        delta = rms_other[RIGHT]-rms_other[name]
        comparisons[name] = dict(peak_sum_change_cm2=peak_change, other_sum_change_cm2=other_change,
            total_sum_change_cm2=total, peak_fraction=peak_change/total,
            other_pair_increase_count=int((changes[~peak_mask] > 0).sum()),
            other_pair_decrease_count=int((changes[~peak_mask] < 0).sum()),
            reduced_prediction_and_absolute_error_change_cm=delta,
            all_pair_changes_cm2=[dict(frames=[int(a+start),int(b+start)], delta=float(d)) for a,b,d in zip(i,j,changes)])
    return dict(comparisons=comparisons, full_rms_cm=rms_all, reduced_rms_cm=rms_other,
                reduced_target_outer_bounds_cm=reduced_target, face_exact=True, first_30_exact=True,
                hypothesis_supported=any(row['reduced_prediction_and_absolute_error_change_cm'] <= TOLERANCE
                                         for row in comparisons.values()))


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v942 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_pair_support.py'),
        contract=state['contract'], case='04000/1234', span=SPAN, peak_frames=PEAK, tolerance_cm=TOLERANCE,
        hypothesis='The shared (40,49) peak pair alone accounts for the increase in next-window right-wrist RMS against at least one full history.',
        controls='Three open predictions, fixed draws, original 45 pairs, peak pair versus complementary 44.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop'):
            pair.read_bound(state[key])
        score_state = joint.read(scores.SCORES)
        v941 = med.bound_json(state['source_state'])
        v940 = med.bound_json(v941['source_state'])
        v939 = med.bound_json(v940['source_state'])
        v938 = med.bound_json(v939['source_state'])
        v937 = med.bound_json(v938['source_state'])
        v936 = med.bound_json(v937['source_state'])
        v935 = med.bound_json(v936['source_state'])
        rms = med.bound_json(v935['result'])
        peak = med.bound_json(state['result'])
        previous = state
        for _ in range(27):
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
        result = analyze(trajectories, stats, skeleton, peak, rms, deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_PAIR_SUPPORT', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
