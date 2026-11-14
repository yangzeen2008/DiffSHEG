"""Compare three open history captures on the same published wrist targets."""

import os
import time

from assets import c010_e9_full_history_warm_wrist_amplitude as amplitude
from assets import c010_e9_right_history_seam_band_bound as prior


pair, med, joint, warm = prior.pair, prior.med, prior.joint, prior.warm
admission = prior.admission
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = 'a57027f12418d67f8c6f10f5dc2baa8f315b53f121c574d27193493008e8bfe7'
ANCHOR = amplitude.OUT / 'final_state.json'
ANCHOR_SHA = '59392eb76494c912078cc016aaffbe4b701ea29ca81b4b6d1dd0cb5bcb902189'
FIRST_ATTEMPT = ROOT / 'logs/c010_fm_e9_right_history_wrist_amplitude_LOCAL_20261113_v1'
OUT = ROOT / 'logs/c010_fm_e9_right_history_wrist_amplitude_LOCAL_20261113_v2'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_WRIST_AMPLITUDE_RECONCILIATION'
LIMIT = 45
TOLERANCE = amplitude.TOLERANCE_CM
SPANS = ((30, 40), (40, 50), (50, 60), (0, 60))
ENDPOINTS = ('baseline_history', 'own_history')


def target_interval(baseline, own, reference):
    """Intersect the nonnegative target bands admitted by both costs."""
    before = reference['absolute_error_before_cm']
    after = reference['absolute_error_after_cm']
    intervals = []
    for baseline_sign in (-1, 1):
        for own_sign in (-1, 1):
            a = baseline + baseline_sign * before
            b = own + own_sign * after
            lower = max(0., a - TOLERANCE, b - TOLERANCE)
            upper = min(a + TOLERANCE, b + TOLERANCE)
            if lower <= upper:
                intervals.append((lower, upper))
    pair.require(len(intervals) == 1, 'Unique intersecting wrist target bands')
    target, = reference['feasible_targets']
    lower, upper = intervals[0]
    pair.require(lower <= target['target_cm'] <= upper, 'Published target in cost intersection')
    return target['target_cm'], (lower, upper)


def error_difference_bounds(prediction, comparator, interval):
    lower, upper = interval
    points = [lower, upper, *(x for x in (prediction, comparator) if lower < x < upper)]
    values = [abs(prediction - point) - abs(comparator - point) for point in points]
    return [min(values), max(values)]


def analyze(trajectories, stats, skeleton, published, seam, deps):
    np = deps['np']
    own = trajectories['own_history']
    pair.require(all(np.array_equal(motion[:30], own[:30]) and
                     np.array_equal(motion[:, 141:], own[:, 141:]) for motion in trajectories.values()),
                 'Same first 30 frames and expression across all histories')
    nodes = [skeleton['joint_nodes'][deps['names'].index(hand)] for hand in ('LHand', 'RHand')]
    i, j = np.triu_indices(60, 1)
    squared = {}
    for name, motion in trajectories.items():
        angles = (motion[:, :141].astype(np.float64) * np.maximum(stats[1], .01) + stats[0]).reshape(60, 47, 3)
        position = deps['fk'](angles, skeleton)[2][:, nodes] * 100
        squared[name] = np.square(position[i] - position[j]).sum(-1)

    rows = {}
    for start, stop in SPANS:
        span = f'{start}:{stop}'
        mask = (i >= start) & (j < stop)
        pair.require(int(mask.sum()) == (stop-start)*(stop-start-1)//2, 'Original unordered pair support')
        amplitudes = {name: np.sqrt(values[mask].mean(0)) for name, values in squared.items()}
        rows[span] = {}
        for index, side in enumerate(('left', 'right')):
            ref = published[span][side]
            predictions = {name: float(values[index]) for name, values in amplitudes.items()}
            baseline, own = (predictions[name] for name in ENDPOINTS)
            pair.require(abs(baseline - ref['prediction_before_cm']) <= TOLERANCE and
                         abs(own - ref['prediction_after_cm']) <= TOLERANCE, 'v925 endpoint amplitude parity')
            target, interval = target_interval(baseline, own, ref)
            rows[span][side] = dict(
                target_cm=target, target_interval_cm=interval, predictions_cm=predictions,
                residuals_cm={name: value-target for name, value in predictions.items()},
                absolute_errors_cm={name: abs(value-target) for name, value in predictions.items()},
                right_minus_endpoint_bounds_cm={name: error_difference_bounds(predictions['right_history'],
                    predictions[name], interval) for name in ENDPOINTS}, pair_count=int(mask.sum()),
            )

    counts = {}
    for name in ENDPOINTS:
        bounds = [row['right_minus_endpoint_bounds_cm'][name] for span in rows.values() for row in span.values()]
        counts[name] = dict(lower=sum(upper < -TOLERANCE for _, upper in bounds),
                            higher=sum(lower > TOLERANCE for lower, _ in bounds))
        counts[name]['other'] = len(bounds) - counts[name]['lower'] - counts[name]['higher']
    seam_gain = {side: seam['rows'][side + '_arm']['difference_bounds'][name][1]
                 for side, name in zip(('left', 'right'), ('own_history', 'baseline_history'))}
    pair.require(all(value < 0 for value in seam_gain.values()), 'v934 certified per-arm comparisons')
    return dict(rows=rows, counts=counts, seam_difference_upper_rad2_s6=seam_gain,
                face_exact=True, first_30_exact=True,
                hypothesis_supported=all(count['higher'] == 0 for count in counts.values()))


def main():
    started = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(ANCHOR) == ANCHOR_SHA, 'Frozen v934 and v925')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    first_stop = joint.read(FIRST_ATTEMPT/'STOP.json')
    pair.require(first_stop['reason'] == "'left'" and not (FIRST_ATTEMPT/'result.json').exists(), 'First attempt stopped at seam key lookup')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), contract=state['contract'],
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_wrist_amplitude.py'),
        first_attempt_stop=admission.digest(FIRST_ATTEMPT/'STOP.json'),
        first_attempt_claim=admission.digest(FIRST_ATTEMPT/'claim.json'),
        target_anchor=admission.digest(ANCHOR), case='04000/1234', spans=SPANS, target_tolerance_cm=TOLERANCE,
        hypothesis='Right-only history preserves all eight wrist amplitude costs against both full endpoints.',
        controls='Three bound open predictions with shared first 30 frames, original RMS support and common published targets.',
        cpu_threads=1, limit_seconds=LIMIT, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, target parity, capture identity or time failure. Preserve claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop', 'centroid_serialization_stop'):
            pair.read_bound(state[key])
        published = med.bound_json(joint.read(ANCHOR)['result'])['rows']['04000']['spans']
        seam = med.bound_json(state['result'])
        previous = state
        for _ in range(19):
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
        trajectories = dict(baseline_history=np.concatenate((own[:30], base[30:]), axis=0),
                            right_history=right, own_history=own)
        audit = med.bound_json(evidence['history']['evidence'])
        plan = med.bound_json(med.bound_json(state['contract'])['result'])
        pair.require(audit['capture'] == receipt and receipt['draws'][1] == plan['design']['draws'] and
                     pair.array_hash(right[40:50]) == plan['design']['native_commit_sha256'], 'Exact open capture identities')
        stats = [np.load(pair.read_bound(dict(path=row['path'], sha256=row['sha256'],
                    bytes=(ROOT / row['path']).stat().st_size)), allow_pickle=False).reshape(141) for row in audit['stats']]
        skeleton = metric._source(med.bound_json(info['proposed_contract']['source_binding']), deps['names'], np)
        result = analyze(trajectories, stats, skeleton, published, seam, deps)
        elapsed = time.monotonic()-started
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()), 'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_WRIST_AMPLITUDE_RECONCILIATION', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
