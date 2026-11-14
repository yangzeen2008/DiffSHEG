"""Test single-frame support for the observed next-window wrist RMS increase."""

import itertools
import math
import time

from assets import c010_e9_right_history_next_wrist_pair_support as prior


pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '51bb1c7d100b8735a43de28ff7dd5f3d3eb339de6555be27f579f64b20747329'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_frame_leverage_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_FRAME_LEVERAGE'
LIMIT = 15


def retained_rms_bounds(total, peak_upper, removed, retained):
    # Every removed distance is between zero and the peak upper bound.
    return [math.sqrt(max(0., total-removed*peak_upper**2)/retained),
            math.sqrt(total/retained)]


def analyze(pairs, peaks, rms):
    frames = range(*prior.SPAN)
    expected = set(itertools.combinations(frames, 2))
    n = len(expected)
    removed = len(frames)-1
    retained = n-removed
    pair.require(n == rms['pair_count'] == 45 and removed == 9 and retained == 36,
                 'Original unordered frame-pair support')
    pair.require(pairs['face_exact'] and pairs['first_30_exact'] and pairs['captures'] == 3,
                 'Open v943 capture parity')
    lo, hi = rms['target_interval_cm']
    (_, target_peak_upper), = peaks['target_intervals_cm']
    target_bounds = [retained_rms_bounds(n*lo**2, target_peak_upper, removed, retained)[0],
                     math.sqrt(n*hi**2/retained)]
    prediction_bounds = {}
    for name, value in pairs['full_rms_cm'].items():
        pair.require(abs(value-rms['predictions_cm'][name]) <= prior.TOLERANCE, 'v935 RMS parity')
        prediction_bounds[name] = retained_rms_bounds(n*value**2, peaks['peaks_cm'][name], removed, retained)
    pair.require(min(lo for lo,_ in prediction_bounds.values()) > target_bounds[1],
                 'All retained predictions exceed every feasible retained target RMS')

    rows = {}
    for name in (BASE, OWN):
        comparison = pairs['comparisons'][name]
        entries = comparison['all_pair_changes_cm2']
        changes = {tuple(item['frames']): item['delta'] for item in entries}
        pair.require(len(entries) == n and changes.keys() == expected and
                     all(math.isfinite(d) for d in changes.values()), 'Each pair appears exactly once')
        full = math.fsum(changes.values())
        pair.require(math.isclose(full,comparison['total_sum_change_cm2'],abs_tol=1e-9) and full > 0,
                     'v943 total squared-distance increase reproduced')
        sum_lo = prediction_bounds[RIGHT][0]+prediction_bounds[name][0]
        sum_hi = prediction_bounds[RIGHT][1]+prediction_bounds[name][1]
        rows[name] = {}
        for frame in frames:
            incident = math.fsum(d for endpoints,d in changes.items() if frame in endpoints)
            kept = math.fsum(d for endpoints,d in changes.items() if frame not in endpoints)
            pair.require(math.isclose(incident+kept,full,abs_tol=1e-9), 'Deleted and retained pair sums close')
            mean_delta = kept/retained
            bounds = sorted((mean_delta/sum_lo,mean_delta/sum_hi))
            rows[name][frame] = dict(removed_change_cm2=incident, removed_fraction=incident/full,
                retained_change_cm2=kept, retained_mean_squared_change_cm2=mean_delta,
                retained_rms_error_difference_bounds_cm=bounds,
                sign='higher' if kept > 0 else 'lower' if kept < 0 else 'equal')
        pair.require(math.isclose(math.fsum(row['removed_change_cm2'] for row in rows[name].values()),
                                  2*full,abs_tol=1e-9), 'Each original pair contributes to two frame deletions')
    single_frame = [frame for frame in frames if all(rows[name][frame]['sign'] != 'higher' for name in rows)]
    return dict(rows=rows, counts=dict(original=n, removed=removed, retained=retained),
                retained_target_rms_outer_bounds_cm=target_bounds, retained_prediction_rms_outer_bounds_cm=prediction_bounds,
                frames_eliminating_both_increases=single_frame, hypothesis_supported=bool(single_frame))


def main():
    start = time.monotonic()
    from assets import c010_e9_terminal_warm_window_owner as owner

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v943')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    v942 = med.bound_json(state['source_state'])
    v935 = state
    for _ in range(8):
        v935 = med.bound_json(v935['source_state'])
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), contract=state['contract'],
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_frame_leverage.py'),
        peaks=v942['result'], rms=v935['result'], case='04000/1234', frames=list(range(*prior.SPAN)),
        hypothesis='Removing the incident pairs of one shared frame eliminates the amplitude increase against both full histories.',
        controls='Same open predictions and original scores, 10 leave-one-frame-out supports of 36 pairs each.',
        limit_seconds=LIMIT, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, arithmetic or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop'):
            pair.read_bound(state[key])
        for bound_state in (v935,v942,state):
            pair.require(med.bound_json(bound_state['claim'])['case'] == '04000/1234', 'Shared case')
        pairs = med.bound_json(state['result'])
        peaks = med.bound_json(v942['result'])['rows']['40:50']['right']
        rms = med.bound_json(v935['result'])['rows']['40:50']['right']
        result = analyze(pairs,peaks,rms)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT, 'Bounded JSON analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_FRAME_LEVERAGE', **result,
            seconds=round(elapsed,3), quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start,3), retry=False))
        raise


if __name__ == '__main__':
    main()
