"""Test whether randomized full-history endpoints match right-only history."""

import math
import time

from assets import c010_e9_right_history_world_wrist_position as prior


pair, med, joint = prior.pair, prior.med, prior.joint
admission = prior.admission
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '42f076adfce604fd9e9ee21f14422434e641a0d915c16e510cdf0aa8cb19be5a'
OUT = ROOT / 'logs/c010_fm_e9_right_history_endpoint_mixture_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_FULL_ENDPOINT_MIXTURE_DOMINANCE'
LIMIT = 15
TOLERANCE = 1e-9


def cost_row(base, own, right_bounds):
    lo, hi = right_bounds
    pair.require(all(math.isfinite(x) for x in (base, own, lo, hi)) and 0 <= lo <= hi and
                 min(base, own) >= 0, 'Finite nonnegative cost interval')
    return dict(baseline=base, own=own, right_bounds=[lo, hi])


def constraints(rows, bound_index):
    lower, upper = (0., 'p >= 0'), (1., 'p <= 1')
    impossible = []
    fields = {}
    for field, row in rows.items():
        base, own = row['baseline'], row['own']
        target = row['right_bounds'][bound_index] + TOLERANCE
        slope = own-base
        if slope == 0:
            fields[field] = dict(operator='constant', feasible=base <= target)
            if base > target:
                impossible.append(field)
            continue
        threshold = (target-base)/slope
        if slope < 0:
            lower = max(lower, (threshold, field))
            operator = '>='
        else:
            upper = min(upper, (threshold, field))
            operator = '<='
        fields[field] = dict(operator=operator, threshold=threshold)
    return dict(lower=lower, upper=upper, infeasible_constants=impossible,
                feasible=not impossible and lower[0] <= upper[0],
                gap=max(0.,lower[0]-upper[0]), fields=fields)


def analyze(amplitude, d3, position):
    pair.require(all(packet['face_exact'] and packet['first_30_exact'] and packet['captures'] == 3
                     for packet in (amplitude,d3,position)), 'Same fixed prefix and face on three captures')
    rows = {}
    for span, sides in amplitude['rows'].items():
        for side, row in sides.items():
            values = row['absolute_errors_cm']
            rows[f'amplitude/{span}/{side}'] = cost_row(values[BASE], values[OWN], [values[RIGHT]]*2)
    for side, regions in d3['rows'].items():
        for region, row in regions.items():
            values = row['published_errors_m_s3']
            rows[f'd3_rms/{region}/{side}'] = cost_row(values[BASE], values[OWN], row['right_absolute_error_bounds_m_s3'])
    for side, regions in position['rows'].items():
        for region, row in regions.items():
            values = row['reference_mse_cm2']
            rows[f'position/{region}/{side}'] = cost_row(math.sqrt(values[BASE]), math.sqrt(values[OWN]),
                                                        row['right_rms_bounds_cm'])
    pair.require(len(rows) == 20, 'Eight amplitude, six D3 RMS and six position costs')
    groups = {name: {key: row for key, row in rows.items() if key.startswith(name+'/')}
              for name in ('amplitude','d3_rms','position')}
    groups['all'] = rows
    results = {name: dict(conservative=constraints(group,0), optimistic=constraints(group,1))
               for name,group in groups.items()}
    pair.require(all(not result['conservative']['feasible'] or result['optimistic']['feasible']
                     for result in results.values()), 'Feasibility must be monotone')
    return dict(rows=rows, results=results, hypothesis_supported=results['all']['optimistic']['feasible'])


def main():
    start = time.monotonic()
    from assets import c010_e9_terminal_warm_window_owner as owner

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v938')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), contract=state['contract'],
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_endpoint_mixture.py'),
        hypothesis='Some fixed probability of selecting full own history matches or beats right-only history on all 20 expected costs.',
        design='04000/1234; mix per-trajectory scalar costs, use original field units, no aggregation across metrics.',
        limit_seconds=LIMIT, tolerance=TOLERANCE, full_model_calls=0, training_steps=0, label_reads=0,
        transfer_bytes=0, stop='Binding, case, finite cost or time failure; retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop'):
            pair.read_bound(state[key])
        v937 = med.bound_json(state['source_state'])
        v936 = med.bound_json(v937['source_state'])
        v935 = med.bound_json(v936['source_state'])
        packets = [med.bound_json(s['result']) for s in (v935,v936,state)]
        for s in (v935,v936,state):
            pair.require(med.bound_json(s['claim'])['case'] == '04000/1234', 'Shared case binding')
        result = analyze(*packets)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT, 'Bounded JSON analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_FULL_ENDPOINT_MIXTURE_DOMINANCE', **result,
            seconds=round(elapsed,3), quality_rows=0, full_model_calls=0, training_steps=0, label_reads=0,
            transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start,3), retry=False))
        raise


if __name__ == '__main__':
    main()
