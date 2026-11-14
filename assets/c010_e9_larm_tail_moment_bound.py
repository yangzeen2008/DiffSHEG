"""Decompose and bound the omitted-tail error of the saved five-frame predictor."""
import json
import math
from pathlib import Path
import time

from assets import c010_e9_real_warm_larm_exit_vector_distance as vec


ROOT, CURRENT = vec.ROOT, vec.CURRENT
SOURCE = ROOT / 'logs/c010_fm_e9_larm_prefix_dose_LOCAL_20261113_v1/final_state.json'
SOURCE_SHA = 'bb56f9eedfa28c53619be631154eba2f5d3c65fcf6f7e6660aa8a83f10a2cde0'
OUT = ROOT / 'logs/c010_fm_e9_larm_tail_moment_bound_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_LARM_PREFIX_MISSING_TAIL_MOMENT_BOUND'
LIMIT = 30
RADIUS_CM = .1


def save(name, value):
    with (OUT / name).open('x', encoding='utf8') as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')


def read(binding):
    return json.loads(vec.bound(binding))


def sub(a, b):
    return tuple(x-y for x, y in zip(a, b))


def rms(points):
    count = math.comb(len(points), 2)
    total = math.fsum(vec.dot(d, d) for i, p in enumerate(points) for q in points[i+1:] for d in (sub(p, q),))
    return math.sqrt(total/count)


def analyze(geometry, audit):
    results = {}
    for case, capture in geometry['rows'].items():
        points = capture['left_wrist_positions_cm']
        velocities = [tuple(c*x for x in t) for c, t in zip(audit['coefficient_delta'], capture['wrist_tangent_cm'])]
        combined = tuple(math.fsum(axis) for axis in zip(*velocities))
        speed = math.sqrt(vec.dot(combined, combined))
        assert len(points) == 10 and len(velocities) == 3 and speed > 0
        head, tail = points[:5], points[5:]
        head_num, tail_num = (math.fsum(vec.dot(sub(points[k], p), velocity)
                                        for k, velocity in enumerate(velocities) for p in group) for group in (head, tail))
        head_rms, full_rms = rms(head), rms(points)
        full_denominator = 45*full_rms
        prefix = head_num/(10*head_rms)
        full = (head_num+tail_num)/full_denominator
        denominator = head_num/full_denominator-prefix
        missing_tail = tail_num/full_denominator
        actual = audit['rows'][case]['actual_cm']
        expected = {row['frames']: row['predicted_cm'] for row in audit['rows'][case]['prefixes']}
        assert math.isclose(prefix, expected[5], abs_tol=1e-12, rel_tol=1e-10)
        assert math.isclose(full, expected[10], abs_tol=1e-12, rel_tol=1e-10)
        assert math.isclose(full-prefix, denominator+missing_tail, abs_tol=1e-12)

        # A rigid tail shift preserves the prefix and all tail-internal pairs.
        endpoints = []
        for offset in (-RADIUS_CM, RADIUS_CM):
            shift = tuple(offset*x/speed for x in combined)
            moved_tail = [tuple(x+y for x, y in zip(p, shift)) for p in tail]
            moved_rms = rms(head+moved_tail)
            moved_num = head_num+math.fsum(vec.dot(sub(points[k], p), v)
                                            for k, v in enumerate(velocities) for p in moved_tail)
            assert math.isclose(moved_num, head_num+tail_num-5*offset*speed, abs_tol=1e-12)
            endpoints.append(dict(tail_offset_cm=offset, rms_cm=moved_rms, linear_prediction_cm=moved_num/(45*moved_rms)))
        # This also bounds non-rigid per-frame shifts of norm at most r:
        # 25 cross pairs can move by r and 10 tail-tail pairs by 2r.
        rms_lipschitz = math.sqrt((25+4*10)/45)
        rms_min = full_rms-rms_lipschitz*RADIUS_CM
        assert rms_min > 0
        bound = (5*speed/45 + abs(full)*rms_lipschitz)*RADIUS_CM/rms_min
        assert all(abs(row['linear_prediction_cm']-full) <= bound for row in endpoints)
        results[case] = dict(prefix_rms_cm=head_rms, full_rms_cm=full_rms, prefix_prediction_cm=prefix,
            full_prediction_cm=full, observed_finite_cm=actual, denominator_adjustment_cm=denominator,
            omitted_projection_adjustment_cm=missing_tail, head_numerator_cm2=head_num, tail_numerator_cm2=tail_num,
            full_linear_to_finite_residual_cm=full-actual, perturbed_prediction_bound_cm=bound,
            combined_wrist_tangent_cm=combined, rigid_tail_witnesses=endpoints)
    row = results['04000']
    # The optimal single estimate under relative error for two same-sign
    # witness values is their harmonic mean in magnitude.
    witnesses = sorted(abs(item['linear_prediction_cm']) for item in row['rigid_tail_witnesses'])
    assert all(item['linear_prediction_cm'] < 0 for item in row['rigid_tail_witnesses'])
    lower_bound = (witnesses[1]-witnesses[0])/sum(witnesses)
    checks = dict(denominator_accounts_for_majority=abs(row['denominator_adjustment_cm']) > abs(row['omitted_projection_adjustment_cm']),
                  shared_prefix_cannot_certify_ten_percent=lower_bound > .10)
    return dict(rows=results, checks=checks, worst_case_relative_error_lower_bound=lower_bound,
                hypothesis_supported=all(checks.values()))


def main():
    started = time.monotonic()
    raw = SOURCE.read_bytes()
    assert vec.sha(raw) == SOURCE_SHA
    state = json.loads(raw)
    assert vec.sha(CURRENT.read_bytes()) == state['current_sha256'] and state['next_single_unit'] == UNIT and not state['active_run']
    OUT.mkdir(exist_ok=False)
    save('claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, current_sha256=state['current_sha256'],
        implementation_sha256=vec.sha(Path(__file__).read_bytes()), cases=['03000/1234', '04000/1234'],
        controls='Same five-frame prefix, stored three tangents and frozen coefficient delta',
        tail_radius_cm=RADIUS_CM, witness='Rigid tail shifts along plus/minus aggregate wrist tangent',
        hypothesis='For 04000, restoring the full denominator contributes more than the omitted projection, and same-prefix geometric witnesses force >10% worst-case relative linear prediction error.',
        costs=['Signed head/tail projection, RMS denominator and finite residual', 'Previously measured motion costs retained'],
        cpu_threads=1, limit_seconds=LIMIT, full_model_calls=0, label_reads=0, training_steps=0, transfer_bytes=0,
        stop='Binding, closure, witness validity or time failure. Preserve STOP.'))
    try:
        for key in vec.INHERITED:
            vec.bound(state[key])
        prefix = read(state['source_state'])
        support = read(prefix['source_state'])
        tangent = read(support['source_state'])
        result = analyze(read(tangent['result']), read(state['result']))
        elapsed = time.monotonic()-started
        assert elapsed <= LIMIT
        save('result.json', dict(status='COMPLETE_LARM_PREFIX_MISSING_TAIL_MOMENT_BOUND', **result,
            seconds=round(elapsed, 3), quality_rows=0, label_reads=0, full_model_calls=0, training_steps=0, transfer_bytes=0))
    except Exception as exc:
        save('STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
