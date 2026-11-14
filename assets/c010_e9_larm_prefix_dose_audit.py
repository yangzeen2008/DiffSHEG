"""Compare saved prefix derivatives with the observed full-window dose response."""
import json
import math
from pathlib import Path
import time

from assets import c010_e9_real_warm_larm_exit_vector_distance as vec


ROOT, CURRENT = vec.ROOT, vec.CURRENT
SOURCE = ROOT / 'logs/c010_fm_e9_larm_centroid_prefix_LOCAL_20261113_v1/final_state.json'
SOURCE_SHA = 'b4b2452181f7b4b82b5db9516f5c4d424ddc7faf072773d670307f6763bbc78c'
OUT = ROOT / 'logs/c010_fm_e9_larm_prefix_dose_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_LARM_TRANSFER_PREFIX_DOSE_PREDICTION_AUDIT'
LIMIT = 30


def save(name, value):
    with (OUT / name).open('x', encoding='utf8') as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')


def load(binding):
    return json.loads(vec.bound(binding))


def analyze(prefix, transfer, uniform, weights):
    dose = [value-uniform for value in weights]
    assert len(dose) == 3
    first_shared = min(prefix['shared_matching_lengths'])
    cases = {}
    for case, value in prefix['rows'].items():
        actual = transfer['rows'][case]['actual_delta_cm']
        expected = transfer['rows'][case]['predicted_delta_cm']
        rows = []
        for row in value['prefixes']:
            contributions = [slope*change for slope, change in zip(row['derivatives_cm'], dose)]
            estimate = math.fsum(contributions)
            error = estimate-actual
            rows.append(dict(frames=row['frames'], contributions_cm=contributions, predicted_cm=estimate,
                signed_error_cm=error, abs_error_cm=abs(error), sign_matches_observation=estimate*actual > 0,
                relative_error=abs(error/actual) if case == '04000' else None,
                within_ten_percent=(abs(error) <= .1*abs(actual)) if case == '04000' else None,
                within_one_micro_cm=abs(error) <= 1e-6))
        assert math.isclose(rows[-1]['predicted_cm'], expected, rel_tol=1e-10, abs_tol=1e-12)
        cases[case] = dict(actual_cm=actual, prefixes=rows)
    first = next(row for row in cases['04000']['prefixes'] if row['frames'] == first_shared)
    return dict(coefficient_delta=dose, first_shared_length=first_shared, rows=cases,
                hypothesis_supported=first['sign_matches_observation'] and first['within_ten_percent'],
                passing_lengths_04000=[row['frames'] for row in cases['04000']['prefixes'] if row['within_ten_percent']])


def main():
    started = time.monotonic()
    raw = SOURCE.read_bytes()
    assert vec.sha(raw) == SOURCE_SHA
    state = json.loads(raw)
    assert vec.sha(CURRENT.read_bytes()) == state['current_sha256'] and state['next_single_unit'] == UNIT and not state['active_run']
    OUT.mkdir(exist_ok=False)
    save('claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, current_sha256=state['current_sha256'],
        implementation_sha256=vec.sha(Path(__file__).read_bytes()), cases=['03000/1234', '04000/1234'], prefix_lengths=list(range(3, 11)),
        controls=['v892 uniform weights', 'v894 frozen weights', 'v898 finite full-window readout'],
        hypothesis='The shortest prefix matching all six derivative signs predicts the 04000 finite full-window loss with correct sign and <=10% relative error.',
        costs=['Signed per-frame contributions and errors', '03000 absolute residual against the 1e-6 cm amplitude scale', 'All previously measured physical costs retained'],
        cpu_threads=1, limit_seconds=LIMIT, full_model_calls=0, label_reads=0, training_steps=0, transfer_bytes=0,
        stop='Binding, full-window numerical parity or time failure. Preserve STOP.'))
    try:
        for key in vec.INHERITED:
            vec.bound(state[key])
        states = {901: state}
        for version in range(900, 891, -1):
            states[version] = load(states[version+1]['source_state'])
        result = analyze(load(state['result']), load(states[898]['result']),
                         load(states[892]['result'])['fraction_retained'], load(states[894]['result'])['weights'])
        elapsed = time.monotonic()-started
        assert elapsed <= LIMIT
        save('result.json', dict(status='COMPLETE_LARM_TRANSFER_PREFIX_DOSE_PREDICTION_AUDIT', **result,
            seconds=round(elapsed, 3), quality_rows=0, label_reads=0, full_model_calls=0, training_steps=0, transfer_bytes=0))
    except Exception as exc:
        save('STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
