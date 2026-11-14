"""Audit the stored v894 vector costs against both open history references."""
import json
import math
from pathlib import Path
import time

from assets import c010_e9_real_warm_larm_exit_vector_distance as vectors


ROOT, CURRENT = vectors.ROOT, vectors.CURRENT
SOURCE = ROOT / 'logs/c010_fm_e9_larm_proxy_isoamplitude_finite_LOCAL_20261113_v1/final_state.json'
SOURCE_SHA = '69b603166d1d7dc8ac9bb5029ba30e50838cee802d1fa56e3dba70f8af759fd6'
OUT = ROOT / 'logs/c010_fm_e9_larm_proxy_isoamplitude_vector_cost_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_LARM_PROXY_ISOAMPLITUDE_VECTOR_COST'
LIMIT = 30


def save(name, value):
    with (OUT / name).open('x', encoding='utf8') as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')


def add(a, b):
    return [x+y for x, y in zip(a, b)]


def subtract(a, b):
    return [x-y for x, y in zip(a, b)]


def analyze(finite, factorial):
    rows = {}
    for order in (1, 2, 3):
        key = f'D{order}'
        records = {origin: finite['costs'][origin] for origin in ('reference', 'factual')}
        base = factorial['rows']['reference']['world_vectors'][key]
        rows[key] = {}
        for index, joint in ((0, 'elbow'), (1, 'wrist'), (2, 'right_wrist')):
            by_origin = {origin: {profile: [] for profile in ('root', 'candidate')} for origin in records}
            for endpoint in range(30, 33+order):
                frame = endpoint-order
                ref = base[frame][index]
                root_to_ref = records['reference']['root'][key]['vector_delta'][frame][index]
                root_to_fact = records['factual']['root'][key]['vector_delta'][frame][index]
                fact = add(ref, subtract(root_to_ref, root_to_fact))
                for profile in ('root', 'candidate'):
                    actual = []
                    for origin, vector in (('reference', ref), ('factual', fact)):
                        block = records[origin][profile][key]
                        assert block['first_endpoint'] == order
                        delta = block['vector_delta'][frame][index]
                        energy = block['energy_delta'][frame][index]
                        actual.append(add(vector, delta))
                        by_origin[origin][profile].append(dict(endpoint=endpoint, **vectors.decompose(vector, delta, energy)))
                    assert all(math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-12) for x, y in zip(*actual))
                    if joint == 'right_wrist':
                        assert not any(records['factual'][profile][key]['vector_delta'][frame][index])
            rows[key][joint] = {origin: {profile: dict(rows=seq, summary=vectors.summarize(seq))
                                        for profile, seq in profiles.items()} for origin, profiles in by_origin.items()}
    primary = rows['D3']['wrist']['factual']
    checks = {name: primary['candidate']['summary']['exit'][name]['sum'] < primary['root']['summary']['exit'][name]['sum']
              for name in ('squared_distance', 'transverse_squared')}
    return dict(rows=rows, checks=checks, hypothesis_supported=all(checks.values()))


def main():
    started = time.monotonic()
    raw = SOURCE.read_bytes()
    assert vectors.sha(raw) == SOURCE_SHA
    state = json.loads(raw)
    assert vectors.sha(CURRENT.read_bytes()) == state['current_sha256'] and state['next_single_unit'] == UNIT and not state['active_run']
    OUT.mkdir(exist_ok=False)
    save('claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, current_sha256=state['current_sha256'],
        implementation_sha256=vectors.sha(Path(__file__).read_bytes()), case='03000/1234',
        controls=['complete baseline history', 'complete own history', 'v892 uniform root', 'v894 finite candidate'],
        hypothesis='Against factual own history, both summed squared vector distance and summed squared transverse distance fall for left wrist exit D3.',
        support='Endpoints 30 through 32+order, exit from 33; both references; original unedited suffix retained',
        costs=['per-endpoint D1/D2/D3 vector distance, angle and energy interaction', 'exit and full support peaks', 'v894 amplitude and pose retained'],
        cpu_threads=1, limit_seconds=LIMIT, model_calls=0, labels=0, training_steps=0, transfer_bytes=0,
        stop='Binding, energy/vector identity or time failure. Preserve STOP.'))
    try:
        for key in vectors.INHERITED:
            vectors.bound(state[key])
        sensitivity = json.loads(vectors.bound(state['source_state']))
        uniform = json.loads(vectors.bound(sensitivity['source_state']))
        factorial = json.loads(vectors.bound(uniform['source_state']))
        result = analyze(json.loads(vectors.bound(state['result'])), json.loads(vectors.bound(factorial['result'])))
        elapsed = time.monotonic()-started
        assert elapsed <= LIMIT
        save('result.json', dict(status='COMPLETE_LARM_PROXY_ISOAMPLITUDE_VECTOR_COST', **result,
            seconds=round(elapsed, 3), quality_rows=0, label_reads=0, full_model_calls=0, training_steps=0, transfer_bytes=0))
    except Exception as exc:
        save('STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
