"""Project the v894 seam vector edits onto the factual-to-baseline direction."""
import json
import math
from pathlib import Path
import time

from assets import c010_e9_real_warm_larm_exit_vector_distance as vec


ROOT, CURRENT = vec.ROOT, vec.CURRENT
SOURCE = ROOT / 'logs/c010_fm_e9_larm_proxy_isoamplitude_vector_cost_LOCAL_20261113_v1/final_state.json'
SOURCE_SHA = '75a174a850b2ac2046c6220a1aa805ff774e077a385c4225d90f538d1586252c'
OUT = ROOT / 'logs/c010_fm_e9_larm_proxy_seam_tradeoff_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_LARM_PROXY_CROSS_SEAM_VECTOR_TRADEOFF'
LIMIT = 30


def save(name, value):
    with (OUT / name).open('x', encoding='utf8') as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')


def read(binding):
    return json.loads(vec.bound(binding))


def analyze(finite, audit):
    output = {}
    checks = {}
    for order in (1, 2, 3):
        key = f'D{order}'
        output[key] = {}
        for index, joint in enumerate(('elbow', 'wrist')):
            rows = []
            for end in (30, 31, 32):
                frame = end-order
                profiles = {}
                axis = None
                for name in ('root', 'candidate'):
                    factual = finite['costs']['factual'][name][key]['vector_delta'][frame][index]
                    baseline = finite['costs']['reference'][name][key]['vector_delta'][frame][index]
                    direction = [x-y for x, y in zip(factual, baseline)]
                    if axis is not None:
                        assert all(math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-12) for x, y in zip(direction, axis))
                    axis = direction
                    axis_length = math.sqrt(vec.dot(axis, axis))
                    assert axis_length > 1e-10
                    signed = vec.dot(factual, axis)/axis_length
                    full = vec.dot(factual, factual)
                    lateral = max(0., full-signed**2)
                    to_base = vec.dot(baseline, baseline)
                    assert math.isclose(to_base, (signed-axis_length)**2+lateral, rel_tol=1e-12, abs_tol=1e-12)
                    for ref, observed in (('factual', full), ('reference', to_base)):
                        saved = audit['rows'][key][joint][ref][name]['rows'][end-30]
                        assert saved['endpoint'] == end and math.isclose(saved['squared_distance'], observed, rel_tol=1e-12, abs_tol=1e-12)
                    profiles[name] = dict(signed_projection=signed, axis_squared=signed**2, transverse_squared=lateral,
                                          factual_distance_squared=full, baseline_distance_squared=to_base)
                root, candidate = (profiles[name] for name in ('root', 'candidate'))
                change = {k: candidate[k]-root[k] for k in root}
                assert math.isclose(change['axis_squared']+change['transverse_squared'], change['factual_distance_squared'],
                                    rel_tol=1e-12, abs_tol=1e-12)
                rows.append(dict(endpoint=end, axis_length=axis_length, profiles=profiles, change=change))
            peaks = {name: max(rows, key=lambda row: row['profiles'][name]['factual_distance_squared'])['endpoint']
                     for name in ('root', 'candidate')}
            full_peaks = {name: audit['rows'][key][joint]['factual'][name]['summary']['full']['squared_distance']['peak_endpoint']
                          for name in peaks}
            output[key][joint] = dict(rows=rows, seam_peaks=peaks, full_peaks=full_peaks)
            if order == 3:
                peak = rows[peaks['candidate']-30]
                change = peak['change']
                checks[joint] = (full_peaks['candidate'] == peak['endpoint'] and change['factual_distance_squared'] > 0
                                 and change['signed_projection'] > 0 and change['baseline_distance_squared'] < 0
                                 and change['axis_squared'] > .5*change['factual_distance_squared'])
    return dict(rows=output, checks=checks, hypothesis_supported=all(checks.values()))


def main():
    started = time.monotonic()
    raw = SOURCE.read_bytes()
    assert vec.sha(raw) == SOURCE_SHA
    state = json.loads(raw)
    assert vec.sha(CURRENT.read_bytes()) == state['current_sha256'] and state['next_single_unit'] == UNIT and not state['active_run']
    OUT.mkdir(exist_ok=False)
    save('claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, current_sha256=state['current_sha256'],
        implementation_sha256=vec.sha(Path(__file__).read_bytes()), case='03000/1234', endpoints=[30, 31, 32], orders=[1, 2, 3],
        controls=['factual complete own history', 'complete baseline history', 'v892 uniform root', 'v894 finite candidate'],
        hypothesis='At each elbow/wrist D3 candidate peak, factual squared distance increases, baseline squared distance decreases, and more than half of the factual increase is along the signed direction to baseline.',
        costs=['parallel and transverse distance, both reference distances, retained v894-v895 full-support costs'],
        cpu_threads=1, limit_seconds=LIMIT, model_calls=0, labels=0, training_steps=0, transfer_bytes=0,
        stop='Binding, vector identity, axis resolution or time failure. Preserve STOP.'))
    try:
        for key in vec.INHERITED:
            vec.bound(state[key])
        finite = read(state['source_state'])
        result = analyze(read(finite['result']), read(state['result']))
        elapsed = time.monotonic()-started
        assert elapsed <= LIMIT
        save('result.json', dict(status='COMPLETE_LARM_PROXY_CROSS_SEAM_VECTOR_TRADEOFF', **result,
            seconds=round(elapsed, 3), quality_rows=0, label_reads=0, full_model_calls=0, training_steps=0, transfer_bytes=0))
    except Exception as exc:
        save('STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
