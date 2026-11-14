"""Decompose the stored world-coordinate differences of the v887 edit."""
import hashlib
import json
import math
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[1]
CURRENT = ROOT / 'paper-workbench/C010_CURRENT.md'
SOURCE = ROOT / 'logs/c010_fm_e9_real_warm_larm_exit_finite_LOCAL_20261113_v1/final_state.json'
SOURCE_SHA = '29b471903f7ed1f0d427c8ddd8da0d5abfb4dbbe92d021348c603949e6154a4a'
OUT = ROOT / 'logs/c010_fm_e9_real_warm_larm_exit_vector_distance_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_REAL_WARM_LARM_EXIT_VECTOR_DISTANCE_CHECK'
INHERITED = ('prior_stop', 'deferred_complement', 'serialization_stop', 'first_attempt_stop', 'numerical_stop')
LIMIT_SECONDS = 30


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bound(binding):
    raw = (ROOT / binding['path']).read_bytes()
    assert len(raw) == binding['bytes'] and sha(raw) == binding['sha256'], binding['path']
    return raw


def save(name, value):
    with (OUT / name).open('x', encoding='utf8') as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


def decompose(reference, delta, energy):
    size = dot(reference, reference)
    squared = dot(delta, delta)
    projection = dot(reference, delta)
    assert math.isclose(2 * projection + squared, energy, rel_tol=1e-9, abs_tol=1e-11)
    parallel = projection / math.sqrt(size) if size else None
    transverse_squared = max(0., squared - parallel**2) if parallel is not None else None
    actual = [x + y for x, y in zip(reference, delta)]
    angle = math.atan2(math.sqrt(transverse_squared), math.sqrt(size) + parallel) if size and dot(actual, actual) else None
    return dict(energy_delta=energy, squared_distance=squared, interaction=2 * projection,
                parallel=parallel, transverse_squared=transverse_squared, angle_rad=angle)


def summarize(rows):
    output = {}
    for name, selected in (('full', rows), ('exit', [row for row in rows if row['endpoint'] >= 33])):
        stats = {}
        for key in ('squared_distance', 'transverse_squared', 'angle_rad', 'energy_delta', 'interaction'):
            defined = [row for row in selected if row[key] is not None]
            peak = max(defined, key=lambda row: abs(row[key])) if defined else None
            stats[key] = dict(sum=math.fsum(row[key] for row in defined), peak=peak[key] if peak else None,
                              peak_endpoint=peak['endpoint'] if peak else None, undefined=len(selected) - len(defined))
        output[name] = stats
    return output


def analyze(world, finite):
    result = {}
    for order in ('D1', 'D2', 'D3'):
        old, new = world['rows'][order], finite['world'][order]
        assert old['endpoints'] == new['endpoints']
        record = {}
        for index, joint in ((2, 'elbow'), (3, 'wrist')):
            variants = {}
            for variant, name in enumerate(('abrupt', 'finite')):
                rows = []
                for frame, endpoint in enumerate(old['endpoints']):
                    reference = old['factual_vectors'][frame][index]
                    delta = new['vector_deltas'][variant][frame][index]
                    energy = new['energy_deltas'][variant][frame][index]
                    if name == 'abrupt':
                        assert delta == old['abrupt']['vector_delta'][frame][index]
                        assert math.isclose(energy, old['abrupt']['energy_delta'][frame][index], rel_tol=1e-9, abs_tol=1e-11)
                    rows.append(dict(endpoint=endpoint, **decompose(reference, delta, energy)))
                variants[name] = dict(rows=rows, summary=summarize(rows))
            record[joint] = variants
        result[order] = record
    d3 = result['D3']['wrist']
    checks = {key: d3['finite']['summary']['exit'][key]['sum'] < d3['abrupt']['summary']['exit'][key]['sum']
              for key in ('squared_distance', 'transverse_squared')}
    return dict(rows=result, checks=checks, hypothesis_supported=all(checks.values()))


def main():
    start = time.monotonic()
    raw = SOURCE.read_bytes()
    assert sha(raw) == SOURCE_SHA
    state = json.loads(raw)
    assert sha(CURRENT.read_bytes()) == state['current_sha256'] and state['next_single_unit'] == UNIT and not state['active_run']
    OUT.mkdir(exist_ok=False)
    save('claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, current_sha256=state['current_sha256'],
        implementation_sha256=sha(Path(__file__).read_bytes()), case='04000', controls=['factual', 'v882 abrupt', 'v887 finite'],
        hypothesis='Wrist exit D3 total squared vector distance and total squared transverse displacement both decrease versus abrupt.',
        costs=['world D1/D2/D3 endpoint energy, interaction, vector distance and angular deviation', 'exit and full support peaks',
               'retained v887 posture, wrist amplitude and expression invariants', 'GT and perceptual endpoints unknown'],
        support='30 through 34+order, exit from 33', json_only=True, cpu_threads=1, limit_seconds=LIMIT_SECONDS,
        model_calls=0, labels=0, training_steps=0, transfer_bytes=0,
        stop='Binding, identity or time failure. Retain STOP and do not retry automatically.'))
    try:
        for key in INHERITED:
            bound(state[key])
        sensitivity = json.loads(bound(state['source_state']))
        world_state = json.loads(bound(sensitivity['source_state']))
        result = analyze(json.loads(bound(world_state['result'])), json.loads(bound(state['result'])))
        elapsed = time.monotonic() - start
        assert elapsed <= LIMIT_SECONDS
        save('result.json', dict(status='COMPLETE_REAL_WARM_LARM_EXIT_VECTOR_DISTANCE_CHECK', **result,
            seconds=round(elapsed, 3), quality_rows=0, label_reads=0, full_model_calls=0,
            training_steps=0, transfer_bytes=0, naturalness='UNKNOWN', coordination='UNKNOWN', contact='UNKNOWN'))
    except Exception as exc:
        save('STOP.json', dict(reason=str(exc), seconds=round(time.monotonic() - start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
