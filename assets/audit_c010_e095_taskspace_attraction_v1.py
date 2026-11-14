"""Independent scalar/pair-difference readback of a fixed distance screen."""
import hashlib
import json
import math
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'logs/c010_e095_local_regressions_CPU_20261102'
OUT = ROOT / 'logs/c010_e095_taskspace_attraction_CPU_20261102'


def read(p):
    return json.loads(Path(p).read_text('utf8'))


def binding(p):
    p = Path(p)
    return dict(path=str(p), bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def write(name, value):
    with (OUT / name).open('x', encoding='utf8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def main():
    assert not (OUT / 'audit_plan_v1.json').exists()
    began = time.monotonic()
    write('audit_plan_v1.json', dict(status='FROZEN_BEFORE_SCALAR_PAIR_DIFFERENCE_AUDIT',
        inputs=[binding(Path(__file__)), binding(OUT / 'all28_taskspace_distance_cells_v1.json'), binding(OUT / 'screen_result_v1.json')],
        method='Scalar math.fsum; centered residual MSE via unique unordered residual-pair differences/n^2; old amplitude from independent point-pair norms',
        explanatory_addendum='After screening exposed a both-distance-decrease exception, derive centered predicted/GT energy and time-aligned cross term for every cell; descriptive only, no new candidate, weights or acceptance threshold',
        new_model_calls=0, new_sampling=0, label_payload_reads=0, parameter_updates=0, AD=0))
    import numpy as np
    positions = np.load(SOURCE / 'world_positions_and_bones_v1.npz', allow_pickle=False)
    cells = read(OUT / 'all28_taskspace_distance_cells_v1.json')['records']
    original = read(SOURCE / 'local_cells_v1.json')['records']
    result = read(OUT / 'screen_result_v1.json')
    plan = read(OUT / 'plan_v1.json')
    for b in plan['inputs']:
        assert binding(b['path']) == b
    count, maximum = 0, 0.0
    def check(a, b, tolerance=1e-9):
        nonlocal count, maximum
        error = abs(a - b)
        assert error < tolerance, (a, b, error)
        count += 1
        maximum = max(maximum, error)
    def pointset(model, c):
        node = 45 if c['hand'] == 'LeftHand' else 13
        return [[float(v) * 100 for v in p] for p in positions[model][c['start']:c['stop'], node]]
    def centered_values(p):
        mean = [math.fsum(v[k] for v in p) / len(p) for k in range(3)]
        return [[v[k] - mean[k] for k in range(3)] for v in p]
    def norm2(v):
        return math.fsum(x*x for x in v)
    def energy(p):
        return math.fsum(norm2(v) for v in p) / len(p)
    def pair_rms(p):
        return math.sqrt(math.fsum(norm2([p[i][k] - p[j][k] for k in range(3)])
                         for i in range(len(p)) for j in range(i+1, len(p))) / (len(p)*(len(p)-1)/2))
    contexts = []
    for c, old in zip(cells, original):
        assert all(c[k] == old[k] for k in ('model', 'hand', 'start', 'stop'))
        y = pointset('gt', c)
        yc = centered_values(y)
        values, context = {}, {}
        for model, key in (('e9', 'baseline'), (c['model'], 'candidate')):
            p = pointset(model, c)
            n = len(p)
            residual = [[p[i][k] - y[i][k] for k in range(3)] for i in range(n)]
            raw = energy(residual)
            mean = norm2([math.fsum(v[k] for v in residual)/n for k in range(3)])
            centered = math.fsum(norm2([residual[i][k]-residual[j][k] for k in range(3)])
                                for i in range(n) for j in range(i+1, n)) / (n*n)
            values[key] = dict(raw_position_MSE_cm2=raw, mean_residual_squared_cm2=mean,
                               centered_trajectory_MSE_cm2=centered)
            for field, value in values[key].items():
                check(value, c[key][field])
            check(abs(pair_rms(p) - pair_rms(y)), c['old_world_amplitude_error_cm'][key])
            pc = centered_values(p)
            pe, ye = energy(pc), energy(yc)
            cross = math.fsum(math.fsum(pc[i][k]*yc[i][k] for k in range(3)) for i in range(n))/n
            check(pe + ye - 2*cross, centered)
            context[key] = dict(predicted_centered_energy_cm2=pe, target_centered_energy_cm2=ye,
                                aligned_cross_cm2=cross, centered_residual_MSE_cm2=centered,
                                predicted_pair_RMS_cm=pair_rms(p), target_pair_RMS_cm=pair_rms(y))
        for field in values['baseline']:
            check(values['candidate'][field] - values['baseline'][field], c['delta'][field])
        for field, key in (('raw_position_MSE_cm2', 'raw_attraction_decreased'),
                           ('centered_trajectory_MSE_cm2', 'centered_attraction_decreased')):
            assert (values['candidate'][field] < values['baseline'][field]) == c[key]
            count += 1
        assert c['old_world_amplitude_error_increased'] == old['world_error_increased']
        contexts.append(dict(model=c['model'], hand=c['hand'], start=c['start'], stop=c['stop'], **context))
    for model in ('control', 'low_lr'):
        rows = [r for r in cells if r['model'] == model and r['stop']-r['start'] == 10]
        bad = [r for r in rows if r['old_world_amplitude_error_increased']]
        expected = dict(native_cells=len(rows), world_amplitude_regressions=len(bad),
            regressions_with_raw_distance_decrease=sum(r['raw_attraction_decreased'] for r in bad),
            regressions_with_centered_distance_decrease=sum(r['centered_attraction_decreased'] for r in bad),
            regressions_with_both_distance_decreases=sum(r['raw_attraction_decreased'] and r['centered_attraction_decreased'] for r in bad))
        assert expected == result['summary'][model]
        count += len(expected)
    write('all28_centered_energy_context_v1.json', dict(records=contexts, status='POST_SCREEN_DESCRIPTIVE_ADDENDUM'))
    receipt = dict(status='PASS', scalar_and_boolean_checks=count, maximum_absolute_difference=maximum,
        cells=28, pairwise_amplitude_checks=56, centered_identity_checks=56,
        actual=dict(new_model_calls=0, new_sampling=0, label_payload_reads=0, parameter_updates=0,
                    new_metric_producer_calls=0, new_motion_generated=0, AD=0),
        seconds=time.monotonic()-began, full_ES_not_evaluated=True, old_quality_STOP=True, queued_actions=[])
    write('independent_readback_v1.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False))
    example = next(c for c in contexts if c['model'] == 'low_lr' and c['hand'] == 'RightHand' and c['start'] == 20 and c['stop'] == 30)
    print(json.dumps(dict(explanatory_both_distance_counterexample=example), ensure_ascii=False))


if __name__ == '__main__':
    main()
