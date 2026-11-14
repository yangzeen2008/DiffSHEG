"""Read authenticated scalar powers, never model/array payloads."""
import collections
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs/c010_existing_field_alignment_JSON_20261108_v1'
QUESTION = ROOT / 'logs/c010_causal_synthesis_v6_JSON_20261108_v1/next_existing_scalar_question.json'
BASE = ROOT / 'logs/c010_e9_field_spectrum_CPU_20261108_v3'
EPS_FACTOR = 128 * sys.float_info.epsilon


def binding(path):
    raw = path.read_bytes()
    return dict(path=str(path.relative_to(ROOT)), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def read_bound(path, expected):
    raw = path.read_bytes()
    assert len(raw) == expected['bytes']
    assert hashlib.sha256(raw).hexdigest() == expected['sha256'], str(path)
    return json.loads(raw)


def write_json(name, value):
    with (OUT / name).open('x', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def decompose(key, band, rows):
    p = math.fsum(r['prediction_power'] for r in rows)
    t = math.fsum(r['target_power'] for r in rows)
    e = math.fsum(r['residual_power'] for r in rows)
    j = (p + t - e) / 2
    tol = EPS_FACTOR * max(p, t, e, abs(j), 1e-300)
    assert p >= 0 and t >= 0 and e >= 0
    assert abs(j) <= math.sqrt(p * t) + tol, (key, band, 'Cauchy')
    a = j / t if t > 0 else None
    parallel = t * (a - 1) ** 2 if a is not None else None
    orthogonal = p - j * j / t if t > 0 else None
    closure = parallel + orthogonal - e if t > 0 else None
    if t > 0:
        assert parallel >= -tol and orthogonal >= -tol
        assert abs(closure) <= 4 * tol, (key, band, closure, tol)
    parallel_fraction = parallel / e if t > 0 and e > 0 else None
    orthogonal_fraction = orthogonal / e if t > 0 and e > 0 else None
    if parallel_fraction is None:
        majority = 'UNDEFINED_ZERO_TARGET_OR_ERROR'
    elif abs(parallel - orthogonal) <= 4 * tol:
        majority = 'NUMERICALLY_EQUAL'
    else:
        majority = 'PARALLEL' if parallel > orthogonal else 'ORTHOGONAL'
    # No clipping of cancellation signs, cosine, coefficients or fractions.
    return dict(source=key[0], prefix=key[1], flow_time=key[2], group=key[3], band=band,
                free_frames=rows[0]['free_frames'], frequency_count=len(rows),
                P=p, T=t, E=e, J=j, target_projection_coefficient=a,
                prediction_target_norm_ratio=math.sqrt(p / t) if t > 0 else None,
                prediction_target_cosine=j / math.sqrt(p * t) if p > 0 and t > 0 else None,
                parallel_error=parallel, orthogonal_error=orthogonal,
                parallel_fraction=parallel_fraction, orthogonal_fraction=orthogonal_fraction,
                majority=majority, raw_closure_error=closure, fp64_power_tolerance=tol,
                field_residual_mse=e / rows[0]['free_frames'])


def main():
    started = time.perf_counter()
    question = json.loads(QUESTION.read_text(encoding='utf-8'))
    terminal = json.loads((BASE / 'final_state.json').read_text(encoding='utf-8'))
    original = next(b for b in terminal['bindings']
                    if b['path'].replace('\\', '/').endswith('/measurements.json'))
    assert original == question['input_binding']
    assert binding(ROOT / question['producer_source']['path']) == question['producer_source']
    # The earlier completed source-identifiability artifact authenticates this plan.
    previous = json.loads((ROOT / 'logs/c010_e9_spectral_identifiability_CPU_20261108_v1/result.json').read_text(encoding='utf-8'))
    expected_plan = next(b for b in previous['input_bindings']
                         if b['path'].replace('\\', '/').endswith('/plan.json'))
    plan = read_bound(BASE / 'plan.json', expected_plan)
    data = read_bound(BASE / 'measurements.json', original)
    fields, states = data['fields'], data['states']
    assert len(fields) == 1920 and len(states) == 8
    cases = {c['clip']: c['cache_index'] for c in plan['cases']}
    expected_keys = set(itertools.product(cases, plan['prefix_lengths'], plan['flow_times'], plan['coordinate_groups']))
    assert len(expected_keys) == 80
    groups = collections.defaultdict(list)
    for r in fields:
        assert r['source'] in cases and r['cache_index'] == cases[r['source']]
        assert r['free_frames'] == 34 - r['prefix']
        for name in ('prediction_power', 'target_power', 'residual_power', 'mse_contribution'):
            assert math.isfinite(r[name]) and r[name] >= 0
        assert abs(r['mse_contribution'] - r['residual_power'] / r['free_frames']) <= EPS_FACTOR * max(r['residual_power'], 1e-300)
        groups[(r['source'], r['prefix'], r['flow_time'], r['group'])].append(r)
    assert set(groups) == expected_keys
    rows = []
    state_mse = {(r['source'], r['prefix'], r['flow_time']): r['free_MSE_FP64'] for r in states}
    for key, rs in sorted(groups.items()):
        rs.sort(key=lambda r: r['frequency_index'])
        n = 34 - key[1]
        assert [r['frequency_index'] for r in rs] == list(range(n))
        for r in rs:
            assert r['frequency_hz'] == r['frequency_index'] * 15 / (2 * n)
        dc, ac = decompose(key, 'DC', rs[:1]), decompose(key, 'AC', rs[1:])
        rows.extend((dc, ac))
        if key[3] == 'all_motion':
            total = (dc['E'] + ac['E']) / n
            assert abs(total - state_mse[key[:3]]) <= 1e-12 * max(total, state_mse[key[:3]], 1e-300)
    primary = [r for r in rows if r['group'] == 'all_motion' and r['band'] == 'AC']
    assert len(rows) == 160 and len(primary) == 8
    counts = dict(collections.Counter(r['majority'] for r in primary))
    final_question = all(r['majority'] == 'PARALLEL' for r in primary)
    contrasts = []
    index = {(r['source'], r['prefix'], r['flow_time'], r['group'], r['band']): r for r in rows}
    for r in primary:
        if r['flow_time'] != .25:
            continue
        later = index[(r['source'], r['prefix'], .75, 'all_motion', 'AC')]
        contrasts.append(dict(source=r['source'], prefix=r['prefix'],
            field_E_ratio=later['E'] / r['E'],
            parallel_ratio=later['parallel_error'] / r['parallel_error'] if r['parallel_error'] else None,
            orthogonal_ratio=later['orthogonal_error'] / r['orthogonal_error'] if r['orthogonal_error'] else None,
            scope='Same source/noise/prefix support, two bridge times; not optimization or rollout comparison.'))
    for name, selected in [('all_160_group_bands.csv', rows), ('primary_8_AC_states.csv', primary)]:
        with (OUT / name).open('x', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(selected)
    result = dict(status='COMPLETE_EXISTING_FIELD_ALIGNMENT_SCALARS_NOT_QUALITY',
        input_binding=original, source_binding=binding(Path(__file__)),
        question_binding=binding(QUESTION), original_plan_binding=expected_plan,
        original_frequency_rows=1920, derived_group_band_cells=160, primary_cells=8,
        primary_majority_counts=counts, all_eight_parallel_majority=final_question,
        primary=primary, all_group_bands=rows, primary_time_contrasts=contrasts,
        verification=dict(complete_original_coverage=True, frequency_coverage=True,
            Cauchy_and_component_closure=True, all_motion_original_MSE_reproduced=True,
            fp64_tolerance_factor=EPS_FACTOR,
            max_absolute_closure=max(abs(r['raw_closure_error']) for r in rows if r['raw_closure_error'] is not None)),
        model_calls=0, array_reads=0, updates=0, remote_roles=0, quality_measurements_added=0,
        limitations=['U=Z-Y contains noise and conditional irreducibility; paired target is not a unique correct motion.',
            'Projection/orthogonal refer to group coefficient vectors, not physical amplitude, causal fractions or time misalignment.',
            'No gain/filter/projection recipe, new quality gate, p-value or independent population inference.'],
        elapsed_seconds=time.perf_counter() - started)
    write_json('result.json', result)
    assert binding(BASE / 'measurements.json') == original
    print(json.dumps(dict(status=result['status'], counts=counts,
        all_eight_parallel_majority=final_question, primary=[{
            k:r[k] for k in ('source','prefix','flow_time','parallel_fraction','orthogonal_fraction',
                            'target_projection_coefficient','prediction_target_cosine')}
            for r in primary], elapsed_seconds=result['elapsed_seconds']), ensure_ascii=False))


if __name__ == '__main__':
    OUT.mkdir(exist_ok=False)
    try:
        main()
    except BaseException as exc:
        write_json('STOP.json', dict(status='STOP_EXISTING_SCALAR_ANALYSIS', error=repr(exc),
                                    traceback=traceback.format_exc(), model_calls=0, updates=0))
        raise
