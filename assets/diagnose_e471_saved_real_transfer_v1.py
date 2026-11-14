"""Read-only, standard-library diagnosis of already saved E470/E463 outputs.

No framework imports, subprocesses, model calls, candidate construction or solve.
Exact fractions attribute saved Float64 differences without changing acceptance.
"""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
import ast
import hashlib
import json
import math
import os
import struct
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NS = 'logs/e471_saved_real_transfer_diagnosis_20261020'
OUT = ROOT / NS
SCOPE = 'logs/e470_real_fixed_point_20261020_v2/next_CPU_saved_real_point_diagnosis_scope_v1.json'
SCOPE_SHA = '2c3aafe28f673d023e7b5b615ba11d98c8dd5ff5a6e72e19363fc5c9f214110b'
START = time.monotonic()
INPUTS = {}


def check(ok, message):
    if not ok:
        raise RuntimeError(message)
    if time.monotonic() - START > 120:
        raise RuntimeError('120 second CPU analysis deadline')


def snap(path):
    p = ROOT / path
    raw = p.read_bytes()
    return dict(path=path, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def read(b):
    check(snap(b['path']) == b, 'Frozen input binding: ' + b['path'])
    INPUTS[b['path']] = b
    return json.loads((ROOT / b['path']).read_bytes())


def save(name, value):
    data = (json.dumps(value, ensure_ascii=False, sort_keys=True,
                       separators=(',', ':'), allow_nan=False) + '\n').encode('utf8')
    check(len(data) < 16 << 20, 'Bounded output metadata')
    with (OUT / name).open('xb') as f:
        check(f.write(data) == len(data), 'Complete exclusive output')
    return snap(NS + '/' + name)


def arrays(b):
    check(snap(b['path']) == b, 'Frozen saved output')
    INPUTS[b['path']] = b
    result = {}
    with zipfile.ZipFile(ROOT / b['path']) as z:
        for name in z.namelist():
            raw = z.read(name)
            check(raw[:8] == b'\x93NUMPY\x01\x00', 'Original NPY1 format')
            n = struct.unpack('<H', raw[8:10])[0]
            meta = ast.literal_eval(raw[10:10+n].decode('latin1'))
            check(not meta['fortran_order'] and meta['descr'] in ('<f8', '<f4', '|b1'), 'Original dtype/order')
            view = memoryview(raw[10+n:]).cast({'<f8': 'd', '<f4': 'f', '|b1': 'B'}[meta['descr']])
            check(len(view) == math.prod(meta['shape']) and all(math.isfinite(v) for v in view), 'Finite complete saved array')
            result[name[:-4]] = (tuple(meta['shape']), view)
    return result


def stats(indices, anchor, proxy, actual):
    indices = list(indices)
    sq = math.fsum((actual[i]-proxy[i])**2 for i in indices)
    psq = math.fsum((proxy[i]-anchor[i])**2 for i in indices)
    asq = math.fsum((actual[i]-anchor[i])**2 for i in indices)
    biggest = max(indices, key=lambda i: abs(actual[i]-proxy[i]))
    return dict(coordinates=len(indices), squared_real_minus_proxy=sq,
                squared_proxy_minus_anchor=psq, squared_real_minus_anchor=asq,
                residual_over_proxy_step_norm=math.sqrt(sq/psq) if psq else None,
                rms_real_minus_proxy=math.sqrt(sq/len(indices)),
                max_absolute_difference=abs(actual[biggest]-proxy[biggest]),
                max_coordinate=dict(flat_index=biggest, frame=biggest//192,
                                    model_channel=biggest % 192))


def main():
    check(not OUT.exists(), 'Fresh diagnosis namespace')
    scope_binding = snap(SCOPE)
    check(scope_binding['sha256'] == SCOPE_SHA, 'Original authorized diagnosis scope')
    scope = read(scope_binding)
    for key, b in scope.items():
        if key.endswith('_binding'):
            check(snap(b['path']) == b, 'All scope artifacts intact')
            INPUTS[b['path']] = b
    details = read(scope['original_details_binding'])
    plan = read(scope['original_execution_plan_binding'])
    physical = read(plan['physical_plan_binding'])
    model = read(physical['inputs']['model']['binding'])
    proxy_path = 'logs/e463_selected_physical_proxy_20261019/physical_metrics_and_all5985_primitive_diagnostics_v1.json'
    # Freeze the existing E463 detail SHA recorded in its completed CPU review.
    # Its saved proxy must also match the independently pinned E470 scope proxy.
    proxy_b = dict(path=proxy_path, bytes=2099874,
                   sha256='f38105c90a728724ada3d759fe7dcdb092628c9b410c8edc535ed3c27c68f09e')
    proxy_details = read(proxy_b)
    for protected in plan['protected']:
        b = protected['binding']
        check(snap(b['path']) == b, 'Original model/trainer/manuscript preserved')
        INPUTS[b['path']] = b
    check(proxy_details['proxy_binding'] == scope['proxy_binding'], 'Same immutable output proxy')
    n = details['native']; pn = proxy_details['original_evaluator_diagnostics']
    caps = {r['metric']: r['original_native_cap'] for r in model['native173_original_direct_guards']}
    check(len(caps) == 173 and n['profiles']['anchor_E346'] == pn['profiles']['anchor_E346'], 'Same original anchor and 173 guards')
    metrics = []
    for key, cap in sorted(caps.items()):
        a = n['profiles']['anchor_E346'][key]
        p = pn['profiles']['fixed_candidate'][key]
        r = n['profiles']['fixed_candidate'][key]
        check(p <= cap, 'Original proxy all173 passed')
        ap, rp = a <= cap, r <= cap
        transition = ('retained' if rp else 'new_failure') if ap else ('resolved' if rp else 'old_failure_remaining')
        metrics.append(dict(metric=key, original_cap=cap, anchor=a, proxy=p, actual=r,
                            anchor_slack=float(F(cap)-F(a)), proxy_slack=float(F(cap)-F(p)),
                            actual_slack=float(F(cap)-F(r)), real_minus_proxy=float(F(r)-F(p)),
                            margin_consumption_ratio=float((F(r)-F(p))/(F(cap)-F(p))) if p < cap else None,
                            actual_minus_anchor=r-a, numerically_worsened=r>a, transition=transition))
    counts = {key: sum(r['transition'] == key for r in metrics)
              for key in ('resolved', 'old_failure_remaining', 'retained', 'new_failure')}
    check(counts == dict(resolved=22, old_failure_remaining=4, retained=141, new_failure=6)
          and sum(x['numerically_worsened'] for x in metrics) == 35, 'All original gains and regressions reproduced')
    old_rows = model['primitive_rows']; pr = proxy_details['all5985_primitive_comparisons']; rr = details['all5985_actual_values']
    check(len(old_rows) == len(pr) == len(rr) == 5985, 'All physical primitives retained')
    primitives = []; sides = []; all_crossed = []
    for i, (old, prox, real) in enumerate(zip(old_rows, pr, rr)):
        check(old['index'] == prox['index'] == real['index'] == i
              and old['key'] == prox['key'] == real['key'], 'Original primitive identities')
        a = F(old['base']); p = F(prox['physical_output_proxy_value']); r = F(real['value'])
        linear = F(prox['original_affine_estimate'])
        first = linear-a; geometry = p-linear; transfer = r-p
        check(r-a == first+geometry+transfer, 'Exact saved-stage decomposition')
        row = dict(index=i, key=old['key'], family=old['family'], anchor=float(a),
                   affine=float(linear), proxy=float(p), actual=float(r),
                   affine_minus_anchor=float(first), proxy_geometry_minus_affine=float(geometry),
                   real_transfer_minus_proxy=float(transfer), actual_minus_anchor=float(r-a))
        for side, bound_name, sign in ((2*i, 'upper_exact', 1), (2*i+1, 'lower_exact', -1)):
            bound = F(Decimal(old[bound_name])); ps = sign*(bound-p); rs = sign*(bound-r)
            consumed = sign*transfer
            check(ps >= 0 and rs == ps-consumed, 'Exact original physical margin identity')
            row['upper_slack' if sign == 1 else 'lower_slack'] = float(rs)
            if rs < 0:
                failed = dict(original_side_index=side, primitive_index=i, key=old['key'],
                              family=old['family'], side='upper' if sign == 1 else 'lower',
                              original_bound_exact=old[bound_name], proxy_slack=float(ps),
                              actual_slack=float(rs), consumed_margin=float(consumed),
                              consumed_over_proxy_margin=float(consumed/ps) if ps else None,
                              exact_proxy_slack=str(ps), exact_consumed_margin=str(consumed),
                              exact_actual_slack=str(rs), lineage=old.get('lineage'))
                all_crossed.append(failed)
                sides.append(dict(original_side_index=side, key=old['key'], excess=float(-rs)))
        primitives.append(row)
    check(sides == details['physical']['failed_physical_sides'] and len(sides) == 11,
          'Every actual failed physical side independently reconciled')
    actual_arr = arrays(scope['actual_output_binding']); proxy_arr = arrays(scope['proxy_binding'])
    anchor_arr = arrays(physical['inputs']['anchor_raw']['binding'])
    ash, actual = actual_arr['fixed_candidate_committed']; psh, proxy = proxy_arr['output_proxy_committed']
    bsh, anchor = anchor_arr['fixed_candidate_committed']
    check(ash == psh == bsh == (1, 60, 192), 'Original committed shape')
    overall = stats(range(11520), anchor, proxy, actual)
    check(overall['max_absolute_difference'] == details['output_proxy_comparison']['maximum_absolute_coordinate_difference'],
          'Original maximum displacement reproduced')
    blocks = [dict(start=k, end=k+10, **stats(range(k*192, (k+10)*192), anchor, proxy, actual)) for k in range(0,60,10)]
    components = {name: stats((f*192+c for f in range(60) for c in cs), anchor, proxy, actual)
                  for name, cs in [('gesture', range(141)), ('face', range(141,192))]}
    channels = [dict(model_channel=c, **stats(range(c,11520,192), anchor, proxy, actual)) for c in range(192)]
    floor = n['violating_floor_records'][0]; fi = floor['flattened_output_index']
    check(fi == floor['frame']*192+141+floor['channel_index'], 'Physical face floor maps to original output layout')
    floor_primitive = next(r for r in primitives if r['key'] == 'raw_face/27/11')
    check(floor_primitive['actual'] == floor['anchor_value'], 'Legacy anchor_value field actually holds evaluated candidate value')
    floor_diagnosis = dict(original_record=floor, evaluated_value_field='anchor_value',
                          evaluated_value_is_actual_candidate_not_E346=True,
                          anchor_normalized=anchor[fi], proxy_normalized=proxy[fi], actual_normalized=actual[fi],
                          saved_physical_primitive=floor_primitive,
                          expected_physical_transfer_from_output_scale=(actual[fi]-proxy[fi])*floor['output_normal_scale'])
    seam = next(r for r in primitives if r['index'] == 151)
    guard = next(g for g in model['native173_original_direct_guards'] if g['metric'] == seam['key'])
    distinction = dict(metric=seam['key'], actual=seam['actual'],
                       original_native_cap=guard['original_native_cap'],
                       retained_local_upper=old_rows[151]['lineage']['retained_local_upper'],
                       native_passed=seam['actual'] <= guard['original_native_cap'],
                       local_protection_passed=seam['upper_slack'] >= 0)
    check(distinction['native_passed'] and not distinction['local_protection_passed'], 'Eleventh side is tighter local guard')
    check(not any(k.split('.')[0] in ('torch','numpy','scipy','models','datasets','trainers') for k in sys.modules), 'No scientific framework/model imported')
    OUT.mkdir()
    metric_b = save('all173_anchor_proxy_actual_margin_changes_v1.json', dict(rows=metrics, counts=counts))
    primitive_b = save('all5985_saved_stage_decomposition_v1.json', dict(
        stages=['anchor', 'original_affine_estimate', 'physical_output_proxy', 'real_parameter_output'],
        exact_fraction_decompositions_checked=5985, exact_side_identities_checked=11970,
        no_new_output_constructed=True, rows=primitives, all_failed_sides=all_crossed))
    output_b = save('saved_coordinate_displacement_v1.json', dict(
        units='saved normalized output coordinates; component energies not physical units',
        overall=overall, six_fixed_blocks=blocks, components=components, channels=channels,
        violating_floor=floor_diagnosis, native_vs_local_guard=distinction,
        not_pure_network_Hessian=True, includes_parameter_construction_rounding=True))
    for b in INPUTS.values():
        check(snap(b['path']) == b, 'All actual inputs unchanged after diagnosis')
    result = dict(status='COMPLETE_CPU_SAVED_REAL_TRANSFER_DIAGNOSIS',
                  scientific_status='SAME_E470_POINT_REJECTED_NOT_A_NEW_QUALITY_RESULT',
                  unchanged_native_passed=163, total_native=173, counts=counts,
                  all_numeric_worsenings=35, all_failed_physical_sides=11,
                  actual_original_all_gates_passed=False, source_binding=snap('assets/diagnose_e471_saved_real_transfer_v1.py'),
                  input_bindings=list(INPUTS.values()), artifact_bindings=[metric_b, primitive_b, output_b],
                  seconds=time.monotonic()-START, no_subprocesses=True, no_framework_imports=True,
                  new_GPU_calls=0, new_model_calls=0, new_parameter_points=0,
                  new_output_points=0, new_solver_calls=0, optimizer_updates=0,
                  training_authorized=False, sealed_holdout_read=False)
    save('CPU_diagnosis_result_v1.json', result)
    print(json.dumps(dict(status=result['status'], seconds=result['seconds'], counts=counts,
                          output_displacement=overall, components=components,
                          native_vs_local=distinction), ensure_ascii=False))


if __name__ == '__main__':
    main()
