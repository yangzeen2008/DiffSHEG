# -*- coding: utf-8 -*-
"""Read the already closed E525 triplet; no model/framework or GPU retry.

The original first empty prefix is Float32. Generated prefixes are Float64.
Preserve their serialized types; do not cast outputs or change scientific caps.
"""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
import ast, ctypes, json, os, sys, time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assets import triplet_runtime_e524_v1 as p
from assets.finalize_e400_composite_output_v1 import arrays
from assets.audit_e273_single_real_field_precision_v1 import not_live

NS = 'logs/e526_saved_first_triplet_readback_20261020'
OUT = ROOT / NS
SOURCE = 'assets/audit_e526_saved_first_triplet_v1.py'
BEGAN = time.monotonic()
PEAK = 0


def budget():
    global PEAK
    class Counters(ctypes.Structure):
        _fields_ = [('cb', ctypes.c_ulong), ('faults', ctypes.c_ulong)] + [
            (x, ctypes.c_size_t) for x in ('peak_ws', 'ws', 'peak_pool', 'pool',
            'peak_nonpaged', 'nonpaged', 'pagefile', 'peak_pagefile')]
    row = Counters(); row.cb = ctypes.sizeof(row)
    handle = ctypes.windll.kernel32.GetCurrentProcess
    handle.restype = ctypes.c_void_p
    call = ctypes.windll.psapi.GetProcessMemoryInfo
    call.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    p.c.require(call(handle(), ctypes.byref(row), row.cb) != 0, 'Actual CPU RSS')
    PEAK = max(PEAK, row.ws)
    p.c.require(time.monotonic() - BEGAN < 90 and PEAK < 2 << 30, 'CPU90s/2GiB')
    p.c.framework_free()


def bind(path):
    budget()
    return p.c.snapshot(path, budget)['binding']


def save(name, value):
    budget()
    raw = (json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False) + '\n').encode('utf8')
    p.c.require(len(raw) < 24 << 20, 'Bounded CPU artifact')
    with (OUT / name).open('xb') as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    return bind(NS + '/' + name)


def main():
    budget(); OUT.mkdir(exist_ok=False)
    plan = p.read(p.NS + '/execution_plan_v1.json')
    stop = p.read(p.NS + '/actual_outcome_v1.json')
    delivery = p.read(p.NS + '/post_delivery_check_v1.json')
    p.c.require(stop['status'] == 'STOP_FIRST_TRIPLET_NO_RETRY'
        and stop['completed_phases'] == p.ORDER and stop['methods_executed'] == 3
        and stop['errors'] == [dict(message='Every actual shape/dtype/known-value history',
            stage='independent_readback', type='RuntimeError')], 'Exact original saved stop')
    for row in delivery['bindings']:
        if row['path'].startswith(p.NS + '/'):
            p.binding_check(row, budget)
    for row in plan['sources'] + plan['protected'] + plan['small_inputs']:
        p.c.verify(row)
    for row in plan['worker_bindings']:
        p.binding_check(row, budget)
    token = p.read(p.NS + '/run_consumed_v1.json')
    p.binding_check(token['execution_plan_binding'], budget)
    frozen_inputs = [bind(p.NS + '/post_delivery_check_v1.json'), bind(SOURCE),
                     token['execution_plan_binding'], bind(p.NS + '/actual_outcome_v1.json')]
    save('CPU_scope_v1.json', dict(status='CPU_ONLY_SAVED_E525_INDEPENDENT_READBACK',
        frozen_inputs=frozen_inputs, maximum_seconds=90, maximum_RSS_bytes=2 << 30,
        original_stop_preserved=True, dtype_correction='First cold empty prefix <f4; generated prefixes <f8. Original masks and all numerical comparisons remain exact.',
        new_GPU_calls=0, new_outputs=0, new_parameter_points=0, new_coefficients=0,
        new_solver_calls=0, optimizer_updates=0, remaining_cases_started=False))
    stage_tree = ast.parse((ROOT / 'utils/rollout_stage0.py').read_bytes())
    empty = next(x for x in ast.walk(stage_tree) if isinstance(x, ast.FunctionDef) and x.name == 'empty_prefix')
    zeros = [x for x in ast.walk(empty) if isinstance(x, ast.Call) and ast.unparse(x.func) == 'torch.zeros']
    p.c.require(len(zeros) == 1 and not any(x.arg == 'dtype' for x in zeros[0].keywords),
                'Original empty prefix uses default dtype, not explicit Float64')
    dtype_source = dict(empty_prefix_function=ast.unparse(empty),
        rollout_source=bind('utils/rollout_stage0.py'),
        prefix_generation_source=bind('utils/window_stitching.py'))
    exits = []
    for phase in p.ORDER:
        row = p.read(p.NS + '/' + phase + '_owned_phase_outcome_v1.json')
        p.c.require(not row['errors'] and row['resources_closed'] and p.closed(row['owned_cleanup']),
                    'Every original phase Job and physical handle closed')
        proc = row['owned_cleanup']['popen_close']['original_process']
        exits.append(not_live(dict(pid=proc['pid'], native_birth_100ns=proc['native_create_time_100ns'])))
    metadata = []; raw_bindings = []
    for phase, point in p.GPU_POINTS.items():
        receipt = p.require_phase_closed(phase)
        p.c.require(receipt['point'] == point and receipt['case_id'] == plan['case']['case_id']
            and receipt['fresh_case_forward'] and not receipt['verified_archived_prediction_reused']
            and receipt['point_state_hash'] == plan['expected_point_state_hashes'][point]
            and receipt['state_hash_before'] == receipt['state_hash_after']
            and receipt['execution_state_hash_restored'], 'Same original parameter point and restored source')
        raw_bindings.append(receipt['raw_binding']); raw = arrays(receipt['raw_binding']['path'])
        expected_keys = {'fixed_candidate_committed'} | {
            'fixed_candidate_' + kind + '_' + str(i)
            for kind in ('window', 'prefix', 'mask') for i in range(4)}
        p.c.require(set(raw) == expected_keys, 'All13 arrays, no substituted key')
        for i in range(4):
            w = raw['fixed_candidate_window_' + str(i)]
            prefix = raw['fixed_candidate_prefix_' + str(i)]
            mask = raw['fixed_candidate_mask_' + str(i)]
            p.c.require(w[0] == prefix[0] == mask[0] == (1, 34, 192)
                and w[2] == '<f8' and prefix[2] == ('<f4' if i == 0 else '<f8')
                and mask[2] == '|b1', 'Original mixed prefix dtypes retained without conversion')
            p.c.require(all(v == int(i > 0 and k < 20 * 192) for k, v in enumerate(mask[1])),
                        'Exact mask geometry: cold none, then20 known frames')
            p.c.require(all(v == prefix[1][k] for k, v in enumerate(w[1]) if mask[1][k]),
                        'All actual known values preserved exactly')
            if i:
                previous = raw['fixed_candidate_window_' + str(i - 1)][1]
                p.c.require(prefix[1][:20*192].tobytes() == previous[10*192:30*192].tobytes()
                    and not any(prefix[1][20*192:]), 'Exact generated20-frame history and zero unknown tail')
            else:
                p.c.require(not any(prefix[1]) and not any(mask[1]), 'No GT or old output at cold start')
            metadata.append(dict(phase=phase, window=i, window_dtype=w[2], prefix_dtype=prefix[2],
                                 mask_dtype=mask[2], known_coordinates=sum(mask[1])))
        committed = raw['fixed_candidate_committed']
        chunks = [raw['fixed_candidate_window_0'][1][:30*192].tobytes()] + [
            raw['fixed_candidate_window_' + str(i)][1][20*192:30*192].tobytes() for i in (1, 2, 3)]
        p.c.require(committed[0] == (1, 60, 192) and committed[2] == '<f8'
                    and b''.join(chunks) == committed[1].tobytes(), 'Unique60-frame stitching bit identity')
        budget()
    handoff = p.require_reference_handoff(plan)
    contract = p.read(handoff['contract_binding']['path'])
    review = p.read(p.NS + '/FINAL_CPU/CPU_review_v1.json')
    p.binding_check(review['details_binding'], budget)
    detail = p.read(review['details_binding']['path'])
    refs = contract['strict_paired_reference_profiles']
    caps = {r['metric']: r['original_native_cap'] for r in contract['native173_original_direct_guards']}
    p.c.require(len(caps) == 173 and caps == {k: min(refs['unmoved_B1'][k],
        refs['original_CFM_fixed_point'][k]) for k in caps}, 'All173 fresh strict paired caps')
    decisions = {k: detail['native_profile'][k] <= caps[k] for k in caps}
    p.c.require(len(detail['all173_native_rows']) == 173 and {r['metric'] for r in detail['all173_native_rows']} == set(caps)
        and all(r == dict(metric=r['metric'], value=detail['native_profile'][r['metric']],
            cap=caps[r['metric']], passed=decisions[r['metric']]) for r in detail['all173_native_rows']),
        'Each saved native row and zero-tolerance decision')
    values = list(map(F, detail['primitive_values'])); fail = []
    p.c.require(len(values) == len(contract['primitive_rows']) == 5985, '5985 actual physical primitives')
    for i, (v, row) in enumerate(zip(values, contract['primitive_rows'])):
        for side, excess in ((2*i, v-F(Decimal(row['upper_exact']))),
                             (2*i+1, F(Decimal(row['lower_exact']))-v)):
            if excess > 0:
                fail.append(dict(original_side_index=side, key=row['key'], excess=float(excess)))
    p.c.require(fail == detail['physical']['failed_physical_sides'], 'All11970 exact physical side decisions')
    groups = []
    for group in contract['existential_obligations']:
        bound = F(Decimal(group['bound_exact']))
        p.c.require(group['operator'] in ('some_cell_ge', 'some_cell_le'), 'Original existential operators')
        count = sum(values[i] >= bound if group['operator'] == 'some_cell_ge' else values[i] <= bound
                    for i in group['candidate_primitive_indices'])
        groups.append(dict(metric=group['metric'], operator=group['operator'],
            candidate_count=len(group['candidate_primitive_indices']), satisfying_count=count,
            passed=count > 0, witness_selected=False))
    canonical = sum(decisions[r['metric']] for r in contract['canonical42_original_direct_guards'])
    floor_failures = []
    p.c.require(len(contract['canonical42_original_direct_guards']) == 42
        and len(contract['original1440_floor_links']) == 1440 and len(groups) == 7
        and sum(x['candidate_count'] for x in groups) == 13680, 'All original gate counts')
    for row in contract['original1440_floor_links']:
        i = row['primitive_index']; floor = F(row['original_floor']['required_raw_floor'])
        if values[i] < floor:
            floor_failures.append(dict(primitive_index=i, key=contract['primitive_rows'][i]['key'],
                                       actual=float(values[i]), required=float(floor), shortfall=float(floor-values[i])))
    floors = 1440 - len(floor_failures)
    passed = all(decisions.values()) and canonical == 42 and floors == 1440 and not fail and all(r['passed'] for r in groups)
    p.c.require(groups == detail['physical']['OR_groups'] and passed == detail['all_guards_passed'] == review['actual_point_passed']
        and sum(decisions.values()) == review['passed_native173'] and canonical == review['passed_canonical42']
        and floors == review['passed_floor1440'] and len(fail) == review['physical_failed_sides'],
        'Independent saved-data scientific result agrees in every gate')
    all_rows = []; families = {}
    for k in sorted(caps):
        a, b, v = refs['unmoved_B1'][k], refs['original_CFM_fixed_point'][k], detail['native_profile'][k]
        all_rows.append(dict(metric=k, new_B1=a, new_CFM=b, fixed_E521=v, cap=caps[k], passed=decisions[k],
                             change_vs_B1=v-a, change_vs_CFM=v-b, worsened_vs_B1=v>a, worsened_vs_CFM=v>b))
        family = k.split('/')[0]
        summary = families.setdefault(family, dict(total=0, passed=0, worsened_vs_B1=0, worsened_vs_CFM=0))
        summary['total'] += 1; summary['passed'] += decisions[k]
        summary['worsened_vs_B1'] += v > a; summary['worsened_vs_CFM'] += v > b
    old = p.read('logs/e521_fixed_reserve_candidate_20261020/CPU_review_v1.json')
    p.c.require(old['actual_point_passed'] and old['passed_native173'] == 173, 'Original tuned Scott pass unchanged')
    data = dict(status='COMPLETE_E526_SAVED_FIRST_TRIPLET_INDEPENDENT_READBACK',
        case_id=plan['case']['case_id'], original_E525_stop_binding=bind(p.NS+'/actual_outcome_v1.json'),
        reference_contract_binding=handoff['contract_binding'], details_binding=review['details_binding'],
        all_raw_bindings=raw_bindings, source_dtype_proof=dtype_source, all12_window_metadata=metadata,
        original_process_exit_facts=exits, passed_native173=sum(decisions.values()), passed_canonical42=canonical,
        passed_floor1440=floors, physical_failed_sides=fail, OR_groups=groups, actual_point_passed=passed,
        all173_rows=all_rows, family_summary=families, floor_failures=floor_failures,
        native_worsenings_vs_B1=sum(r['worsened_vs_B1'] for r in all_rows),
        native_worsenings_vs_CFM=sum(r['worsened_vs_CFM'] for r in all_rows),
        old_Scott_passed_native173=173, scientific_tolerance=0, original_E525_stop_preserved=True,
        CPU_only=True, new_GPU_calls=0, new_outputs=0, new_parameter_points=0, new_coefficients=0,
        optimizer_updates=0, automatic_GPU_retries=0, remaining_cases_started=False,
        historical_val_exposure_disclosed=True, untouched_test_or_generalization_claim=False,
        CPU_seconds=time.monotonic()-BEGAN, CPU_peak_RSS_bytes=PEAK)
    result = save('independent_saved_triplet_readback_v1.json', data)
    save('next_CPU_cross_case_failure_analysis_scope_v1.json', dict(
        status='CPU_SAVED_CASE_COMPARISON_ONLY', input_bindings=[result, bind('logs/e521_fixed_reserve_candidate_20261020/CPU_review_v1.json')],
        scope='Compare existing Wayne and tuned Scott outcomes by gate family, floor and region. Explain limitations of a point-specific correction and define an honest future design before any more cases. No coefficient fitting, GPU, new output, training, remaining seven cases or default promotion.',
        new_GPU_calls=0, new_parameter_points=0, new_coefficients=0, optimizer_updates=0))
    report = ['# E526：首个跨片段实测的离线独立复核', '',
        '**固定E521在新Wayne开发片段未通过：75/173指标、14/42区域、1439/1440下限、7/7 OR；100个物理侧越界。** 原Scott调参案例173/173保持。本例说明现有固定参数修正尚不能直接迁移为跨片段的完整通过。', '',
        'E525三个真实前向和两个CPU阶段均完成并关闭；其末尾独立读回误把首窗空前缀要求为Float64，故原记录保持STOP。本次仅CPU读取保存的39个数组：首窗空前缀按原模块为Float32，后三窗为Float64；原输出不转换、不修改。所有掩码、已知值、三次20帧生成历史及60帧拼接均精确核对。科学阈值与数值容差保持不变。', '',
        '重新核验新B1/原固定CFM参考最小门槛、全部173条原生决定、11970个物理侧、42区域、1440下限和7组13680个OR备选，与原CPU评分逐项一致。三方法参数身份、原状态恢复、各网络800次调用和原进程/Job/句柄关闭均确认；没有GPU重跑或重新求解。', '',
        '| 指标族 | 通过/总数 | 比新B1变差 | 比新CFM变差 |',
        '|---|---:|---:|---:|']
    for key, row in sorted(families.items()):
        report.append('| {} | {}/{} | {} | {} |'.format(key, row['passed'], row['total'], row['worsened_vs_B1'], row['worsened_vs_CFM']))
    report += ['', '相对新B1有{}项数值变差，相对新CFM有{}项数值变差。全部173项的原始值和变化均保存；不能用单例或挑选改善项宣称泛化。'.format(data['native_worsenings_vs_B1'], data['native_worsenings_vs_CFM']), '',
        '本例是 `1_wayne_0_89_89/144123/cold_start_first60`，有历史开发暴露，非未见测试或未见说话人证明；同片窗口不作独立样本。本结果只否定“这组固定修正已在本案例完整迁移”的判断，不证明所有局部修正方法无效。', '',
        '下一步仅对已保存Wayne与Scott结果做CPU失败归因，区分哪些条件只在调参案例成立，再准备后续实验设计；不据本例重调系数、不自动执行其余7例、不训练或修改默认推理。', '',
        '[独立完整结果及全部173项](independent_saved_triplet_readback_v1.json) · [原始停止记录](../e525_first_cross_clip_triplet_20261020/actual_outcome_v1.json) · [下一CPU范围](next_CPU_cross_case_failure_analysis_scope_v1.json)', '']
    with (OUT/'result_summary_zh.md').open('x', encoding='utf8', newline='\n') as f:
        f.write('\n'.join(report))
    budget()
    save('CPU_completion_v1.json', dict(status='COMPLETE_E526_CPU_READBACK', result_binding=result,
        CPU_seconds=time.monotonic()-BEGAN, CPU_peak_RSS_bytes=PEAK, framework_imported=False,
        GPU_initialized=False, no_child_process_started=True, new_outputs=0, actual_point_passed=passed))
    print(json.dumps(dict(status='COMPLETE_E526_CPU_READBACK', actual_point_passed=passed,
        passed_native173=sum(decisions.values()), passed_canonical42=canonical, passed_floor1440=floors,
        physical_failed_sides=len(fail), OR_groups_passed=sum(r['passed'] for r in groups),
        native_worsenings_vs_B1=data['native_worsenings_vs_B1'], native_worsenings_vs_CFM=data['native_worsenings_vs_CFM'],
        CPU_seconds=time.monotonic()-BEGAN, CPU_peak_RSS_bytes=PEAK)))


if __name__ == '__main__':
    main()
