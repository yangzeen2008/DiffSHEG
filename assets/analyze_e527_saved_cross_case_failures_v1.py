# -*- coding: utf-8 -*-
"""Describe two already scored cases. Never fit coefficients or run a model."""
from pathlib import Path
from collections import Counter, defaultdict
import json, os, sys, time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assets import triplet_runtime_e524_v1 as p
from assets import audit_e526_saved_first_triplet_v1 as a
from assets.experimental_rollout_pair_quality_v1 import profile

NS = 'logs/e527_saved_cross_case_failures_20261020'
OUT = ROOT / NS
SOURCE = 'assets/analyze_e527_saved_cross_case_failures_v1.py'
OLD = 'logs/e521_fixed_reserve_candidate_20261020'


def bind(path):
    return p.c.snapshot(path, a.budget)['binding']


def save(name, value):
    a.budget()
    with (OUT / name).open('x', encoding='utf8', newline='\n') as stream:
        json.dump(value, stream, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    return bind(NS + '/' + name)


def main():
    a.budget(); OUT.mkdir(exist_ok=False)
    scope_path = a.NS + '/next_CPU_cross_case_failure_analysis_scope_v1.json'
    scope = p.read(scope_path)
    for row in scope['input_bindings']: p.binding_check(row, a.budget)
    old_receipt = p.read(OLD + '/CPU_review_v1.json')
    p.binding_check(old_receipt['details_binding'], a.budget)
    old = p.read(old_receipt['details_binding']['path'])
    new = p.read(scope['input_bindings'][0]['path'])
    for row in [new['reference_contract_binding'], new['details_binding']] + new['all_raw_bindings']:
        p.binding_check(row, a.budget)
    contract = p.read(new['reference_contract_binding']['path'])
    detail = p.read(new['details_binding']['path'])
    plan = p.read(p.NS + '/execution_plan_v1.json')
    p.binding_check(plan['original_runtime_protocol_binding'], a.budget)
    protocol = p.read(plan['original_runtime_protocol_binding']['path'])
    quality_binding = next(row['binding'] for row in protocol['materials'] if row['role'] == 'quality_reference')
    p.binding_check(quality_binding, a.budget)
    quality = p.read(quality_binding['path'])
    # Verify that the comparison is about the same fixed parameter definition.
    old_gpu = p.read(OLD + '/GPU_worker_result_v1.json')
    new_gpu = p.require_phase_closed('E521_GPU')
    p.binding_check(old['construction_binding'], a.budget)
    p.c.require(old['construction_binding']['sha256'] == new_gpu['construction_binding']['sha256']
        and old_gpu['point_state_hash'] == new_gpu['point_state_hash']
        and old_gpu['point_state_hash'] == plan['expected_point_state_hashes']['fixed_E521'],
        'Identical frozen E521 parameter state and construction on both cases')
    inputs = [bind(scope_path), bind(SOURCE), old_receipt['details_binding'], quality_binding,
        new['reference_contract_binding'], new['details_binding'], bind(OLD+'/GPU_worker_result_v1.json'),
        bind(p.NS+'/E521_GPU/GPU_worker_result_v1.json')] + scope['input_bindings']
    save('CPU_scope_v1.json', dict(status='CPU_ONLY_TWO_SAVED_CASES_DESCRIPTIVE_ANALYSIS', input_bindings=inputs,
        maximum_seconds=90, maximum_RSS_bytes=2 << 30, no_framework_or_model=True,
        coefficient_fitting=False, scientific_caps_changed=False, new_GPU_calls=0, new_outputs=0,
        new_parameter_points=0, optimizer_updates=0, remaining_cases_started=False))
    previous = old['native']; old_profile = previous['profiles']['fixed_candidate']
    old_b1 = profile(quality['metrics']['baseline_B1'])
    old_cfm = profile(quality['metrics']['CFM_proposed_point'])
    old_caps = {r['metric']: r['required_maximum'] for r in previous['all173_dual_reference_metric_rows']}
    p.c.require(len(old_profile) == len(old_caps) == 173 and old_caps == {
        k: min(old_b1[k], old_cfm[k]) for k in old_caps}, 'Same original old paired scientific caps')
    p.c.require(old_profile == profile(previous['metrics']['fixed_candidate'])
        and all(old_profile[k] <= old_caps[k] for k in old_caps), 'All saved old Scott native passes')
    new_rows = {r['metric']: r for r in new['all173_rows']}
    p.c.require(set(new_rows) == set(old_profile), 'All173 identical metric identities across cases')
    cases = []; family = {}; regions = {}; mse = {}; reference_causes = Counter(); amplitudes = []
    for key, row in sorted(new_rows.items()):
        b1, cfm, value, cap = (row[x] for x in ('new_B1', 'new_CFM', 'fixed_E521', 'cap'))
        p.c.require(cap == min(b1, cfm) and row['passed'] == (value <= cap), 'Original fresh cap and decision')
        worse_b1, worse_cfm = value > b1, value > cfm
        failed = not row['passed']
        cause = 'both' if worse_b1 and worse_cfm else 'B1_only' if worse_b1 else 'CFM_only' if worse_cfm else 'passed'
        p.c.require(failed == (cause != 'passed'), 'Failed iff worse than at least one reference')
        if failed: reference_causes[cause] += 1
        parts = key.split('/'); name = parts[0]
        region = parts[1] if name == 'face_range_absolute_error' else parts[-1]
        for table, label in ((family, name), (regions, region)):
            stat = table.setdefault(label, dict(total=0, old_Scott_passed=0, new_Wayne_passed=0,
                                               new_B1_worsenings=0, new_CFM_worsenings=0))
            stat['total'] += 1; stat['old_Scott_passed'] += old_profile[key] <= old_caps[key]
            stat['new_Wayne_passed'] += not failed
            stat['new_B1_worsenings'] += worse_b1; stat['new_CFM_worsenings'] += worse_cfm
        if name == 'component_mse':
            stat = mse.setdefault(parts[1]+'/'+parts[2], dict(total=0, failed=0))
            stat['total'] += 1; stat['failed'] += failed
        cases.append(dict(metric=key, old_Scott=dict(value=old_profile[key], B1=old_b1[key], CFM=old_cfm[key],
            cap=old_caps[key], passed=True), new_Wayne=row, new_failure_reference=cause,
            numeric_raw_values_not_compared_across_different_targets=True))
    failures = new['physical_failed_sides']; physical_counts = Counter()
    amplitude_failure_metrics = set(); side_rows = []
    for row in failures:
        i = row['original_side_index'] // 2; primitive = contract['primitive_rows'][i]
        side = 'lower' if row['original_side_index'] % 2 else 'upper'
        p.c.require(row['key'] == primitive['key'], 'Original physical side identity')
        physical_counts[primitive['family']+'/'+side] += 1
        side_rows.append(dict(**row, family=primitive['family'], side=side, lineage=primitive['lineage']))
        if primitive['family'] == 'amplitude_energy':
            metric = primitive['lineage']['native']; amplitude_failure_metrics.add(metric)
            amplitudes.append(dict(metric=metric, direction='too_low_for_interval' if side == 'lower' else 'too_high_for_interval',
                                   original_side_index=row['original_side_index'], physical_energy_excess=row['excess']))
    native_amplitude_failures = {k for k,r in new_rows.items() if k.startswith('amplitude_absolute_error/') and not r['passed']}
    p.c.require(amplitude_failure_metrics == native_amplitude_failures and len(amplitudes) == 40,
                'Actual native amplitude failures agree with their physical sides on this case')
    canonical = defaultdict(lambda: dict(total=0, passed=0, failed_regions=[]))
    old_regions = {r['region']: r for r in previous['all42_region_rows']}
    for row in contract['canonical42_original_direct_guards']:
        p.c.require(old_regions[row['region']]['metric'] == row['metric'] and old_regions[row['region']]['passed'],
                    'Same canonical region definitions')
        group = row['region'].split('/')[0]; stat = canonical[group]
        stat['total'] += 1; stat['passed'] += new_rows[row['metric']]['passed']
        if not new_rows[row['metric']]['passed']: stat['failed_regions'].append(row['region'])
    floors = []
    for failed in new['floor_failures']:
        link = next(row for row in contract['original1440_floor_links'] if row['primitive_index'] == failed['primitive_index'])
        floors.append(dict(**failed, original_floor_identity=link['original_floor']))
    p.c.require(sum(reference_causes.values()) == 98 and sum(v['failed'] for v in mse.values()) == 52
        and sum(v['passed'] for v in canonical.values()) == 14 and len(failures) == 100 and len(floors) == 1,
        'Every saved count reconciled without dropping regressions')
    result = dict(status='COMPLETE_E527_SAVED_TWO_CASE_FAILURE_ANALYSIS', input_bindings=inputs,
        old_case='2_scott_0_26_26/144123/cold_start', new_case=new['case_id'],
        identical_fixed_parameter_state_hash=new_gpu['point_state_hash'], all173_cross_case_rows=cases,
        native_family_summary=family, native_group_summary=regions, MSE_objective_support_summary=mse,
        failed_reference_causes=dict(reference_causes), canonical42_group_summary=dict(canonical),
        physical_family_and_side_counts=dict(physical_counts), all100_physical_failures=side_rows,
        all40_amplitude_failure_directions=amplitudes, exact_floor_failure_identities=floors,
        conclusion='The frozen candidate passes all old tuned Scott gates but fails this Wayne development case. Failures involve both references, low and high amplitude, and reconstruction beyond seams. No causal attribution to gradient sign, model defect or nonlinear error is established.',
        no_cross_case_native_value_average=True, no_independent_sample_claim=True,
        no_Wayne_parameter_response_or_joint_feasibility_evidence=True, old_two_local_caps_not_transferred_to_Wayne=True,
        historical_development_exposure_disclosed=True, new_GPU_calls=0, new_outputs=0, new_coefficients=0,
        new_parameter_points=0, optimizer_updates=0, framework_imported=False,
        CPU_seconds=time.monotonic()-a.BEGAN, CPU_peak_RSS_bytes=a.PEAK)
    result_binding = save('saved_two_case_failure_analysis_v1.json', result)
    next_scope = dict(status='CPU_ONLY_TWO_DEVELOPMENT_CASE_CONJUNCTION_PREPARATION', input_bindings=[result_binding,
        new['reference_contract_binding'], plan['physical_template_binding'], old_receipt['details_binding']],
        scope='Prepare a named two-development-case acceptance contract, keeping each case own targets, paired native caps, physical bounds and OR groups, including the original stricter Scott local sides. Conjoin every case; never average physical units or counts into a success claim. Keep frozen E521 as a failed diagnostic comparator. Audit missing Wayne response/gradient evidence and separate future development data from any later evaluation before proposing execution. No solver, coefficient refit, network, new output, remaining seven cases, training or promotion.',
        expected_native_metrics=346, expected_canonical_regions=84, expected_floor_links=2880,
        expected_physical_sides=23940, expected_OR_groups=14, expected_OR_alternatives=27360,
        predicted_joint_feasibility='UNKNOWN_NO_WAYNE_RESPONSE_MATRIX', automatic_GPU_execution=False,
        new_GPU_calls=0, new_parameter_points=0, new_coefficients=0, optimizer_updates=0)
    save('next_CPU_two_case_acceptance_preparation_scope_v1.json', next_scope)
    lines = ['# E527：跨片段失败定位与下一步', '',
        '**固定E521参数在Scott为173/173，在Wayne为75/173。当前证据指向案例相关的折衷，尚不能把单例修正当成通用修正。** 两次参数构造文件SHA和完整状态摘要一致；新Wayne门槛由自己的新B1/CFM产生。', '',
        '本次只分析已保存评分和原条件，没有加载模型、导入数值框架、计算新梯度或修改系数。全部173项按同名指标对齐，但不同案例的原始误差不直接作大小比较或平均。', '',
        '## 失败来自哪里', '',
        '| 指标族 | Scott通过 | Wayne通过 |', '|---|---:|---:|']
    for key, row in sorted(family.items()):
        lines.append('| {} | {}/{} | {}/{} |'.format(key, row['old_Scott_passed'], row['total'], row['new_Wayne_passed'], row['total']))
    lines += ['', 'Wayne未通过的98项中：65项只输给B1、7项只输给CFM、26项两个都输。双参考条件不能被替换成“只比CFM好”；即便候选优于CFM，也可能退化于未移动B1。', '',
        '幅度有31个能量下界、9个能量上界越界，逐项对应全部40个原生幅度失败。偏小与偏大并存，因此统一压低或放大动作不是由本证据支持的修复。幅度整体不达标也不能仅归为jerk或接缝问题。', '',
        '| 原区域组 | Wayne通过 | 未通过区间 |', '|---|---:|---|']
    for key, row in sorted(canonical.items()):
        lines.append('| {} | {}/{} | {} |'.format(key, row['passed'], row['total'], ', '.join(row['failed_regions']) or '无'))
    lines += ['', '| MSE项目/支持 | 未通过/总数 |', '|---|---:|']
    for key, row in sorted(mse.items()): lines.append('| {} | {}/{} |'.format(key, row['failed'], row['total']))
    lines += ['', '物理侧完整分类：' + '；'.join('{}={}'.format(k,v) for k,v in sorted(physical_counts.items())) + '。这些侧、173指标及42区域存在层级和重复约束，不能相加当成独立失败样本。', '']
    for row in floors:
        identity = row['original_floor_identity']
        lines.append('唯一原下限失败：输出相对帧{}、通道{}（{}），实际{:.12g}，新案例下限{:.12g}，差额{:.12g}。'.format(
            identity['frame'], identity['channel_index'], identity['channel_name'], row['actual'], row['required'], row['shortfall']))
    lines += ['', '## 下一步如何改变', '',
        '先在CPU固定“Scott与Wayne必须各自全部通过”的开发验收合同，保留每例自己的双参考门槛和保护条件，保留Scott已有更严格局部限制。拟核验346条原生条件、84区域、2880下限、23940物理侧以及14组OR；不能用两例平均改善掩盖一例失败。', '',
        '现有Scott方向响应不能当成Wayne响应使用；目前没有Wayne参数方向响应矩阵，也没有联合可行性证据。下一CPU准备只定义条件并检查缺失证据，不求解系数或产生新参数点。是否需要新方向、两例条件能否同时满足，均待真实证据。', '',
        'Scott是调参案例，Wayne现在也已用于诊断；两者仅属开发集。未来根据Wayne调整的候选需要另外固定的评估案例，不能把Wayne再称作未见验证。本轮不自动运行其余7例、不训练或改默认推理；也不把这次失败宣称为整个方法无效或神经网络非线性根因已证明。', '',
        '[全部173项与100侧定位](saved_two_case_failure_analysis_v1.json) · [下一CPU合同准备范围](next_CPU_two_case_acceptance_preparation_scope_v1.json)', '']
    with (OUT/'result_summary_zh.md').open('x', encoding='utf8', newline='\n') as stream: stream.write('\n'.join(lines))
    a.budget()
    save('CPU_completion_v1.json', dict(status='COMPLETE_E527_CPU_ANALYSIS', result_binding=result_binding,
        CPU_seconds=time.monotonic()-a.BEGAN, CPU_peak_RSS_bytes=a.PEAK, framework_imported=False,
        no_child_process_started=True, new_GPU_calls=0, new_outputs=0, original_results_preserved=True))
    print(json.dumps(dict(status='COMPLETE_E527_CPU_ANALYSIS', failed_reference_causes=dict(reference_causes),
        physical_family_and_side_counts=dict(physical_counts), canonical_groups=dict(canonical),
        CPU_seconds=time.monotonic()-a.BEGAN, CPU_peak_RSS_bytes=a.PEAK)))


if __name__ == '__main__': main()
