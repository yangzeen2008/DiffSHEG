# -*- coding: utf-8 -*-
"""Publish actual quality separately from successful bounded execution."""
from pathlib import Path
import collections
import json
import math
import subprocess
import sys

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import probe_e376_saved_anchor_fixed_point_v1 as p

SOURCE = 'assets/finalize_e376_actual_point_v1.py'


def closed(clean):
    return bool(clean and clean['job_empty'] and clean['job_close']['closed'] and not clean['failure_facts'])


def publish_stop(protocol, root, coordinator):
    gpu = p.load('actual_outcome_v1.json')
    p.require(closed(gpu['owned_cleanup']) and gpu['owned_cleanup']['popen_close']['physical_handle_closed']
        and all(r['result']['physical_handle_closed'] for r in coordinator['coordinator_owned_handle_closures']),
        'Stopped original GPU worker, supervisor, inner/outer Jobs and coordinator handles closed')
    records = [json.loads(f.read_bytes()) for f in sorted(p.OUT.glob('progress_*.json'))]
    p.require(not (p.OUT / 'author_review_v1.json').exists(), 'No complete new quality receipt to omit')
    diagnostics = {}
    for name in ('stderr.txt', 'coordinator_GPU_stderr.txt', 'coordinator_CPU_stderr.txt'):
        f = p.OUT / name
        if f.exists():
            diagnostics[name] = f.read_text('utf8', errors='replace')[-16000:]
    next_ = p.save('next_execution_stop_requirements_v1.json', dict(
        status='CPU_ONLY_RUNTIME_ATTRIBUTION_NO_AUTOMATIC_RETRY', immutable_candidate_binding=next(r['binding'] for r in protocol['materials'] if r['role'] == 'fixed_total'),
        completed_original_point_records=records, fixed_GPU_supervisor_owner_seconds=480,
        accepted_whole_case_seconds=600, execution_STOP_is_not_quality_rejection=True,
        next_scope='Inspect saved execution timings and resource-check costs on CPU. Preserve exact candidate, E346 parity evidence and strict173/42/1440 acceptance. Prepare a separately bounded candidate-only executor only if useful; no new GPU run, solve, rescale, VJP, training or automatic retry.',
        new_GPU_authorized=False, new_point_authorized=False, new_solve_authorized=False, training_authorized=False))
    summary = dict(status='E376_EXECUTION_STOP_NO_AUTOMATIC_RETRY',
        root_outcome_binding=p.snapshot(p.NS + '/root_coordinator_outcome_v1.json')['binding'],
        coordinator_binding=p.snapshot(p.NS + '/coordinator_result_v1.json')['binding'],
        GPU_outcome_binding=p.snapshot(p.NS + '/actual_outcome_v1.json')['binding'],
        authorization_binding=p.snapshot(p.NS + '/user_authorization_v1.json')['binding'],
        next_CPU_requirements_binding=next_, root_errors=root['errors'], coordinator_errors=coordinator['errors'],
        GPU_errors=gpu['errors'], diagnostic_tails=diagnostics, completed_point_records=records,
        total_GPU_CPU_cleanup_seconds=coordinator['total_seconds'], GPU_supervisor_owner_seconds=480,
        whole_case_seconds=600, actual_new_candidate_quality_not_completed=True,
        new_candidate_quality='NOT_EVALUATED_EXECUTION_STOP', prior_E346_passed_metrics=147,
        prior_E346_total_metrics=173, new_model_points_completed=0, finite_output_file_present=(p.OUT / 'finite_point_outputs_v1.npz').exists(),
        original_inner_outer_Jobs_empty_closed=True, original_all_process_handles_physically_closed=True,
        frozen_sources_and_protected_files_unchanged=True, new_QP_solves=0, new_parameter_VJPs=0, new_updates=0,
        automatic_retries=0, subsequent_candidates_authorized=False, training_authorized=False, paper_files_edited=False)
    binding = p.save('actual_execution_result_20261018_v1.json', summary)
    target = binding['path']
    anchor = next((r for r in records if r['point'] == 'anchor_E346'), None)
    notice = (f'> **2026-10-18 E376唯一候选真实验证执行STOP**：GPU阶段按冻结的owner480秒截止（整个任务上限600秒），总{coordinator["total_seconds"]:.2f}秒完成停止和清理。'
        + (f'E346起点800场/网络、全部窗口/历史前缀精确复现，记录段耗时{anchor["seconds"]:.2f}秒，源状态和对象恢复；' if anchor else '起点尚无完整验收记录；')
        + '唯一候选未完成，CPU新质量复核未启动，不将执行超时误写为质量失败或通过；原质量仍147/173、41/42。'
        + '内外Job及GPU工作进程/监督器/协调器原句柄全部关闭，固定候选和冻结源码/默认模型保持，无重试/求解/回传/缩放/备用点/训练/论文修改。'
        + f'下一仅CPU检查执行耗时及准备方案，不自动重跑GPU。见[实际截止与完整停止证据]({target})。')
    changed = []
    for name in ('PROGRESS.md', 'PAPER_WORKBENCH.md', 'paper-workbench/tasks.md'):
        f = ROOT / name; text = f.read_text('utf8')
        p.require('E376唯一候选真实验证执行STOP' not in text, 'Unique stopped-case publication')
        pos = 0 if name == 'PROGRESS.md' else text.index('\n') + 1
        local = notice.replace('](logs/', '](../logs/') if name.startswith('paper-workbench/') else notice
        extra = '\n' + local + '\n\n'
        if name.endswith('tasks.md'):
            extra += '- [x] P1 记录E376真实单点任务截止及完整资源关闭；保留已完成起点证据，新候选质量未完成，无自动重试。\n\n'
        f.write_text(text[:pos] + extra + text[pos:], 'utf8'); changed.append(name)
    f = ROOT / 'paper-workbench/experiments.md'; lines = f.read_text('utf8').splitlines()
    i = next(i for i, line in enumerate(lines) if line.startswith('| E-375 |'))
    lines[i] = (f'| E-375 | 固定唯一候选真实单点验证 | GPU owner480秒/整案600秒，不重试 | '
        f'执行截止，总{coordinator["total_seconds"]:.2f}秒；起点已完成={anchor is not None}，候选新质量未完成 | '
        f'[原始截止与资源关闭证据](../{target}) | 执行STOP不等于质量失败；原质量147/173 | 原内外Job/进程句柄关闭，无重试/求解/新回传/训练/论文修改 |')
    f.write_text('\n'.join(lines) + '\n', 'utf8'); changed.append('paper-workbench/experiments.md')
    commands = []
    for action in ('update', 'check'):
        r = subprocess.run([str(ROOT / '.venv/Scripts/python.exe'), '-B', '-X', 'utf8', str(ROOT / 'paper-workbench/tools/workbench.py'), action], cwd=ROOT, capture_output=True, text=True, encoding='utf8', timeout=60)
        commands.append(dict(action=action, returncode=r.returncode, stdout=r.stdout, stderr=r.stderr))
        p.require(r.returncode == 0, 'Workbench stopped-case update/check passed')
    p.require('27 open / 363 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'], 'Stopped attempt recorded, no false quality completion')
    for row in protocol['sources'] + protocol['protected']:
        p.verify(row)
    receipt = p.save('actual_execution_delivery_v1.json', dict(status='E376_STOP_AND_RESOURCE_CLOSURE_DELIVERED', summary_binding=binding,
        finalizer_binding=p.snapshot(SOURCE)['binding'], workbench_commands=commands,
        operational_bindings=[p.snapshot(x)['binding'] for x in (*changed, 'paper-workbench/DASHBOARD.md')],
        original_resources_closed=True, new_candidate_quality_not_evaluated=True, automatic_retries=0, training_authorized=False, paper_files_edited=False))
    print(json.dumps(dict(status=summary['status'], binding=receipt, total_seconds=coordinator['total_seconds'])), flush=True)


def main():
    p.common.framework_free()
    protocol, root, coordinator = (p.load(x) for x in ('protocol_v1.json', 'root_coordinator_outcome_v1.json', 'coordinator_result_v1.json'))
    for row in protocol['sources'] + protocol['protected']:
        p.verify(row)
    p.require(root['original_coordinator_handle_close']['physical_handle_closed']
        and root['original_coordinator_handle_close']['primary_failure'] is None
        and closed(coordinator['outer_owned_cleanup']), 'Original outer Job and root coordinator handle closed')
    if root['status'] != 'PASS_FIXED_POINT_ROOT_AND_ORIGINAL_HANDLE_CLOSED' or coordinator['status'] != 'PASS_ONE_FIXED_POINT_AND_CPU_WITHIN_600_SECONDS':
        publish_stop(protocol, root, coordinator)
        return
    p.require(root['status'] == 'PASS_FIXED_POINT_ROOT_AND_ORIGINAL_HANDLE_CLOSED'
        and coordinator['status'] == 'PASS_ONE_FIXED_POINT_AND_CPU_WITHIN_600_SECONDS'
        and not root['errors'] and not coordinator['errors'] and coordinator['total_seconds'] < 600,
        'One complete GPU+CPU+cleanup case inside accepted600sec; failures must be reported without retry')
    author, worker, gpu, gate = (p.load(x) for x in ('author_review_v1.json', 'worker_result_v1.json', 'actual_outcome_v1.json', 'native_metrics_and_full_gate_review_v1.json'))
    p.require(not gpu['errors'] and closed(gpu['owned_cleanup'])
        and gpu['result']['parent_popen_close']['physical_handle_closed']
        and all(r['result']['physical_handle_closed'] and r['result']['primary_failure'] is None
                for r in coordinator['coordinator_owned_handle_closures'])
        and {r['stage'] for r in coordinator['coordinator_owned_handle_closures']} == {'GPU_parent', 'CPU'},
        'Actual GPU worker/supervisor and CPU process original handles closed')
    for key in ('raw_binding', 'full_gate_review_binding'):
        p.require(p.snapshot(author[key]['path'])['binding'] == author[key], 'Actual outputs and CPU gate review exact SHA')
    p.require(worker['actual_counts'] == dict.fromkeys(('joint', 'audio', 'expression', 'gesture'), 800)
        and [r['point'] for r in worker['records']] == ['fixed_candidate']
        and [r['temporary_point_state_hash'] for r in worker['records']] == [protocol['candidate_state_hash']]
        and worker['state_hash_before'] == worker['state_hash_after'] == protocol['derived_encoder_hash']
        and worker['execution_hash_before'] == worker['execution_hash_after']
        and worker['verified_archived_anchor_reused'] and not worker['full_archived_anchor_parity']
        and worker['prior_anchor_parity_binding'] == protocol['prior_anchor_parity_binding']
        and worker['durable_capture_before_post_hash'] and worker['original_parameter_and_buffer_objects_restored'],
        'One actual ordinary candidate rollout, verified E346 anchor reused, original source/RNG/options/objects restored')
    p.require(p.load('candidate_output_capture_v1.json')['raw_binding'] == worker['raw_binding'], 'Immediately saved output is the identical fully post-checked worker output')
    fixed = next(r['binding'] for r in protocol['materials'] if r['role'] == 'fixed_total')
    p.require(author['consumed_candidate_binding'] == worker['consumed_candidate_binding'] == fixed
        and author['new_parameter_VJPs'] == author['new_QP_solves'] == author['new_updates'] == 0,
        'Exactly the unchanged E374 candidate, no new solve, VJP or update')
    metric_rows, regions, floors = (gate[x] for x in ('all173_dual_reference_metric_rows', 'all42_region_rows', 'full1440_floor_records'))
    p.require(len(metric_rows) == len({r['metric'] for r in metric_rows}) == 173 and len(regions) == 42
        and len(floors) == 1440 and gate['independent_amplitude_check_count'] == 126
        and gate['canonical42_use_exact_native_absolute_errors'] and gate['scientific_tolerance'] == 0,
        'Complete exact original173/native42/1440 plus126 independent physical checks')
    by_metric = {r['metric']: r for r in metric_rows}
    for row in metric_rows:
        p.require(math.isfinite(row['value']) and row['passed'] == (row['value'] <= row['required_maximum']),
            'No tolerance or nonfinite value counted as native quality pass')
    p.require(sum(r['passed'] for r in metric_rows) == gate['passed_original173_metrics']
        and all(r['passed'] == by_metric[r['metric']]['passed'] for r in regions)
        and sum(r['passed'] for r in regions) == gate['passed_original42_regions']
        and sum(not r['current_lower_violation'] for r in floors) == gate['passed_lower_floors'],
        'All native pass counts independently rechecked from saved scalar records')
    changes = gate['all173_actual_changes_from_E346']
    passing = gate['all147_current_passing_guard_changes']
    p.require(len(changes) == 173 and len(passing) == 147 and all(r['was_passing'] for r in passing)
        and all(r['actual_candidate_value'] == by_metric[r['metric']]['value']
                and r['actual_change'] == r['actual_candidate_value'] - r['E346_value'] for r in changes),
        'All actual changes and all147 original passing guards retained')
    repaired = [r for r in changes if not r['was_passing'] and r['actual_passed']]
    remaining = [r for r in changes if not r['was_passing'] and not r['actual_passed']]
    newly_failed = [r for r in passing if r['new_failure']]
    worsenings = [r for r in passing if r['worsened']]
    p.require(newly_failed == gate['new_failed_previously_passing_guards']
        and worsenings == gate['every_numeric_worsening_even_below_cap']
        and len(repaired) + len(remaining) == 26
        and gate['passed_original173_metrics'] == 147 + len(repaired) - len(newly_failed),
        'Every repair/new failure and numeric passing-guard worsening, including below cap')
    accepted = (gate['passed_original173_metrics'] == 173 and gate['passed_original42_regions'] == 42
        and gate['passed_lower_floors'] == 1440 and gate['existential_upper_guard_passed']
        and gate['physical_min_branch']['native_min_error_gate'] and not newly_failed)
    p.require(accepted == gate['full_finite_gate_accepted'] == author['full_finite_gate_accepted'],
        'Actual complete quality predicate, separate from execution PASS')
    predicted = gate['fixed28_actual_vs_linear_rows']
    p.require(len(predicted) == 28 and len({r['metric'] for r in predicted}) == 28
        and all(not r['used_for_acceptance'] and r['actual_value'] == by_metric[r['metric']]['value'] for r in predicted),
        '28 predeclared predictions compared to actual output, never used for acceptance')
    attribution = []
    for row in predicted:
        actual = by_metric[row['metric']]
        attribution.append(dict(row, original_cap=actual['required_maximum'], actual_passed=actual['passed'],
            actual_excess=actual['value'] - actual['required_maximum'],
            cap_relative_nonlinear_residual=row['actual_minus_linear'] / actual['required_maximum']))
    failure_families = dict(collections.Counter('/'.join(r['metric'].split('/')[:2])
        for r in metric_rows if not r['passed']))
    next_binding = p.save('next_saved_output_CPU_requirements_v1.json', dict(
        status='SAVED_OUTPUT_CPU_ATTRIBUTION_ONLY_NO_AUTOMATIC_NEW_CASE',
        actual_output_binding=author['raw_binding'], full_gate_review_binding=author['full_gate_review_binding'],
        immutable_candidate_binding=fixed, full_finite_gate_accepted=accepted,
        next_scope='Inspect only saved actual outputs and fixed28 predictions to distinguish nonlinear boundary misses from new passing-guard failures; preserve every original cap and all145 passing metrics without derivatives. No automatic resolve, scaling, additional parameter point, GPU/VJP, training, checkpoint promotion, paper writing or sealed holdout. A successful local case still requires independent confirmation.',
        new_GPU_authorized=False, new_point_authorized=False, new_solve_authorized=False, training_authorized=False))
    summary = dict(status='PASS_E376_ACTUAL_EXECUTION_LOCAL_GATES_REQUIRE_CONFIRMATION' if accepted else 'PASS_E376_ACTUAL_EXECUTION_QUALITY_STOP',
        actual_output_binding=author['raw_binding'], immutable_candidate_binding=fixed,
        candidate_state_hash=protocol['candidate_state_hash'], E346_anchor_hash=protocol['temporary_anchor_hash'],
        full_gate_review_binding=author['full_gate_review_binding'], author_review_binding=p.snapshot(p.NS + '/author_review_v1.json')['binding'],
        coordinator_binding=p.snapshot(p.NS + '/coordinator_result_v1.json')['binding'], root_outcome_binding=p.snapshot(p.NS + '/root_coordinator_outcome_v1.json')['binding'],
        authorization_binding=p.snapshot(p.NS + '/user_authorization_v1.json')['binding'], next_CPU_requirements_binding=next_binding,
        total_GPU_CPU_cleanup_seconds=coordinator['total_seconds'], CPU_review_seconds=author['CPU_seconds'],
        actual_stage_costs=worker['records'], field_calls_per_network=800, new_actual_model_points=1,
        previous_E346_passed_metrics=147, passed_metrics=gate['passed_original173_metrics'], total_metrics=173,
        repaired_previous_failures=repaired, repaired_previous_failure_count=len(repaired), remaining_previous_failures=remaining,
        remaining_previous_failure_count=len(remaining), newly_failed_previous_passing=newly_failed,
        newly_failed_previous_passing_count=len(newly_failed), previously_passing_numeric_worsenings=worsenings,
        previously_passing_numeric_worsening_count=len(worsenings), failed_metric_families=failure_families,
        failed_original_metric_rows=gate['failed_original_metrics'], previous_E346_passed_regions=41,
        passed_canonical42_regions=gate['passed_original42_regions'], passed_lower_floors=gate['passed_lower_floors'],
        existential_upper_guard_passed=gate['existential_upper_guard_passed'], actual_vs_fixed28_linear_predictions=attribution,
        full_finite_gate_accepted=accepted, scientific_tolerance=0, quality=gate['quality'],
        original_source_RNG_options_and_objects_restored=True, verified_E346_anchor_archive_reused=True, fresh_anchor_forward=False, prior_anchor_parity_binding=protocol['prior_anchor_parity_binding'],
        original_inner_outer_Jobs_empty_closed=True, original_all_process_handles_physically_closed=True,
        new_QP_solves=0, new_parameter_VJPs=0, new_updates=0, automatic_retries=0, subsequent_candidates_authorized=False,
        checkpoint_promotion_authorized=False, training_authorized=False, sealed_holdout_read=False, paper_files_edited=False)
    binding = p.save('actual_execution_result_20261018_v1.json', summary)
    target = binding['path']
    notice = (f'> **2026-10-18 E376唯一候选真实单点验证完成**：共享GPU/CPU/清理{coordinator["total_seconds"]:.2f}秒，CPU{author["CPU_seconds"]:.3f}秒，唯一候选800场/网络；复用上次已精确核验的E346全部13原始输出。'
        f'真实严格指标147/173→{gate["passed_original173_metrics"]}/173，原26失败修复{len(repaired)}、仍失败{len(remaining)}，新增原通过门失败{len(newly_failed)}；原通过门数值恶化{len(worsenings)}项（含仍在门内者全部记录）。'
        f'42直接原生区域41/42→{gate["passed_original42_regions"]}/42；完整物理下限{gate["passed_lower_floors"]}/1440，存在上界={gate["existential_upper_guard_passed"]}；126独立物理对照保留。'
        f'完整有限点门接受={accepted}，质量{gate["quality"]}；28项固定线性预测与真实值逐项对照，预测不能替代实际验收。'
        '源模型/RNG/选项/参数和缓冲对象恢复，内外Job和GPU/CPU/协调器原句柄全部关闭，无求解/回传/缩放/备用候选/重试/训练/默认模型变更或论文修改。'
        f'下一仅已有输出CPU归因，不自动追加新GPU点。见[真实单点结果](%s)。' % target)
    changes_to_write = {}
    for name in ('PROGRESS.md', 'PAPER_WORKBENCH.md', 'paper-workbench/tasks.md'):
        text = (ROOT / name).read_text('utf8')
        p.require('E376唯一候选真实单点验证完成' not in text, 'Unique actual execution publication')
        pos = 0 if name == 'PROGRESS.md' else text.index('\n') + 1
        local = notice.replace('](logs/', '](../logs/') if name.startswith('paper-workbench/') else notice
        extra = '\n' + local + '\n\n'
        if name.endswith('tasks.md'):
            extra += '- [x] P1 完成E376一次10分钟内真实单点与CPU全门验收；逐项记录修复、新失败、147通过门变化和28预测残差，原资源关闭，无追加实验或训练。\n\n'
        changes_to_write[name] = text[:pos] + extra + text[pos:]
    name = 'paper-workbench/experiments.md'
    text = (ROOT / name).read_text('utf8')
    lines = text.splitlines()
    i = next(i for i, line in enumerate(lines) if line.startswith('| E-375 |'))
    lines[i] = (f'| E-375 | 固定20系数唯一候选真实单点验证 | 仅原固定候选800场/网络、复用已核验起点；同一10分钟含CPU/清理 | '
        f'严格指标147→{gate["passed_original173_metrics"]}/173；修复{len(repaired)}、新失败{len(newly_failed)}；42区域{gate["passed_original42_regions"]}，下限{gate["passed_lower_floors"]}/1440，上界{gate["existential_upper_guard_passed"]} | '
        f'[真实单点与完整归因](../{target}) | {coordinator["total_seconds"]:.2f}秒；质量{gate["quality"]}，28预测对照保留 | 源状态恢复、原资源关闭；无回传/求解/重试/追加GPU/训练/论文修改 |')
    changes_to_write[name] = '\n'.join(lines) + '\n'
    for name, text in changes_to_write.items():
        (ROOT / name).write_text(text, 'utf8')
    commands = []
    for action in ('update', 'check'):
        result = subprocess.run([str(ROOT / '.venv/Scripts/python.exe'), '-B', '-X', 'utf8', str(ROOT / 'paper-workbench/tools/workbench.py'), action],
            cwd=ROOT, capture_output=True, text=True, encoding='utf8', timeout=60)
        commands.append(dict(action=action, returncode=result.returncode, stdout=result.stdout, stderr=result.stderr))
        print(json.dumps(commands[-1], ensure_ascii=False), flush=True)
        p.require(result.returncode == 0, 'Workbench update/check passed')
    p.require('27 open / 363 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'], 'Actual execution delivered, no broken links')
    p.require(commands[1]['stdout'].splitlines()[1:] == ['  - missing chapter: 致谢', '  - task board contains 27 open tasks'], 'Only existing workbench warnings')
    for row in protocol['sources'] + protocol['protected']:
        p.verify(row)
    receipt = p.save('actual_execution_delivery_v1.json', dict(status='PASS_E376_ACTUAL_RESULT_DELIVERED', summary_binding=binding,
        finalizer_binding=p.snapshot(SOURCE)['binding'], workbench_commands=commands,
        operational_bindings=[p.snapshot(x)['binding'] for x in (*changes_to_write.keys(), 'paper-workbench/DASHBOARD.md')],
        actual_quality=gate['quality'], original_resources_closed=True, frozen_runtime_sources_and_protected_files_unchanged=True,
        new_updates=0, automatic_later_candidates=False, training_authorized=False, paper_files_edited=False))
    print(json.dumps(dict(status=summary['status'], binding=receipt, passed_metrics=summary['passed_metrics'],
        repaired=len(repaired), newly_failed=len(newly_failed), total_seconds=coordinator['total_seconds']), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
