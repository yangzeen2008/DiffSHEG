# -*- coding: utf-8 -*-
"""Deliver verified CPU readiness for the fixed right-finger velocity pair."""
from pathlib import Path
import ast
import json
import math
import subprocess
import sys

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import probe_e368_right_velocity_v1 as p
from assets import build_e368_right_velocity_preparation_v1 as b

SOURCE = 'assets/finalize_e368_right_velocity_preparation_v1.py'


def main():
    p.common.framework_free()
    protocol = p.load('protocol_v1.json')
    p.check(protocol)
    plan = p.load('CPU_review_plan_v1.json')
    prepared = p.load('prepared_review_v1.json')
    physical = p.load('real_physical_CPU_preflight_v1.json')
    native = p.load('native_smoke_result_v1.json')
    ready = p.load('startup_acceptance_v1.json')
    metrics, full, weights = b.METRICS, b.FULL, [3/59, 56/59]
    p.require(ready['status'] == 'PASS_TWO_RIGHT_VELOCITY_STARTUP_CHECKS_GPU_NOT_STARTED'
              and prepared['status'] == 'PASS_TWO_E346_RIGHT_VELOCITY_EXECUTOR_CPU_PREFLIGHT'
              and physical['status'] == 'PASS_TWO_VELOCITY_NORMALS_AND_ONE_SUPPORT_IDENTITY_CPU'
              and physical['two_scalars_checked'] and physical['two_full11520_output_normals_checked']
              and [r['metric'] for r in physical['checks']] == metrics
              and all(r['output_normal_error'] == 0 and r['output_normal_nonzero'] for r in physical['checks']),
              'Original module verifies two scalars and all23040 normal coordinates')
    recovery = physical['support_recoveries']
    p.require(len(recovery) == 1 and recovery[0]['metric'] == full
              and recovery[0]['terms'] == [dict(metric=k, weight=w) for k, w in zip(metrics, weights)]
              and recovery[0]['normal_max_abs_error'] <= recovery[0]['tolerance']
              and plan['support_weights'] == weights, 'Velocity original3/59,56/59 identity and plan agree')
    close, clean = prepared['original_physical_CPU_process_handle_close'], native['owned_cleanup']
    p.require(close['physical_handle_closed'] and close['primary_failure'] is None
              and native['status'] == 'PASS_REAL_CPU_NESTED_JOB_SHARED_QPC_AND_HARD_STOP' and not native['errors']
              and clean['job_empty'] and clean['job_close']['closed']
              and clean['popen_close']['physical_handle_closed'] and not clean['failure_facts'],
              'Real nested Job hard-stop and original CPU process handles closed')
    for row in protocol['sources'] + protocol['protected'] + list(plan['inputs'].values()):
        p.verify(dict(binding=row['binding'], identity=row['identity']))
    for row in protocol['materials']:
        if row['binding']['bytes'] < 4 << 20:
            p.verify(dict(binding=row['binding'], identity=row['identity']))
        else:
            p.require(p.common.identity(p.common.plain(ROOT / row['binding']['path'])) == row['identity'],
                      'Large material identity, full SHA remains owned-case work')
    existing = plan['big_files'] + plan['existing_current17_files']
    for row in existing:
        p.require(p.common.identity(p.common.plain(ROOT / row['binding']['path'])) == row['identity'],
                  'All65 previous map identities unchanged')
    paths = [r['binding']['path'] for r in existing] + [p.NS + '/' + label + '_gradients.bin' for label in protocol['metric_order']]
    p.require(len(existing) == 65 and len(paths) == len(set(paths)) == 67
              and plan['expected_full_files'] == 67
              and plan['expected_full_stream_bytes'] == 67 * 156042224 * 8 == b.FULL_BYTES,
              '67 unique full inputs,65 accepted and two prospective')
    texts = {path: (ROOT / path).read_text('utf8') for path in (p.SOURCE, b.AUDIT, b.STREAM, b.COORD, b.START, b.SCALAR, b.SOURCE, SOURCE)}
    for text in texts.values():
        ast.parse(text)
    gpu, cpu, stream, co, start = (texts[k] for k in (p.SOURCE, b.AUDIT, b.STREAM, b.COORD, b.START))
    stream_function = next(n for n in ast.parse(stream).body if isinstance(n, ast.FunctionDef) and n.name == 'stream')
    numbers = {n.value for n in ast.walk(stream_function) if isinstance(n, ast.Constant) and type(n.value) is int}
    p.require(not numbers & {51, 53, 55, 57, 58, 60, 62, 64, 65}
              and "len(inputs)==67 and len({x['binding']['path'] for x in inputs})==67" in stream
              and 'np.zeros((67,19))' in stream and 'np.empty((67,n)' in stream and 'range(19)' in stream
              and 'bytes_read=67*coordinates*8' in stream and 'cross.shape==(48,19) and H.shape==(19,19)' in stream,
              'Exact67-file stream,19 products/digests and all coordinate bytes')
    expected = "W=np.vstack([np.eye(19),np.pad(np.asarray(existing['recovery24_from_current17'])[17:24],((0,0),(0,2))),[0.]*17+[3/59,56/59]])"
    p.require(expected in cpu and 'W[19:26,:17]' in cpu and 'W[19:26,17:]' in cpu
              and "existing['current24_metrics'][17:24]" in cpu
              and "H[:17,:17],existing['current17_Gram']" in cpu
              and "cross[:,:17],existing['fixed48_to_current17_inner_products']" in cpu
              and "inputs=plan['big_files']+plan['existing_current17_files']+new" in cpu
              and 'H=products[48:67]' in cpu and "measured['named_digests'][i]==m['named_digest']" in cpu,
              'All17 prior maps/digests and seven support rows reproduced, new own velocity weights')
    p.require(protocol['parameter_VJPs'] == protocol['unique_parameter_metrics'] == protocol['expected_complete_parameter_files'] == 2
              and protocol['VJP_retain_graph'] == [True, False]
              and protocol['field_cap'] == protocol['expected_actual_field_calls'] == 3200
              and protocol['expected_raw_arrays'] == 30 and protocol['expected_map_bytes'] == 2496675584,
              'Exactly two forwards/two VJPs and two complete maps')
    p.require("w['parameter_VJPs']==2 and len(w['records'])==4 and len(w['gradient_maps'])==2 and len(phases)==3" in cpu
              and 'len(raw)==30' in cpu and 'len(maps)==2 and len(raw)==30' in gpu
              and 'pairs=individual_parameter_pullback(committed,params,q_bank,retain_graph=retain)' in gpu
              and 'Every archived E346 committed/window/prefix/mask exact' in gpu,
              'Real live-history pullback and archived exact E346 parity required')
    baseline = (ROOT / 'assets/probe_e364_right_acceleration_v1.py').read_text('utf8')
    for begin, end in [('    def export_gradient(', '    def run_phase('), ("                require(digest(model.state_dict())==anchor_hash", '    for label,cls in')]:
        p.require(gpu[gpu.index(begin):gpu.index(end, gpu.index(begin))] == baseline[baseline.index(begin):baseline.index(end, baseline.index(begin))],
                  'Complete full export and original source/RNG/options/object restoration unchanged')
    p.require('budget(680)' in co and 'cpu_deadline=min(cpu_begin+180,860)' in co and 'proc.wait(timeout=910)' in start
              and protocol['watchdog_seconds'] + plan['CPU_seconds'] + protocol['cleanup_reserve_seconds'] == 900,
              'Shared900sec includes CPU180/latest860 and cleanup40; GPU hard stop680; root guard not extension')
    mats = {r['role']: r['binding']['path'] for r in protocol['materials']}
    req, prior, coverage = (p.read(mats[k]) for k in ('next_requirements', 'existing_current17', 'current_coverage'))
    quality = p.read(mats['quality_requirements'])
    caps = {r['metric']: r['required_maximum'] for r in quality['requirements']}
    support = p.read(mats['support_plan'])
    expressions = {r['metric']: r for r in support['recovery_expressions']}
    p.require(req['descriptive_priority']['direct_metrics'] == metrics == [r['metric'] for r in protocol['metric_specs']]
              and protocol['existing_current17_maps'] == prior['current17_maps']
              and protocol['existing_current17_metrics'] == prior['current24_metrics'][:17]
              and prior['current_gradient_anchor_hash'] == protocol['temporary_anchor_hash'],
              'Only named velocity pair and17 current-anchor maps')
    rows = {r['metric']: r for r in coverage['rows']}
    covered = {k for k, r in rows.items() if r['parameter_gradient_at_E346_available']}
    conditional = covered | set(metrics) | {full}
    missing_failed = {k for k, r in rows.items() if not r['current_passed'] and k not in conditional}
    p.require(len(rows) == 173 and all(r['original_cap'] == caps[k] and r['mandatory_actual_acceptance']
                                      and r['current_passed'] == (r['current_value'] <= caps[k]) for k, r in rows.items())
              and len(covered) == 24 and not covered & set(metrics + [full]) and len(conditional) == 27
              and sum(not rows[k]['current_passed'] for k in conditional) == 25
              and sum(rows[k]['current_passed'] for k in conditional) == 2
              and rows[metrics[0]]['current_passed'] and not rows[metrics[1]]['current_passed']
              and missing_failed == {'component_mse/gesture_jerk/interior/all'},
              'Actual24 rows, conditional27=25failed/2passing; passing seam retained; all-jerk gap remains')
    old_W = prior['recovery24_from_current17']
    W = [[float(i == j) for j in range(19)] for i in range(19)] + [r + [0., 0.] for r in old_W[17:24]] + [[0.] * 17 + weights]
    future_metrics = prior['current24_metrics'][:17] + metrics + prior['current24_metrics'][17:24] + [full]
    support_checks = []
    for i in range(19, 27):
        key = future_metrics[i]
        terms = expressions[key]['terms']
        expected_row = [0.] * 19
        for term in terms:
            expected_row[future_metrics.index(term['metric'])] = term['weight']
        value = sum(t['weight'] * rows[t['metric']]['current_value'] for t in terms)
        p.require(W[i] == expected_row and math.isclose(value, rows[key]['current_value'], abs_tol=1e-8, rel_tol=1e-12)
                  and expressions[key]['full_original_quality_cap_retained'], 'Each of eight original support identities and caps')
        support_checks.append(dict(metric=key, terms=terms, scalar_identity_abs_error=abs(value - rows[key]['current_value']), additional_direct_VJP=False))
    p.require(len(W) == 27 and all(len(r) == 19 for r in W)
              and W[19:26] == [r + [0., 0.] for r in old_W[17:24]], 'Seven previous recovery rows preserved')
    replay = p.read(mats['protection_real_replay'])
    p.require(replay['status'] == 'PASS_THREE_REAL_OUTPUTS_REJECTED_BY_COMPLETE_UNCHANGED_GUARDS'
              and not any(x['decision']['full_local_gate_accepted'] for x in replay['cases']), 'Original full acceptance strategy retained')
    blocked = ('user_authorization_v1.json', 'pipeline_deadline_v1.json', 'root_attempt_v1.json', 'run_consumed_v1.json', 'worker_result_v1.json', 'author_review_v1.json')
    p.require(not any((p.OUT / name).exists() for name in blocked) and not list(p.OUT.glob('*_gradients.bin')),
              'CPU preparation creates no GPU authorization, attempt or maps')
    dimensions = p.save('full67_input_and_current19_dimension_review_v1.json', dict(
        status='PASS67_UNIQUE_INPUTS_NINETEEN_COLUMNS_EIGHT_ORIGINAL_SUPPORTS', all67_paths=paths,
        accepted_existing_full_files=65, uncreated_new_full_maps=2, stream_product_shape=[67, 19],
        prospective_recovery_matrix=W, recovery_shape=[27, 19], prospective_metric_order=future_metrics,
        all_eight_support_checks=support_checks, expected_full_stream_bytes=b.FULL_BYTES,
        current_actual_direct_maps=17, current_actual_support_recoveries=7, current_actual_metric_derivative_coverage=24,
        conditional_direct_maps=19, conditional_support_recoveries=8, conditional_coverage=27,
        conditional_failed_derivative_coverage=25, conditional_passing_derivative_coverage=2,
        conditional_unmeasured_failed=1, conditional_unmeasured_passing=145,
        conditional_missing_failed_metrics=sorted(missing_failed), new_full_velocity_weights=weights,
        passing_velocity_seam_required=True, all_original_guards_retained=True,
        actual67_SHA_and_new_parameter_backwards_pending=True, no_mock_network_callbacks=True))
    scope = p.save('prospective_GPU_case_scope_v1.json', dict(
        status='CPU_PREFLIGHTED_TWO_RIGHT_VELOCITY_CASE_NOT_AUTHORIZED_OR_STARTED',
        scope='TWO_E346_RIGHT_VELOCITY_PARAMETER_VJPS_AND_CPU_TOTAL_900_SECONDS',
        protocol_binding=p.snapshot(p.NS + '/protocol_v1.json')['binding'], CPU_plan_binding=p.snapshot(p.NS + '/CPU_review_plan_v1.json')['binding'],
        startup_acceptance_binding=p.snapshot(p.NS + '/startup_acceptance_v1.json')['binding'],
        orchestrator_binding=p.snapshot(b.COORD)['binding'], root_launcher_binding=p.snapshot(b.START)['binding'],
        metrics=metrics, current_anchor_hash=protocol['temporary_anchor_hash'], shared_seconds=900,
        GPU_supervisor_seconds=660, independent_GPU_hard_stop_seconds=680, CPU_review_seconds=180,
        CPU_latest_owner_second=860, cleanup_reserve_seconds=40, parameter_VJPs=2, normal_and_checkpoint_forwards=2,
        field_calls_per_network=3200, new_complete_map_bytes=2496675584, CPU_review_full_files=67,
        CPU_review_full_bytes=b.FULL_BYTES, GPU_authorized=False, GPU_started=False, new_correction_solves=0,
        new_parameter_points=0, new_updates=0, automatic_retries=0, automatic_later_batches=False, training_authorized=False))
    summary = dict(
        status='PASS_E368_TWO_RIGHT_VELOCITY_EXECUTOR_CPU_PREPARATION_GPU_NOT_STARTED',
        protocol_binding=p.snapshot(p.NS + '/protocol_v1.json')['binding'], CPU_plan_binding=p.snapshot(p.NS + '/CPU_review_plan_v1.json')['binding'],
        startup_acceptance_binding=p.snapshot(p.NS + '/startup_acceptance_v1.json')['binding'],
        physical_CPU_review_binding=p.snapshot(p.NS + '/real_physical_CPU_preflight_v1.json')['binding'],
        native_lifecycle_binding=p.snapshot(p.NS + '/native_smoke_result_v1.json')['binding'],
        dimension_review_binding=dimensions, prospective_GPU_scope_binding=scope,
        measured_cost_budget_binding=protocol['measured_cost_budget_binding'], current_anchor_hash=protocol['temporary_anchor_hash'],
        proposed_metrics=metrics, physical_CPU_seconds=physical['CPU_seconds'], CPU_output_normal_coordinates=23040,
        CPU_output_normal_max_abs_error=0., full_support_normal_identity_max_abs_error=recovery[0]['normal_max_abs_error'],
        actual_current_metric_derivative_coverage=24, conditional_coverage_after_success=27,
        conditional_failed_derivative_coverage=25, conditional_passing_derivative_coverage=2,
        conditional_still_unmeasured_failed=1, conditional_still_unmeasured_passing=145,
        conditional_missing_failed_metrics=sorted(missing_failed), new_support_recoveries=1,
        all_eight_original_support_weight_sets_checked=True, proposed_shared_case_seconds=900,
        proposed_full_input_files=67, proposed_full_input_bytes=b.FULL_BYTES, proposed_new_full_map_bytes=2496675584,
        original_CPU_process_handles_and_native_Jobs_closed=True, GPU_started=False, GPU_execution_authorized=False,
        fresh_GPU_inventory_and_new_parameter_backwards_pending=True, full67_file_SHA_review_pending=True,
        fresh_parameter_finite_difference_checks_available=False, all173_caps_42_intervals_1440_floors_and_upper_retained=True,
        current_actual_quality_passed=147, current_actual_quality_total=173, quality='LOCAL_REGRESSION_STOP',
        new_GPU_calls=0, new_model_calls=0, new_parameter_VJPs=0, new_parameter_points=0,
        new_parameter_solutions=0, new_updates=0, paper_files_edited=False, training_authorized=False,
        next_scope='One separately accepted900sec case: right-finger velocity seam/interior only,67 full-file CPU review and original cleanup, then stop. No retry, later batch, solve, new point, update, checkpoint commit or training.')
    binding = p.save('execution_summary_20261018_v1.json', summary)
    target = binding['path']
    notice = (f'> **2026-10-18 E368右手指速度两项执行器CPU准备完成，GPU未启动**：原物理模块两标量及23040输出导数坐标与同锚点银行差0，CPU{physical["CPU_seconds"]:.3f}秒；'
              f'速度整段恢复使用原权重3/59、56/59，导数恒等误差{recovery[0]["normal_max_abs_error"]:.3g}。'
              '八支持原权重/标量/门限、七既有恢复保留、67唯一路径/67x19全图与27x19恢复维度、65既有文件身份及真实CPU嵌套Job停止/句柄关闭核验通过。'
              '右指速度接缝目前通过，仍为整段恢复必需项。未来单批15分钟包括两前向/两回传（3200场/网络）、2.497GB新图、67全文件83.639GB CPU复核和清理；历史耗时非保证。'
              '当前仍24导数，完整成功才27（25失败/2通过），仍缺全身内部jerk一项失败及145通过导数；原173门/42区间/1440下界及上界保持。'
              f'本轮无GPU授权/执行、新回传、求解、新点、更新、训练或论文修改，质量仍147/173，无有限步保证。见[两项CPU预检与停止方案]({target})。')
    changes = {}
    for name in ('PROGRESS.md', 'PAPER_WORKBENCH.md', 'paper-workbench/tasks.md'):
        text = (ROOT / name).read_text('utf8')
        p.require('E368右手指速度两项执行器CPU准备完成' not in text, 'Unique E368 delivery')
        pos = 0 if name == 'PROGRESS.md' else text.index('\n') + 1
        local = notice.replace('](logs/', '](../logs/') if name.startswith('paper-workbench/') else notice
        add = '\n' + local + '\n\n'
        if name.endswith('tasks.md'):
            add += '- [x] P1 完成E368右手速度两项执行器CPU准备；两原生标量/23040导数、八支持原权重、67文件/19梯度维度及真实停止关闭通过，保留通过接缝，无GPU或模型变更。\n\n'
        changes[name] = text[:pos] + add + text[pos:]
    name = 'paper-workbench/experiments.md'
    text = (ROOT / name).read_text('utf8')
    p.require('| E-368 |' not in text, 'Unique E368 experiment')
    pos = text.index('| E-367 |')
    row = (f'| E-368 | 右手指速度接缝/内部执行器CPU准备 | 两原生标量/23040输出导数、八支持原权重和67x19维度 | '
           f'差0；3/59、56/59恢复；真实停止关闭通过 | [CPU预检与停止方案](../{target}) | '
           '当前24导数；成功才27，仍缺全身内部jerk；未来900秒含83.639GB复核 | 无GPU授权/执行、新梯度/求解/新点/训练，质量147/173 |\n')
    changes[name] = text[:pos] + row + text[pos:]
    for name, text in changes.items():
        (ROOT / name).write_text(text, 'utf8')
    commands = []
    for action in ('update', 'check'):
        result = subprocess.run([str(ROOT / '.venv/Scripts/python.exe'), '-B', '-X', 'utf8',
                                 str(ROOT / 'paper-workbench/tools/workbench.py'), action],
                                cwd=ROOT, capture_output=True, text=True, encoding='utf8', timeout=60)
        commands.append(dict(action=action, returncode=result.returncode, stdout=result.stdout, stderr=result.stderr))
        p.require(result.returncode == 0, 'Workbench command passed')
        print(json.dumps(commands[-1], ensure_ascii=False), flush=True)
    p.require('27 open / 351 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],
              'One CPU preparation task delivered and no broken links')
    p.require(commands[1]['stdout'].splitlines()[1:] == ['  - missing chapter: 致谢', '  - task board contains 27 open tasks'], 'Only existing warnings')
    for row in protocol['sources'] + protocol['protected'] + list(plan['inputs'].values()):
        p.verify(dict(binding=row['binding'], identity=row['identity']))
    for row in existing:
        p.require(p.common.identity(p.common.plain(ROOT / row['binding']['path'])) == row['identity'], 'All65 previous maps unchanged after delivery')
    p.require(not any((p.OUT / name).exists() for name in blocked) and not list(p.OUT.glob('*_gradients.bin')), 'No GPU case or authorization created')
    result = p.save('post_delivery_checks_v1.json', dict(
        status='PASS_E368_CPU_RIGHT_VELOCITY_PREPARATION_DELIVERED', summary_binding=binding,
        finalizer_binding=p.snapshot(SOURCE)['binding'], workbench_commands=commands,
        operational_bindings=[p.snapshot(x)['binding'] for x in (*changes.keys(), 'paper-workbench/DASHBOARD.md')],
        all_frozen_sources_and_protected_files_unchanged=True, all65_preexisting_map_identities_unchanged=True,
        all_eight_support_weight_sets_checked=True, original_CPU_handles_and_native_Jobs_closed=True,
        GPU_started=False, GPU_authorization_created=False, new_parameter_VJPs=0, new_parameter_points=0,
        new_correction_solves=0, new_updates=0, automatic_later_batches=False,
        quality='LOCAL_REGRESSION_STOP', paper_files_edited=False, training_authorized=False))
    print(json.dumps(dict(status='PASS_E368_CPU_PREPARATION_DELIVERED', binding=result)), flush=True)


if __name__ == '__main__':
    main()
