# -*- coding: utf-8 -*-
"""Deliver CPU readiness for one all-body interior jerk acquisition."""
from pathlib import Path
import ast
import json
import math
import subprocess
import sys

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import probe_e370_all_jerk_v1 as p
from assets import build_e370_all_jerk_preparation_v1 as b

SOURCE = 'assets/finalize_e370_all_jerk_preparation_v1.py'


def main():
    p.common.framework_free()
    protocol = p.load('protocol_v1.json')
    p.check(protocol)
    plan = p.load('CPU_review_plan_v1.json')
    prepared = p.load('prepared_review_v1.json')
    physical = p.load('real_physical_CPU_preflight_v1.json')
    native = p.load('native_smoke_result_v1.json')
    ready = p.load('startup_acceptance_v1.json')
    p.require(ready['status'] == 'PASS_ONE_ALL_JERK_STARTUP_CHECKS_GPU_NOT_STARTED'
              and prepared['status'] == 'PASS_ONE_E346_ALL_JERK_EXECUTOR_CPU_PREFLIGHT'
              and physical['status'] == 'PASS_ONE_ALL_JERK_NORMAL_NO_NEW_SUPPORT_RECOVERY_CPU'
              and physical['one_scalar_checked'] and physical['one_full11520_output_normal_checked']
              and len(physical['checks']) == 1 and physical['checks'][0]['metric'] == b.METRIC
              and physical['checks'][0]['output_normal_error'] == 0 and physical['checks'][0]['output_normal_nonzero']
              and physical['support_recoveries'] == [] and plan['support_weights'] == [], 'Original scalar/all11520 normals, no new support recovery')
    close, clean = prepared['original_physical_CPU_process_handle_close'], native['owned_cleanup']
    p.require(close['physical_handle_closed'] and close['primary_failure'] is None
              and native['status'] == 'PASS_REAL_CPU_NESTED_JOB_SHARED_QPC_AND_HARD_STOP' and not native['errors']
              and clean['job_empty'] and clean['job_close']['closed']
              and clean['popen_close']['physical_handle_closed'] and not clean['failure_facts'], 'Real nested Job hard-stop and original CPU handles closed')
    for row in protocol['sources'] + protocol['protected'] + list(plan['inputs'].values()):
        p.verify(dict(binding=row['binding'], identity=row['identity']))
    for row in protocol['materials']:
        if row['binding']['bytes'] < 4 << 20:
            p.verify(dict(binding=row['binding'], identity=row['identity']))
        else:
            p.require(p.common.identity(p.common.plain(ROOT / row['binding']['path'])) == row['identity'], 'Large material identity; full SHA deferred to owned case')
    existing = plan['big_files'] + plan['existing_current19_files']
    for row in existing:
        p.require(p.common.identity(p.common.plain(ROOT / row['binding']['path'])) == row['identity'], 'All67 existing full map identities unchanged')
    paths = [r['binding']['path'] for r in existing] + [p.NS + '/' + b.LABEL + '_gradients.bin']
    p.require(len(existing) == 67 and len(paths) == len(set(paths)) == 68 and plan['expected_full_files'] == 68
              and plan['expected_full_stream_bytes'] == 68 * 156042224 * 8 == b.FULL_BYTES, '68 unique full inputs,67 existing and one prospective')
    source_paths = (p.SOURCE, b.AUDIT, b.STREAM, b.COORD, b.START, b.SCALAR, b.SOURCE, SOURCE)
    texts = {path: (ROOT / path).read_text('utf8') for path in source_paths}
    for text in texts.values():
        ast.parse(text)
    gpu, cpu, stream, co, start = (texts[k] for k in (p.SOURCE, b.AUDIT, b.STREAM, b.COORD, b.START))
    stream_function = next(n for n in ast.parse(stream).body if isinstance(n, ast.FunctionDef) and n.name == 'stream')
    numbers = {n.value for n in ast.walk(stream_function) if isinstance(n, ast.Constant) and type(n.value) is int}
    p.require(not numbers & {51, 53, 55, 57, 58, 60, 62, 64, 65, 67}
              and "len(inputs)==68 and len({x['binding']['path'] for x in inputs})==68" in stream
              and 'np.zeros((68,20))' in stream and 'np.empty((68,n)' in stream and 'range(20)' in stream
              and 'bytes_read=68*coordinates*8' in stream and 'cross.shape==(48,20) and H.shape==(20,20)' in stream,
              'Exact68-file stream,20 products/digests and all coordinate bytes')
    expected = "W=np.vstack([np.eye(20),np.pad(np.asarray(existing['recovery27_from_current19'])[19:27],((0,0),(0,1)))])"
    p.require(expected in cpu and 'W[20:28,:19]' in cpu and 'W[20:28,19:]' in cpu
              and "physical['support_recoveries']==[]" in cpu and "existing['current27_metrics'][19:27]" in cpu
              and "H[:19,:19],existing['current19_Gram']" in cpu
              and "cross[:,:19],existing['fixed48_to_current19_inner_products']" in cpu
              and "inputs=plan['big_files']+plan['existing_current19_files']+new" in cpu
              and 'H=products[48:68]' in cpu and "measured['named_digests'][i]==m['named_digest']" in cpu,
              'All19 prior maps and eight recoveries reproduce, zero new coefficients on preserved recoveries')
    p.require(protocol['parameter_VJPs'] == protocol['unique_parameter_metrics'] == protocol['expected_complete_parameter_files'] == 1
              and protocol['VJP_retain_graph'] == [False] and protocol['field_cap'] == protocol['expected_actual_field_calls'] == 2400
              and protocol['expected_raw_arrays'] == 28 and protocol['expected_map_bytes'] == b.FILE_BYTES,
              'Two forwards/one VJP,28 arrays and one complete map')
    p.require("w['parameter_VJPs']==1 and len(w['records'])==3 and len(w['gradient_maps'])==1 and len(phases)==2" in cpu
              and 'len(raw)==28' in cpu and 'len(maps)==1 and len(raw)==28' in gpu
              and 'pairs=individual_parameter_pullback(committed,params,q_bank,retain_graph=retain)' in gpu
              and 'Every archived E346 committed/window/prefix/mask exact' in gpu, 'Real live-history reverse primitive and archived E346 parity')
    baseline = (ROOT / 'assets/probe_e366_left_acceleration_v1.py').read_text('utf8')
    for begin, end in [('    def export_gradient(', '    def run_phase('), ("                require(digest(model.state_dict())==anchor_hash", '    for label,cls in')]:
        p.require(gpu[gpu.index(begin):gpu.index(end, gpu.index(begin))] == baseline[baseline.index(begin):baseline.index(end, baseline.index(begin))], 'Real full export and original source/RNG/options/object restoration unchanged')
    p.require('budget(680)' in co and 'cpu_deadline=min(cpu_begin+180,860)' in co and 'proc.wait(timeout=910)' in start
              and protocol['watchdog_seconds'] + plan['CPU_seconds'] + protocol['cleanup_reserve_seconds'] == 900,
              'Shared900sec includes CPU180/latest860 and cleanup40; GPU hard stop680, root guard is not extension')
    mats = {r['role']: r['binding']['path'] for r in protocol['materials']}
    req, prior, coverage = (p.read(mats[k]) for k in ('next_requirements', 'existing_current19', 'current_coverage'))
    caps = {r['metric']: r['required_maximum'] for r in p.read(mats['quality_requirements'])['requirements']}
    expressions = {r['metric']: r for r in p.read(mats['support_plan'])['recovery_expressions']}
    p.require(req['descriptive_priority']['direct_metrics'] == [b.METRIC] == [r['metric'] for r in protocol['metric_specs']]
              and protocol['existing_current19_maps'] == prior['current19_maps']
              and protocol['existing_current19_metrics'] == prior['current27_metrics'][:19]
              and prior['current_gradient_anchor_hash'] == protocol['temporary_anchor_hash'], 'Only named all-body interior jerk,19 current maps')
    rows = {r['metric']: r for r in coverage['rows']}
    covered = {k for k, r in rows.items() if r['parameter_gradient_at_E346_available']}
    failed = {k for k, r in rows.items() if not r['current_passed']}
    conditional = covered | {b.METRIC}
    p.require(len(rows) == 173 and all(r['original_cap'] == caps[k] and r['mandatory_actual_acceptance']
                                      and r['current_passed'] == (r['current_value'] <= caps[k]) for k, r in rows.items())
              and len(covered) == 27 and failed - covered == {b.METRIC} and len(conditional) == 28
              and len(failed) == 26 and failed <= conditional and sum(rows[k]['current_passed'] for k in conditional) == 2,
              'Actual27, conditional28=26failed/2passing;145 passing derivative guards still unmeasured')
    old_W = prior['recovery27_from_current19']
    W = [[float(i == j) for j in range(20)] for i in range(20)] + [r + [0.] for r in old_W[19:27]]
    future_metrics = prior['current27_metrics'][:19] + [b.METRIC] + prior['current27_metrics'][19:27]
    support_checks = []
    for i in range(20, 28):
        key = future_metrics[i]
        terms = expressions[key]['terms']
        expected_row = [0.] * 20
        for term in terms:
            expected_row[future_metrics.index(term['metric'])] = term['weight']
        value = sum(t['weight'] * rows[t['metric']]['current_value'] for t in terms)
        p.require(W[i] == expected_row and W[i][19] == 0 and math.isclose(value, rows[key]['current_value'], abs_tol=1e-8, rel_tol=1e-12)
                  and expressions[key]['full_original_quality_cap_retained'], 'Eight prior original support identities, caps and zero new coefficients')
        support_checks.append(dict(metric=key, terms=terms, scalar_identity_abs_error=abs(value - rows[key]['current_value']), new_all_jerk_coefficient=0., additional_direct_VJP=False))
    p.require(len(W) == 28 and all(len(r) == 20 for r in W) and W[20:28] == [r + [0.] for r in old_W[19:27]], 'Prospective28x20 recovery matrix preserves eight rows')
    replay = p.read(mats['protection_real_replay'])
    p.require(replay['status'] == 'PASS_THREE_REAL_OUTPUTS_REJECTED_BY_COMPLETE_UNCHANGED_GUARDS'
              and not any(x['decision']['full_local_gate_accepted'] for x in replay['cases']), 'Original173/42/1440/upper acceptance strategy retained')
    blocked = ('user_authorization_v1.json', 'pipeline_deadline_v1.json', 'root_attempt_v1.json', 'run_consumed_v1.json', 'worker_result_v1.json', 'author_review_v1.json')
    p.require(not any((p.OUT / name).exists() for name in blocked) and not list(p.OUT.glob('*_gradients.bin')), 'No GPU authorization, attempt or new map')
    dimensions = p.save('full68_input_and_current20_dimension_review_v1.json', dict(
        status='PASS68_UNIQUE_INPUTS_TWENTY_COLUMNS_EIGHT_PRESERVED_SUPPORTS', all68_paths=paths, accepted_existing_full_files=67,
        uncreated_new_full_maps=1, stream_product_shape=[68, 20], prospective_recovery_matrix=W, recovery_shape=[28, 20],
        prospective_metric_order=future_metrics, all_eight_support_checks=support_checks, expected_full_stream_bytes=b.FULL_BYTES,
        current_actual_direct_maps=19, current_actual_support_recoveries=8, current_actual_metric_derivative_coverage=27,
        conditional_direct_maps=20, conditional_support_recoveries=8, conditional_coverage=28,
        conditional_failed_derivative_coverage=26, conditional_passing_derivative_coverage=2,
        conditional_unmeasured_failed=0, conditional_unmeasured_passing=145, new_support_recoveries=0,
        all_original_guards_retained=True, actual68_file_SHA_and_new_parameter_backward_pending=True, no_mock_network_callbacks=True))
    scope = p.save('prospective_GPU_case_scope_v1.json', dict(
        status='CPU_PREFLIGHTED_ONE_ALL_JERK_CASE_NOT_AUTHORIZED_OR_STARTED', scope='ONE_E346_ALL_JERK_PARAMETER_VJPS_AND_CPU_TOTAL_900_SECONDS',
        protocol_binding=p.snapshot(p.NS + '/protocol_v1.json')['binding'], CPU_plan_binding=p.snapshot(p.NS + '/CPU_review_plan_v1.json')['binding'],
        startup_acceptance_binding=p.snapshot(p.NS + '/startup_acceptance_v1.json')['binding'], orchestrator_binding=p.snapshot(b.COORD)['binding'],
        root_launcher_binding=p.snapshot(b.START)['binding'], metrics=[b.METRIC], current_anchor_hash=protocol['temporary_anchor_hash'],
        shared_seconds=900, GPU_supervisor_seconds=660, independent_GPU_hard_stop_seconds=680, CPU_review_seconds=180,
        CPU_latest_owner_second=860, cleanup_reserve_seconds=40, parameter_VJPs=1, normal_and_checkpoint_forwards=2,
        field_calls_per_network=2400, new_complete_map_bytes=b.FILE_BYTES, CPU_review_full_files=68, CPU_review_full_bytes=b.FULL_BYTES,
        GPU_authorized=False, GPU_started=False, new_correction_solves=0, new_parameter_points=0, new_updates=0,
        automatic_retries=0, automatic_later_batches=False, training_authorized=False))
    summary = dict(
        status='PASS_E370_ONE_ALL_JERK_EXECUTOR_CPU_PREPARATION_GPU_NOT_STARTED', protocol_binding=p.snapshot(p.NS + '/protocol_v1.json')['binding'],
        CPU_plan_binding=p.snapshot(p.NS + '/CPU_review_plan_v1.json')['binding'], startup_acceptance_binding=p.snapshot(p.NS + '/startup_acceptance_v1.json')['binding'],
        physical_CPU_review_binding=p.snapshot(p.NS + '/real_physical_CPU_preflight_v1.json')['binding'], native_lifecycle_binding=p.snapshot(p.NS + '/native_smoke_result_v1.json')['binding'],
        dimension_review_binding=dimensions, prospective_GPU_scope_binding=scope, measured_cost_budget_binding=protocol['measured_cost_budget_binding'],
        current_anchor_hash=protocol['temporary_anchor_hash'], proposed_metrics=[b.METRIC], physical_CPU_seconds=physical['CPU_seconds'],
        CPU_output_normal_coordinates=11520, CPU_output_normal_max_abs_error=0., original_native_scalar=physical['checks'][0]['scalar'],
        actual_current_direct_maps=19, actual_current_support_recoveries=8, actual_current_metric_derivative_coverage=27,
        conditional_coverage_after_success=28, conditional_failed_derivative_coverage=26, conditional_passing_derivative_coverage=2,
        conditional_still_unmeasured_failed=0, conditional_still_unmeasured_passing=145, new_support_recoveries=0,
        all_eight_original_support_weight_sets_checked=True, proposed_shared_case_seconds=900, proposed_full_input_files=68,
        proposed_full_input_bytes=b.FULL_BYTES, proposed_new_full_map_bytes=b.FILE_BYTES,
        original_CPU_process_handles_and_native_Jobs_closed=True, GPU_started=False, GPU_execution_authorized=False,
        fresh_GPU_inventory_and_new_parameter_backward_pending=True, full68_file_SHA_review_pending=True,
        fresh_parameter_finite_difference_checks_available=False, all173_caps_42_intervals_1440_floors_and_upper_retained=True,
        current_actual_quality_passed=147, current_actual_quality_total=173, quality='LOCAL_REGRESSION_STOP', new_GPU_calls=0,
        new_model_calls=0, new_parameter_VJPs=0, new_parameter_points=0, new_parameter_solutions=0, new_updates=0,
        paper_files_edited=False, training_authorized=False,
        next_scope='One separately accepted900sec case: all-body interior jerk only,68 full-file CPU review and original cleanup, then stop. No retry, later batch, solve, new point, update, checkpoint commit or training.')
    binding = p.save('execution_summary_20261018_v1.json', summary)
    target = binding['path']
    notice = (f'> **2026-10-18 E370全身内部jerk执行器CPU准备完成，GPU未启动**：原物理模块1标量及11520输出导数坐标与同锚点银行差0，CPU{physical["CPU_seconds"]:.3f}秒。'
              '无新增整段恢复，八既有表达式各自原权重/标量/门限通过，28x20恢复矩阵中八个既有恢复行新列均为零；68唯一路径/68x20全图复核维度、67既有图身份及真实CPU嵌套Job停止/句柄关闭通过。'
              '未来单批15分钟含两前向/1回传（2400场/网络）、1.248GB新图、68全文件84.887GB CPU复核及清理；历史耗时非保证。'
              '当前27导数，完整成功才28（26失败/2通过），届时所有26失败指标有导数，但145通过项仍缺导数；不等于消除26项质量失败，也不保证有限步共同改善。'
              f'原173门/42区间/1440下界与上界保持。本轮无GPU授权/执行、新回传、求解、新点、更新、训练或论文修改，质量仍147/173。见[单项CPU预检与停止方案]({target})。')
    changes = {}
    for name in ('PROGRESS.md', 'PAPER_WORKBENCH.md', 'paper-workbench/tasks.md'):
        text = (ROOT / name).read_text('utf8')
        p.require('E370全身内部jerk执行器CPU准备完成' not in text, 'Unique E370 delivery')
        pos = 0 if name == 'PROGRESS.md' else text.index('\n') + 1
        local = notice.replace('](logs/', '](../logs/') if name.startswith('paper-workbench/') else notice
        add = '\n' + local + '\n\n'
        if name.endswith('tasks.md'):
            add += '- [x] P1 完成E370全身内部jerk单项执行器CPU准备；原生标量/11520导数、八既有恢复、68文件/20梯度维度及真实停止关闭通过，无GPU或模型变更。\n\n'
        changes[name] = text[:pos] + add + text[pos:]
    name = 'paper-workbench/experiments.md'
    text = (ROOT / name).read_text('utf8')
    p.require('| E-370 |' not in text, 'Unique E370 experiment')
    pos = text.index('| E-369 |')
    row = (f'| E-370 | 全身内部jerk单项执行器CPU准备 | 原生标量/11520导数，八既有恢复/68x20维度 | '
           f'差0；真实停止关闭通过；未来900秒含84.887GB全图复核 | [CPU预检与停止方案](../{target}) | '
           '当前27导数，成功才28（26失败/2通过）；145通过项仍缺导数 | 无GPU授权/执行、新梯度/求解/新点/训练，质量147/173 |\n')
    changes[name] = text[:pos] + row + text[pos:]
    for name, text in changes.items():
        (ROOT / name).write_text(text, 'utf8')
    commands = []
    for action in ('update', 'check'):
        result = subprocess.run([str(ROOT / '.venv/Scripts/python.exe'), '-B', '-X', 'utf8', str(ROOT / 'paper-workbench/tools/workbench.py'), action],
                                cwd=ROOT, capture_output=True, text=True, encoding='utf8', timeout=60)
        commands.append(dict(action=action, returncode=result.returncode, stdout=result.stdout, stderr=result.stderr))
        p.require(result.returncode == 0, 'Workbench command passed')
        print(json.dumps(commands[-1], ensure_ascii=False), flush=True)
    p.require('27 open / 354 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'], 'One CPU task delivered, no broken links')
    p.require(commands[1]['stdout'].splitlines()[1:] == ['  - missing chapter: 致谢', '  - task board contains 27 open tasks'], 'Only existing warnings')
    for row in protocol['sources'] + protocol['protected'] + list(plan['inputs'].values()):
        p.verify(dict(binding=row['binding'], identity=row['identity']))
    for row in existing:
        p.require(p.common.identity(p.common.plain(ROOT / row['binding']['path'])) == row['identity'], 'All67 prior maps unchanged after delivery')
    p.require(not any((p.OUT / name).exists() for name in blocked) and not list(p.OUT.glob('*_gradients.bin')), 'No GPU case or authorization created')
    result = p.save('post_delivery_checks_v1.json', dict(
        status='PASS_E370_CPU_ALL_JERK_PREPARATION_DELIVERED', summary_binding=binding, finalizer_binding=p.snapshot(SOURCE)['binding'],
        workbench_commands=commands, operational_bindings=[p.snapshot(x)['binding'] for x in (*changes.keys(), 'paper-workbench/DASHBOARD.md')],
        all_frozen_sources_and_protected_files_unchanged=True, all67_preexisting_map_identities_unchanged=True,
        all_eight_support_weight_sets_checked=True, original_CPU_handles_and_native_Jobs_closed=True,
        GPU_started=False, GPU_authorization_created=False, new_parameter_VJPs=0, new_parameter_points=0, new_correction_solves=0,
        new_updates=0, automatic_later_batches=False, quality='LOCAL_REGRESSION_STOP', paper_files_edited=False, training_authorized=False))
    print(json.dumps(dict(status='PASS_E370_CPU_PREPARATION_DELIVERED', binding=result)), flush=True)


if __name__ == '__main__':
    main()
