# -*- coding: utf-8 -*-
"""Deliver the unique saved candidate and unconsumed finite-point preparation."""
from pathlib import Path
import json
import math
import subprocess
import sys

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import materialize_e374_current28_candidate_v1 as e
from assets import probe_e375_current28_fixed_point_v1 as p

SOURCE = 'assets/finalize_e374_e375_candidate_preparation_v1.py'


def main():
    e.c.framework_free()
    export, outcome, plan = e.load('materialization_review_v1.json'), e.load('materialization_outcome_v1.json'), e.load('materialization_plan_v1.json')
    e.c.require(outcome['status'] == 'PASS_E374_CPU_EXPORT_AND_ORIGINAL_RESOURCES_CLOSED'
        and not outcome['errors'] and outcome['original_process_closed'] and outcome['parent_seconds'] < 200,
        'Original one-export scope completed within budget')
    clean = outcome['owned_cleanup']
    e.c.require(clean['job_empty'] and clean['job_close']['closed'] and clean['popen_close']['physical_handle_closed']
        and not clean['failure_facts'], 'Original CPU Job and handle closed')
    e.c.require(export['status'] == 'PASS_E374_ONE_FIXED_CANDIDATE_FULL_EXPORT_READBACK_AND_DOUBLE_STATE_IDENTITY'
        and export['CPU_seconds'] < 180 and export['CPU_peak_RSS_bytes'] < 2 << 30
        and export['all21_original_full_input_SHAs_verified'] and export['all20_named_parameter_map_digests_verified']
        and export['all22_saved_readback_full_SHAs_verified'] and export['original_checkpoint_full_SHA_verified'],
        'All original maps, anchor, checkpoint and complete independent saved-byte review')
    solution = e.read(plan['inputs']['solution']['binding']['path'])
    e.c.require(export['fixed_raw_gradient_coefficients'] == solution['raw_gradient_coefficients']
        and math.isclose(export['effective_Double_addition_correction_norm'], solution['parameter_displacement_norm'], rel_tol=1e-12)
        and export['actual_runtime_parameter_dtype'] == 'torch.float64' and not export['Float32_cast_used']
        and export['E346_anchor_hash'] == plan['fixed_anchor_hash']
        and export['original_source_Double_hash'] == plan['derived_encoder_hash'], 'Fixed coefficients, unchanged precision and exact states')
    for row in plan['sources'] + plan['protected'] + list(plan['inputs'].values()):
        e.c.verify(row)
    for row in plan['big_files'] + [export['candidate']]:
        e.c.require(e.c.identity(e.c.plain(ROOT / row['binding']['path'])) == row['identity'],
                    'Full-SHA-reviewed large file identities unchanged; no unbounded reread')
    protocol, ready, prepared, replay, smoke = (p.load(name) for name in
        ('protocol_v1.json', 'startup_acceptance_v1.json', 'prepared_review_v1.json', 'native_gate_preflight_v1.json', 'native_smoke_result_v1.json'))
    p.check(protocol)
    for row in protocol['protected']:
        p.verify(row)
    e.c.require(ready['status'] == 'PASS_FIXED_POINT_STARTUP_CHECKS_GPU_NOT_STARTED'
        and ready['candidate_binding'] == export['candidate']['binding']
        and ready['protocol_binding'] == p.snapshot(p.NS + '/protocol_v1.json')['binding']
        and ready['prepared_review_binding'] == p.snapshot(p.NS + '/prepared_review_v1.json')['binding']
        and not any((p.OUT / x).exists() for x in ('user_authorization_v1.json', 'pipeline_deadline_v1.json', 'run_consumed_v1.json', 'finite_point_outputs_v1.npz')),
        'Concrete one-point startup ready, unconsumed, unauthorized and GPU not started')
    e.c.require(prepared['original_CPU_preflight_handle_close']['physical_handle_closed']
        and replay['passed_original173_metrics'] == 147 and replay['passed_original42_regions'] == 41
        and replay['passed_lower_floors'] == 1440 and replay['existential_upper_guard_passed']
        and replay['canonical42_direct_native_errors'] and replay['all147_passing_guards_evaluated']
        and smoke['status'] == 'PASS_REAL_CPU_NESTED_JOB_SHARED_QPC_AND_HARD_STOP', 'Actual E346 gate replay and native lifecycle checks')
    future = p.save('future_human_authorization_requirements_v1.json', dict(
        status='NOT_AUTHORIZATION_FUTURE_HUMAN_REPLY_REQUIRED',
        future_receipt_path=p.NS + '/user_authorization_v1.json',
        required_receipt_fields=dict(scope='ONE_CURRENT28_FIXED_POINT_ANCHOR_PARITY_AND_CPU_600_SECONDS',
            protocol_binding=ready['protocol_binding'], CPU_plan_binding=ready['CPU_plan_binding'],
            startup_acceptance_binding=p.snapshot(p.NS + '/startup_acceptance_v1.json')['binding'],
            orchestrator_binding=p.snapshot('logs/run_e375_current28_fixed_point_pipeline_20261018_v1.py')['binding'],
            candidate_binding=ready['candidate_binding']),
        direct_human_reply_confirmed=False, current_CPU_reply_authorizes_GPU=False,
        proposal='一次最多10分钟，仅复核E346原起点与E374唯一修正点，合计每网络1600次场求值；同一预算含173指标、42原生活动区、1440物理下限/上界的CPU复核和资源清理。无回传、求解、缩放、备用点、自动重试、训练、默认模型变更或holdout读取。',
        hard_owner_seconds=600, GPU_supervisor_stop_owner_second=420, independent_GPU_hard_stop_owner_second=440,
        CPU_seconds=120, CPU_hard_stop_owner_second=560, cleanup_reserve_seconds=40,
        root_guard_seconds=610, root_guard_is_not_a_case_deadline_extension=True,
        fresh_GPU_host_disk_inventory_required_in_authorized_runtime=True,
        frozen_GPU_UUID=p.UUID, frozen_GPU_name=p.GPU_NAME,
        future_launch_command=[p.BASE, '-I', '-S', '-B', '-X', 'utf8', 'assets/start_e375_current28_fixed_point_v1.py', '--launch'],
        no_training=True, automatic_retries=0))
    export_summary = e.save('execution_summary_20261018_v1.json', dict(
        status='PASS_E374_UNIQUE_FIXED_CANDIDATE_EXPORTED_AND_DELIVERED',
        export_review_binding=e.c.snapshot(e.NS + '/materialization_review_v1.json')['binding'],
        original_outcome_binding=e.c.snapshot(e.NS + '/materialization_outcome_v1.json')['binding'],
        candidate=export['candidate'], unique_candidate_state_hash=export['unique_candidate_state_hash'],
        fixed_solution_binding=export['solution_binding'], full_parameter_coordinates=export['full_parameter_coordinates'],
        CPU_seconds=export['CPU_seconds'], parent_seconds=outcome['parent_seconds'], CPU_peak_RSS_bytes=export['CPU_peak_RSS_bytes'],
        saved_correction_norm=export['saved_byte_correction_norm'], effective_correction_norm=export['effective_Double_addition_correction_norm'],
        Double_addition_roundoff_norm=export['Double_addition_roundoff_norm'],
        max_effective_native_response_cap_relative_difference=export['max_effective_native_response_cap_relative_difference'],
        all21_original_inputs_and22_readback_files_full_SHA_verified=True, all20_named_map_digests_verified=True,
        original_checkpoint_full_SHA_verified=True, exact_original_Double_and_E346_hashes_reproduced=True,
        one_immutable_parameter_file=True, original_CPU_resources_closed=True, actual_dtype='torch.float64',
        original_E373_positive_boundary_roundoff_residuals_preserved=True,
        actual_new_point_quality_not_evaluated=True, current_actual_quality_passed=147, current_actual_quality_total=173,
        new_LP_solves=0, new_QP_solves=0, new_GPU_calls=0, new_parameter_VJPs=0, new_actual_parameter_points=0, new_updates=0,
        no_rescaling_or_alternative=True, quality='LOCAL_REGRESSION_STOP', training_authorized=False, paper_files_edited=False))
    prep_summary = p.save('execution_summary_20261018_v1.json', dict(
        status='PASS_E375_SINGLE_FIXED_POINT_EXECUTOR_AND_NATIVE_GATES_PREPARED_GPU_NOT_STARTED',
        exported_candidate_summary_binding=export_summary, startup_acceptance_binding=p.snapshot(p.NS + '/startup_acceptance_v1.json')['binding'],
        protocol_binding=ready['protocol_binding'], CPU_plan_binding=ready['CPU_plan_binding'],
        native_gate_replay_binding=p.snapshot(p.NS + '/native_gate_preflight_v1.json')['binding'],
        native_nested_job_stop_binding=p.snapshot(p.NS + '/native_smoke_result_v1.json')['binding'],
        future_human_authorization_requirements_binding=future,
        candidate_binding=ready['candidate_binding'], unique_candidate_state_hash=export['unique_candidate_state_hash'],
        actual_E346_replay=dict(passed_metrics=147, total_metrics=173, passed_regions=41, total_regions=42,
            passed_lower_floors=1440, total_lower_floors=1440, existential_upper_passed=True, CPU_seconds=replay['CPU_seconds']),
        all147_passing_guards_and145_without_derivatives_retained=True, canonical42_native_absolute_error_predicates=True,
        strict_dual_reference_caps_and_all_other_existing_floors_retained=True, every_numeric_worsening_recorded_even_below_cap=True,
        fixed28_actual_vs_linear_comparison_prepared=True, local_predictions_never_accept_actual_quality=True,
        shared_GPU_CPU_cleanup_budget_seconds=600, new_GPU_authorized=False, new_actual_point_authorized=False,
        automatic_retries=0, new_GPU_calls=0, new_actual_parameter_points=0, new_updates=0,
        current_quality='LOCAL_REGRESSION_STOP', checkpoint_promotion_authorized=False, training_authorized=False, paper_files_edited=False))
    target = prep_summary['path']
    notice = (f'> **2026-10-18 E374唯一候选导出与E375单点准备完成**：固定E373的20个系数，完整552张量/156042224坐标制成唯一Float64位移文件（1248337792字节）；'
        f'CPU{export["CPU_seconds"]:.2f}秒、父{outcome["parent_seconds"]:.3f}秒、峰值{export["CPU_peak_RSS_bytes"]}字节，原进程/Job/句柄关闭。'
        f'21原输入完整SHA、20命名摘要、22文件独立回读、原checkpoint及Double源/E346状态哈希通过；实际加法位移范数{export["effective_Double_addition_correction_norm"]:.12g}。'
        f'真实E346输出CPU{replay["CPU_seconds"]:.3f}秒重放147/173、41/42、1440/1440及上界，保留全部147通过门的变化记录，42区域使用严格双参照直接原生绝对误差。'
        '唯一候选真实单点执行器、CPU验收和原生嵌套Job硬停止检查通过；拟单次10分钟总预算含起点+候选各800场/网络、CPU和清理，GPU尚未启动且授权未消费。'
        '本轮没有新求解/缩放/备用候选/回传/实际模型点/更新/训练或论文修改；真实质量仍147/173，数值预测不等于质量通过。'
        f'下一范围需单独接受这一次10分钟真实单点验证。见[候选与单点准备](%s)。' % target)
    changes = {}
    for name in ('PROGRESS.md', 'PAPER_WORKBENCH.md', 'paper-workbench/tasks.md'):
        text = (ROOT / name).read_text('utf8')
        e.c.require('E374唯一候选导出与E375单点准备完成' not in text, 'Unique candidate/preparation delivery')
        pos = 0 if name == 'PROGRESS.md' else text.index('\n') + 1
        local = notice.replace('](logs/', '](../logs/') if name.startswith('paper-workbench/') else notice
        add = '\n' + local + '\n\n'
        if name.endswith('tasks.md'):
            add += '- [x] P1 完成E374唯一固定系数Float64候选完整导出、独立回读与真实参数加法/状态哈希复核，无新求解或GPU。\n\n'
            add += '- [x] P1 完成E375单点执行器/严格原生173与42/1440验收准备、真实E346 CPU重放和资源停止检查，GPU未启动。\n\n'
        changes[name] = text[:pos] + add + text[pos:]
    name = 'paper-workbench/experiments.md'
    text = (ROOT / name).read_text('utf8')
    e.c.require('| E-374 |' not in text and '| E-375 |' not in text, 'Unique experiment delivery')
    pos = text.index('| E-373 |')
    rows = (f'| E-375 | 唯一候选真实单点执行与严格原生验收准备 | 起点+候选各800场/网络，未来单次10分钟含CPU/清理 | 真实E346重放147/173、41/42、1440下限/上界；原生停止通过 | [单点准备](../{target}) | 新候选真实质量未测；全147通过门变化记录，42直接原生误差 | GPU未启动、无授权消费/新点/更新/训练 |\n'
        f'| E-374 | 固定20系数唯一Float64候选CPU导出 | 完整552张量/156042224坐标，21输入/22回读全SHA | {export["CPU_seconds"]:.2f}秒，位移范数{export["effective_Double_addition_correction_norm"]:.10g}；唯一状态哈希固定 | [完整候选复核](../{export_summary["path"]}) | 文件/参数加法复核，不能作为真实质量通过 | 无新求解/缩放/GPU/实际模型点/训练 |\n')
    changes[name] = text[:pos] + rows + text[pos:]
    for name, text in changes.items():
        (ROOT / name).write_text(text, 'utf8')
    commands = []
    for action in ('update', 'check'):
        result = subprocess.run([str(ROOT / '.venv/Scripts/python.exe'), '-B', '-X', 'utf8', str(ROOT / 'paper-workbench/tools/workbench.py'), action],
            cwd=ROOT, capture_output=True, text=True, encoding='utf8', timeout=60)
        commands.append(dict(action=action, returncode=result.returncode, stdout=result.stdout, stderr=result.stderr))
        print(json.dumps(commands[-1], ensure_ascii=False), flush=True)
        e.c.require(result.returncode == 0, 'Workbench update/check passed')
    e.c.require('27 open / 360 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'], 'Two delivered tasks and no broken links')
    e.c.require(commands[1]['stdout'].splitlines()[1:] == ['  - missing chapter: 致谢', '  - task board contains 27 open tasks'], 'Only existing workbench warnings')
    for row in plan['sources'] + plan['protected'] + list(plan['inputs'].values()) + protocol['sources']:
        e.c.verify(row)
    receipt = p.save('post_delivery_checks_v1.json', dict(status='PASS_E374_E375_CANDIDATE_EXPORT_AND_UNCONSUMED_PREPARATION_DELIVERED',
        export_summary_binding=export_summary, preparation_summary_binding=prep_summary, finalizer_binding=e.c.snapshot(SOURCE)['binding'],
        workbench_commands=commands, operational_bindings=[e.c.snapshot(x)['binding'] for x in (*changes.keys(), 'paper-workbench/DASHBOARD.md')],
        all_frozen_sources_small_inputs_and_protected_files_unchanged=True, CPU_resources_closed=True,
        GPU_started=False, actual_new_candidate_not_evaluated=True, training_authorized=False, paper_files_edited=False))
    print(json.dumps(dict(status='PASS_E374_E375_DELIVERY', binding=receipt)), flush=True)


if __name__ == '__main__':
    main()
