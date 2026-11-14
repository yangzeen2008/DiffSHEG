# -*- coding: utf-8 -*-
"""Deliver the single CPU numerical solution, preserving strict residual boundaries."""
from pathlib import Path
import json
import math
import subprocess
import sys

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import solve_e373_current28_cpu_v1 as p

SOURCE = 'assets/finalize_e373_current28_cpu_v1.py'


def main():
    p.c.framework_free()
    plan, outcome, author = p.load('CPU_plan_v1.json'), p.load('actual_outcome_v1.json'), p.load('author_review_v1.json')
    clean = outcome['owned_cleanup']
    p.c.require(outcome['status'] == 'PASS_E373_OWNED_CPU_ASSESSMENT_AND_CLEANUP' and not outcome['errors']
                and outcome['parent_seconds'] < 110 and outcome['original_CPU_resources_closed']
                and clean['job_empty'] and clean['job_close']['closed'] and clean['popen_close']['physical_handle_closed']
                and not clean['failure_facts'], 'Owned original CPU Job/handle closed within budget')
    p.c.require(author['status'] == 'PASS_E373_ONE_CPU_FEASIBILITY_MINIMUM_AND_INDEPENDENT_NUMERICAL_CERTIFICATE'
                and author['CPU_seconds'] < 90 and author['CPU_peak_RSS_bytes'] < 1 << 30
                and author['new_LP_solves'] == author['new_QP_solves'] == 1 and author['QP_success'], 'One LP/one QP and independent review completed')
    for row in plan['sources'] + plan['protected'] + list(plan['inputs'].values()):
        p.c.verify(row)
    for key in ('solution_binding', 'independent_review_binding'):
        p.c.require(p.c.snapshot(author[key]['path'])['binding'] == author[key], 'Exact numerical result binding')
    solution = p.read(author['solution_binding']['path'])
    review = p.read(author['independent_review_binding']['path'])
    problem = p.read(plan['inputs']['problem']['binding']['path'])
    contract = p.read(plan['inputs']['contract']['binding']['path'])
    p.c.require(solution['problem_binding'] == plan['inputs']['problem']['binding']
                and solution['current_anchor_hash'] == problem['current_anchor_hash']
                and solution['metric_order'] == problem['metric_order'] and solution['basis_order'] == problem['basis_order']
                and len(solution['unit_direction_coefficients']) == len(solution['raw_gradient_coefficients']) == 20
                and not solution['full_parameter_displacement_materialized'] and not solution['actual_parameter_point_evaluated'],
                'Only20 fixed small coefficients, no full model point')
    p.c.require(review['status'] == 'PASS_INDEPENDENT_DECIMAL60_NATIVE28_PARAMETER_OPTIMALITY_NUMERICAL'
                and review['maximum_cap_scaled_primal_violation'] <= 1e-8 and review['relative_parameter_stationarity'] <= 1e-8
                and review['scale_normalized_objective_gap'] <= 1e-8 and review['scale_normalized_complementarity'] <= 1e-8
                and math.isclose(review['independently_recomputed_parameter_norm'], solution['parameter_displacement_norm'], rel_tol=1e-12)
                and review['actual_quality_not_evaluated'] and not review['finite_quality_certified'], 'Independent raw/native numerical optimum certificate')
    predictions = review['predictions']
    p.c.require(len(predictions) == 28 and [r['metric'] for r in predictions] == problem['metric_order']
                and sum(r['role'] == 'failed_target_to_original_cap' for r in predictions) == 26
                and sum(r['role'] == 'passing_derivative_no_worsening' for r in predictions) == 2,
                'All26 failed targets and two passing guards independently reported')
    positive = [r['metric'] for r in predictions if not r['strict_local_lower_passed'] or not r['strict_local_upper_passed']]
    p.c.require(positive == review['rows_with_positive_roundoff_residual'] == author['positive_roundoff_rows']
                and review['strict_all28_local_rows_satisfied'] == (not positive)
                and solution['exact_local_rows_satisfied'] == (not positive), 'No positive residual silently rounded into exact feasibility')
    for key in ('new_parameter_vectors_constructed', 'new_full_parameter_files', 'new_GPU_calls', 'new_model_calls',
                'new_parameter_points', 'new_parameter_VJPs', 'new_updates'):
        p.c.require(author[key] == 0, 'No full maps, model point or update')
    ledger, qp_receipt = p.load('solver_ledger_v1.json'), p.load('QP_start_receipt_v1.json')
    p.c.require(ledger['LP_calls'] == qp_receipt['QP_calls'] == 1 and ledger['automatic_retries'] == 0,
                'Single consumed solve scope; no retry')
    norm = solution['parameter_displacement_norm']
    next_ = p.save('next_CPU_unique_candidate_requirements_v1.json', dict(
        status='CPU_UNIQUE_CANDIDATE_MATERIALIZATION_PREPARATION_NEXT_NO_GPU_OR_NEW_SOLVE',
        solution_binding=author['solution_binding'], independent_native_review_binding=author['independent_review_binding'],
        original_problem_binding=plan['inputs']['problem']['binding'], original_finite_validation_contract_binding=plan['inputs']['contract']['binding'],
        current_anchor_hash=problem['current_anchor_hash'], fixed_unit_coefficients=solution['unit_direction_coefficients'],
        fixed_raw_gradient_coefficients=solution['raw_gradient_coefficients'], fixed_norm=norm,
        parameter_map_bindings_and_identities=contract['parameter_map_bindings_and_identities'],
        anchor_materials=contract['anchor_materials'], named_layout=contract['named_layout'],
        scope='CPU-only prepare and, within a newly frozen bounded materialization budget, export one immutable E346-plus-this-displacement candidate from these exact20 small coefficients and20 current full maps. Validate full hashes, named coordinates, Float64 accumulation, source anchor displacement, model-dtype quantization and unique candidate identity. No new solve, residual refit, rescaling, alternate candidate, GPU, actual model-point evaluation or training. GPU point validation needs its own concrete bounded protocol and acceptance.',
        all_original173_42_1440_and_upper_actual_gates_mandatory=True, all145_unmeasured_passing_actual_guards_retained=True,
        positive_numerical_boundary_residuals=positive, exact_local_all_rows_satisfied=not positive,
        finite_quality_certified=False, new_GPU_authorized=False, new_correction_solve_authorized=False,
        new_actual_parameter_point_authorized=False, automatic_later_candidates=False, training_authorized=False))
    s = dict(status='PASS_E373_ONE_CPU_NUMERICAL_MINIMUM_DISPLACEMENT_ASSESSMENT_DELIVERED',
        problem_binding=plan['inputs']['problem']['binding'], solution_binding=author['solution_binding'],
        independent_review_binding=author['independent_review_binding'], author_review_binding=p.c.snapshot(p.NS + '/author_review_v1.json')['binding'],
        actual_outcome_binding=p.c.snapshot(p.NS + '/actual_outcome_v1.json')['binding'], next_CPU_requirements_binding=next_,
        current_anchor_hash=problem['current_anchor_hash'], numerically_feasible_fixed_local_problem=True,
        minimum_parameter_displacement_norm=norm, CPU_seconds=author['CPU_seconds'], parent_seconds=outcome['parent_seconds'],
        CPU_peak_RSS_bytes=author['CPU_peak_RSS_bytes'], QP_iterations=author['QP_iterations'],
        active_upper=solution['active_upper'], active_lower=solution['active_lower'],
        normalized_certificate=author['normalized_certificate'], independent_maximum_cap_scaled_violation=review['maximum_cap_scaled_primal_violation'],
        independent_relative_parameter_stationarity=review['relative_parameter_stationarity'], independent_objective_gap=review['physical_objective_gap'],
        exact_all28_local_rows_satisfied=not positive, positive_roundoff_rows=positive,
        all26_failed_targets_modeled=True, measured_passing_guards=2, remaining_unmodeled_passing_actual_guards=145,
        original_CPU_resources_closed=True, new_LP_solves=1, new_QP_solves=1, automatic_retries=0,
        new_GPU_calls=0, new_parameter_VJPs=0, new_parameter_points=0, new_parameter_vectors_constructed=0,
        new_full_parameter_files=0, new_updates=0, no_full_map_reread=True, no_optimizer_loss_weights_selected=True,
        actual_quality_retested=False, current_actual_quality_passed=147, current_actual_quality_total=173,
        finite_quality_certified=False, quality='LOCAL_REGRESSION_STOP', training_authorized=False, paper_files_edited=False)
    binding = p.save('execution_summary_20261018_v1.json', s)
    target = binding['path']
    notice = (f'> **2026-10-18 E373固定28行修正问题CPU求解完成**：一次可行性LP和一次最小位移QP（{author["QP_iterations"]}迭代），CPU{author["CPU_seconds"]:.3f}秒，父{outcome["parent_seconds"]:.3f}秒，原CPU Job/句柄关闭。'
              f'在20维当前梯度空间数值可行，参数位移范数{norm:.12g}；Decimal60原生响应/原参数空间对偶证书通过，最大门限归一化违规{review["maximum_cap_scaled_primal_violation"]:.3g}。'
              f'{len(positive)}个边界行有正舍入残差，完整保留，不称严格28/28通过。26失败项与两通过项均有预测，145未测通过导数仍需实际输出验收；没有有限步安全保证。'
              '本轮只输出20小系数和证书，无完整梯度重读、参数文件、新模型点、GPU、回传、更新、重试、训练或论文修改，真实质量仍147/173。'
              f'下一CPU范围为将唯一固定系数制成可复核候选文件及准备单点验证预算，禁止新求解/缩放/备用候选。见[数值解与独立证书]({target})。')
    changes = {}
    for name in ('PROGRESS.md', 'PAPER_WORKBENCH.md', 'paper-workbench/tasks.md'):
        text = (ROOT / name).read_text('utf8')
        p.c.require('E373固定28行修正问题CPU求解完成' not in text, 'Unique E373 delivery')
        pos = 0 if name == 'PROGRESS.md' else text.index('\n') + 1
        local = notice.replace('](logs/', '](../logs/') if name.startswith('paper-workbench/') else notice
        add = '\n' + local + '\n\n'
        if name.endswith('tasks.md'):
            add += '- [x] P1 完成E373一次CPU固定28行可行性/最小位移求解与独立原生证书；保留数值边界残差，无大图重读/参数文件/GPU/新点/模型变更。\n\n'
        changes[name] = text[:pos] + add + text[pos:]
    name = 'paper-workbench/experiments.md'
    text = (ROOT / name).read_text('utf8')
    p.c.require('| E-373 |' not in text, 'Unique E373 experiment')
    pos = text.index('| E-372 |')
    row = (f'| E-373 | 固定28行/20坐标可行性与最小位移CPU求解 | 单次1LP+1QP；独立原生/原参数对偶复核 | '
           f'数值可行，位移范数{norm:.8g}，CPU{author["CPU_seconds"]:.3f}秒；{len(positive)}边界正舍入残差保留 | '
           f'[数值解与独立证书](../{target}) | 无严格实际质量通过或有限步保证；下一仅唯一候选CPU落盘准备 | 无完整参数文件/GPU/新点/更新/训练，质量147/173 |\n')
    changes[name] = text[:pos] + row + text[pos:]
    for name, text in changes.items():
        (ROOT / name).write_text(text, 'utf8')
    commands = []
    for action in ('update', 'check'):
        result = subprocess.run([str(ROOT / '.venv/Scripts/python.exe'), '-B', '-X', 'utf8', str(ROOT / 'paper-workbench/tools/workbench.py'), action],
                                cwd=ROOT, capture_output=True, text=True, encoding='utf8', timeout=60)
        commands.append(dict(action=action, returncode=result.returncode, stdout=result.stdout, stderr=result.stderr))
        p.c.require(result.returncode == 0, 'Workbench command passed')
        print(json.dumps(commands[-1], ensure_ascii=False), flush=True)
    p.c.require('27 open / 358 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'], 'One CPU solve task delivered and no broken links')
    p.c.require(commands[1]['stdout'].splitlines()[1:] == ['  - missing chapter: 致谢', '  - task board contains 27 open tasks'], 'Only existing warnings')
    for row in plan['sources'] + plan['protected'] + list(plan['inputs'].values()):
        p.c.verify(row)
    receipt = p.save('post_delivery_checks_v1.json', dict(status='PASS_E373_CPU_NUMERICAL_SOLUTION_DELIVERED',
        summary_binding=binding, finalizer_binding=p.c.snapshot(SOURCE)['binding'], workbench_commands=commands,
        operational_bindings=[p.c.snapshot(x)['binding'] for x in (*changes.keys(), 'paper-workbench/DASHBOARD.md')],
        all_frozen_sources_small_inputs_and_protected_files_unchanged=True, original_CPU_resources_closed=True,
        new_LP_solves=1, new_QP_solves=1, no_automatic_retry=True, new_full_parameter_files=0, new_parameter_points=0,
        new_GPU_calls=0, new_updates=0, no_full_map_reread=True, training_authorized=False, paper_files_edited=False))
    print(json.dumps(dict(status='PASS_E373_DELIVERY', binding=receipt)), flush=True)


if __name__ == '__main__':
    main()
