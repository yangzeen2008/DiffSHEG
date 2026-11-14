# -*- coding: utf-8 -*-
"""Publish one fixed CPU correction problem and its independently checked bounds."""
from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import prepare_e372_correction_contract_v1 as p

SOURCE = 'assets/finalize_e372_correction_contract_v1.py'


def main():
    p.c.framework_free()
    target = p.NS + '/execution_summary_20261018_v1.json'
    s = p.read(target)
    p.c.require(s['status'] == 'PASS_E372_CPU_FIXED_CORRECTION_CONTRACT_PREPARED_NO_SOLVE', 'Contract compilation passed')
    for row in s['input_snapshots']:
        p.c.verify(row)
    p.c.require(p.c.snapshot(p.SOURCE)['binding'] == s['source_binding'], 'Executed compiler unchanged')
    for key in ('problem_binding', 'independent_review_binding', 'assessment_and_actual_contract_binding', 'next_CPU_requirements_binding'):
        p.c.require(p.c.snapshot(s[key]['path'])['binding'] == s[key], 'Exact reviewed contract binding')
    problem = p.read(s['problem_binding']['path'])
    review = p.read(s['independent_review_binding']['path'])
    contract = p.read(s['assessment_and_actual_contract_binding']['path'])
    next_ = p.read(s['next_CPU_requirements_binding']['path'])
    p.c.require(review['status'] == 'PASS_E372_DECIMAL560_RESPONSES_56_BOUNDS_400_METRIC_ENTRIES'
                and review['response_coefficient_count'] == 560 and review['bound_count'] == 56
                and review['parameter_metric_entry_count'] == 400
                and all(v == 20 for v in review['unit_basis_rank_sensitivity'].values())
                and review['no_LP_or_QP_executed'] and review['no_selected_coefficients_or_parameter_vector'], 'Independent Decimal60 coefficients/bounds/metric review')
    p.c.require(problem['status'] == 'COMPILED_UNSOLVED_HARD_NATIVE28_CURRENT20_MINIMUM_DISPLACEMENT_PROBLEM'
                and len(problem['basis_order']) == 20 and len(problem['rows']) == 28
                and len(problem['cap_relative_response_matrix']) == 28
                and all(len(r) == 20 for r in problem['cap_relative_response_matrix'])
                and sum(r['role'] == 'failed_target_to_original_cap' for r in problem['rows']) == 26
                and sum(r['role'] == 'passing_derivative_no_worsening' for r in problem['rows']) == 2,
                'Fixed28 hard rows in20 current-gradient coordinates')
    for row, lower, upper in zip(problem['rows'], problem['lower_scaled_changes'], problem['upper_scaled_changes']):
        p.c.require(row['predicted_native_lower'] == 0 and row['lower_scaled_change'] == lower
                    and row['upper_scaled_change'] == upper and lower <= upper
                    and row['actual_scientific_cap_unchanged'], 'Intrinsic nonnegativity and exact frozen interval bounds')
        if row['role'] == 'failed_target_to_original_cap':
            p.c.require(row['predicted_native_upper'] == row['original_native_cap'] < row['current_native_value'], 'Failed target reaches its original cap in the local model')
        else:
            p.c.require(upper == 0 and row['predicted_native_upper'] == row['current_native_value'] <= row['original_native_cap'], 'Two passing rows predict no worsening, original actual caps kept')
    p.c.require(problem['decision_vector'] is None and not problem['solver_executed']
                and not problem['correction_vector_constructed'] and not problem['optimizer_loss_weights_selected']
                and not problem['old48_used_as_proposal_basis'] and not problem['old_signed_residual_model_or_empirical_bands_used'],
                'No optimization, coefficient selection or old-anchor substitution')
    actual = contract['actual_acceptance']
    p.c.require(len(contract['parameter_map_bindings_and_identities']) == 20
                and len(contract['named_layout']) == 552 and len(actual['canonical42_native_predicates']) == 42
                and actual['all173_strict_native_caps_mandatory'] and actual['current147_passing_metrics_all_checked']
                and actual['rounded_energy_intervals_never_replace_direct_native_error']
                and actual['original1440_floors_and_other_existing_floors_mandatory']
                and actual['original_existential_upper_mandatory'] and actual['every_numeric_worsening_recorded_even_below_cap']
                and actual['new_failure_or_missing_nonfinite_inconsistent_evidence_is_STOP']
                and actual['no_finite_step_safety_guarantee'] and not actual['successful_full_gate_case_available']
                and len(contract['all145_unmeasured_passing_metrics']) == 145, 'All native finite guards and unmeasured passing protections mandatory')
    p.c.require(contract['maximum_feasibility_LP_solves'] == contract['maximum_minimum_norm_QP_solves'] == 1
                and contract['CPU_worker_seconds'] == 90 and contract['parent_total_seconds'] == 110
                and contract['automatic_retries'] == 0 and not contract['automatic_sweeps']
                and not contract['new_CPU_solve_authorized'] and not contract['new_GPU_authorized']
                and not contract['new_parameter_point_authorized'], 'Concrete future bounded assessment specification, not executed or authorized')
    p.c.require(next_['problem_binding'] == s['problem_binding'] and next_['assessment_contract_binding'] == s['assessment_and_actual_contract_binding']
                and not next_['new_CPU_solve_authorized'], 'Next one-assessment scope bound to the exact problem')
    for key in ('new_LP_solves', 'new_QP_solves', 'new_parameter_vectors_constructed', 'new_full_parameter_files',
                'new_GPU_calls', 'new_model_calls', 'new_parameter_points', 'new_parameter_VJPs', 'new_updates'):
        p.c.require(s[key] == 0, 'CPU preparation only')
    for item in contract['parameter_map_bindings_and_identities']:
        p.c.require(p.c.identity(p.c.plain(ROOT / item['binding']['path'])) == item['identity'], 'All20 current-map identities remain stable')
    for binding in contract['original_gate_source_bindings']:
        p.c.require(p.c.snapshot(binding['path'])['binding'] == binding, 'Original evaluator source binding unchanged')
    gpu_protocol = p.read(p.GPU + 'protocol_v1.json')
    for row in gpu_protocol['protected']:
        p.c.verify(row)
    notice = (f'> **2026-10-18 E372单次修正问题与验收契约CPU固定完成，未求解**：使用同一E346锚点20个真实梯度的单位方向，原命名552张量/156042224坐标保持；'
              '28行硬约束包含26失败项的一阶原门限目标和两已测通过项的一阶不恶化，28项标量非负下界保留，共56有限侧。'
              '目标固定为原参数欧氏位移最小化，不用损失权重、旧48锚点梯度或旧带符号残差/经验误差带。'
              f'Decimal60独立560响应系数/56界限/400参数度量项通过，20维数值秩稳定，CPU{s["CPU_seconds"]:.3f}秒；20大图仅查身份未重读。'
              '真实验收仍为173严格原生双参照门、42直接原生误差谓词、1440及其他既有下界/存在上界；145未测通过导数仍实际验收，记录所有数值恶化。'
              '可行性尚未求解；局部最小位移证书不保证有限步质量或实际安全半径。下一步为一次CPU90秒/父110秒固定可行性与最小位移评估（最多1LP+1QP，无重试/扫参）；'
              f'本轮无求解、系数选择、参数向量/新点、GPU、新回传、更新、训练或论文修改，质量仍147/173。见[固定问题与验收规则]({target})。')
    changes = {}
    for name in ('PROGRESS.md', 'PAPER_WORKBENCH.md', 'paper-workbench/tasks.md'):
        text = (ROOT / name).read_text('utf8')
        p.c.require('E372单次修正问题与验收契约CPU固定完成' not in text, 'Unique E372 delivery')
        pos = 0 if name == 'PROGRESS.md' else text.index('\n') + 1
        local = notice.replace('](logs/', '](../logs/') if name.startswith('paper-workbench/') else notice
        add = '\n' + local + '\n\n'
        if name.endswith('tasks.md'):
            add += '- [x] P1 完成E372固定20坐标/28硬行修正问题及完整验收契约；560系数/56界限/400度量项独立复核，通过项保护和严格42原生门保留，无求解/GPU/模型变更。\n\n'
        changes[name] = text[:pos] + add + text[pos:]
    name = 'paper-workbench/experiments.md'
    text = (ROOT / name).read_text('utf8')
    p.c.require('| E-372 |' not in text, 'Unique E372 experiment')
    pos = text.index('| E-371 |')
    row = (f'| E-372 | 固定硬约束最小参数位移问题与验收契约 | 20坐标/28行/56侧，560响应+400度量独立复核 | '
           f'26失败到原门，2通过预测不恶化，标量非负；尚未求解 | [固定问题与完整验收](../{target}) | '
           '下一次CPU90秒/父110秒最多1LP+1QP；原173/42/1440/上下界强制 | 无权重/向量/GPU/求解/新点/训练，质量147/173 |\n')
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
    p.c.require('27 open / 357 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'], 'One CPU task delivered, no broken links')
    p.c.require(commands[1]['stdout'].splitlines()[1:] == ['  - missing chapter: 致谢', '  - task board contains 27 open tasks'], 'Only existing warnings')
    for row in s['input_snapshots'] + gpu_protocol['protected']:
        p.c.verify(row)
    p.c.require(p.c.snapshot(p.SOURCE)['binding'] == s['source_binding'], 'Executed source unchanged after delivery')
    binding = p.save('post_delivery_checks_v1.json', dict(
        status='PASS_E372_CPU_FIXED_CORRECTION_CONTRACT_DELIVERED', summary_binding=p.c.snapshot(target)['binding'],
        problem_binding=s['problem_binding'], independent_review_binding=s['independent_review_binding'],
        finalizer_binding=p.c.snapshot(SOURCE)['binding'], workbench_commands=commands,
        operational_bindings=[p.c.snapshot(x)['binding'] for x in (*changes.keys(), 'paper-workbench/DASHBOARD.md')],
        all_small_inputs_and_protected_files_unchanged=True, all20_parameter_map_identities_checked=True,
        new_LP_solves=0, new_QP_solves=0, new_parameter_vectors_constructed=0, new_GPU_calls=0,
        new_parameter_points=0, new_parameter_VJPs=0, new_updates=0, no_full_map_reread=True,
        automatic_later_batches=False, training_authorized=False, quality='LOCAL_REGRESSION_STOP', paper_files_edited=False))
    print(json.dumps(dict(status='PASS_E372_DELIVERY', binding=binding)), flush=True)


if __name__ == '__main__':
    main()
