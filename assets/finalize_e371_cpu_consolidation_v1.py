# -*- coding: utf-8 -*-
"""Deliver verified failure-derivative consolidation without changing the model."""
from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import analyze_e371_all_jerk_consolidation_v1 as p

SOURCE = 'assets/finalize_e371_cpu_consolidation_v1.py'


def main():
    p.c.framework_free()
    target = p.NS + '/execution_summary_20261018_v1.json'
    s = p.read(target)
    p.c.require(s['status'] == 'PASS_E371_CPU_ALL_JERK_AND_FAILED_DERIVATIVE_CONSOLIDATION', 'CPU consolidation passed')
    for row in s['input_snapshots']:
        p.c.verify(row)
    p.c.require(p.c.snapshot(p.SOURCE)['binding'] == s['source_binding'], 'Executed analysis source unchanged')
    for key in ('interaction_binding', 'support_review_binding', 'coverage_binding', 'protection_binding',
                'independent_CPU_review_binding', 'next_CPU_requirements_binding'):
        p.c.require(p.c.snapshot(s[key]['path'])['binding'] == s[key], 'Exact reviewed metadata binding')
    a = p.read(s['interaction_binding']['path'])
    support = p.read(s['support_review_binding']['path'])
    coverage = p.read(s['coverage_binding']['path'])
    protection = p.read(s['protection_binding']['path'])
    review = p.read(s['independent_CPU_review_binding']['path'])
    next_ = p.read(s['next_CPU_requirements_binding']['path'])
    protocol = p.read(p.PRE + 'protocol_v1.json')
    p.c.require(review['status'] == 'PASS_E371_DECIMAL378_ANGLES_756_NATIVE_SLOPES_28_CAP_SCALES'
                and review['actual_pair_angle_count'] == 378 and review['native_directional_slope_count'] == 756
                and review['cap_relative_gradient_norm_count'] == 28 and review['focus_relation_count'] == 27
                and review['passing_guard_relation_count'] == 54 and review['failed_pair_count'] == 325
                and review['pair_cosine_max_abs_difference'] < 1e-13 and review['native_slope_max_relative_difference'] < 1e-12
                and review['cap_relative_norm_max_relative_difference'] < 1e-12, 'Independent Decimal60 cosines/native slopes/scales passed')
    focus = a['all_jerk_against_other27']
    opposed_metrics = {'component_mse/gesture_pose/seam/right_fingers'} | {
        'component_mse/' + family + '/' + part + '/' + group
        for family, group in [('gesture_pose', 'right_arm'), ('face_reconstruction', 'mouth_jaw')]
        for part in ('seam', 'interior', 'full')}
    p.c.require(len(focus) == 27 and {r['other_metric'] for r in focus if r['cosine'] < 0} == opposed_metrics
                and all((r['cosine'] < 0) == (r['other_native_slope_along_negative_unit_all_jerk_gradient'] > 0) for r in focus)
                and not any(r['finite_step_guarantee'] for r in focus), '20 aligned and seven opposed local jerk relations retained')
    guards = a['passing_guard_relations']
    counts = {k: sum(r['cosine'] < 0 for r in guards if r['passing_metric'] == k) for k in p.PASSING}
    p.c.require(counts == {'component_mse/face_reconstruction/seam/mouth_jaw': 22, 'component_mse/gesture_velocity/seam/right_fingers': 6}
                and len(guards) == 54 and all(r['native_cap_margin'] > 0 and not r['finite_step_guarantee'] for r in guards), 'Both measured passing guards retained')
    p.c.require(a['failed_pair_count'] == 325 and a['failed_opposing_pair_count'] == 115
                and s['failed_opposing_pair_count'] == 115 and s['focus_opposing_count'] == 7,
                '115 opposing pairs do not establish combined-direction infeasibility')
    conflict = s['most_negative_measured_pair']
    p.c.require(conflict['first'] == 'component_mse/gesture_pose/seam/left_fingers'
                and conflict['second'] == 'component_mse/gesture_pose/interior/right_arm' and conflict['cosine'] < 0,
                'Strongest previously measured conflict preserved')
    p.c.require(len(support['checks']) == 8 and support['new_support_recoveries'] == 0
                and not support['left_finger_amplitude_derivative_available']
                and all(r['new_all_jerk_coefficient'] == 0 for r in support['checks'])
                and coverage['actual_metric_derivative_coverage'] == 28 and coverage['current_failed_with_derivatives'] == 26
                and coverage['current_passing_with_derivatives'] == 2 and coverage['unmeasured_failed'] == 0
                and coverage['unmeasured_passing'] == 145 and coverage['remaining_prepared_direct_scalar_requests'] == []
                and coverage['current_failed_metric_count'] == 26 and coverage['current_passed_metric_count'] == 147
                and not coverage['all173_quality_metrics_passed'], 'Failure derivatives complete; quality still147/173')
    failed = {r['metric'] for r in coverage['rows'] if not r['current_passed']}
    p.c.require({r['metric'] for r in protection['failed_metrics']} == failed and len(failed) == 26
                and len(protection['unmeasured_passing_metrics']) == 145
                and set(protection['measured_passing_metrics']) == p.PASSING
                and protection['scalar_metric_acceptance_count'] == 173 and protection['native_activity_interval_acceptance_count'] == 42
                and protection['lower_floor_acceptance_count'] == 1440 and protection['existential_upper_still_required']
                and protection['all147_currently_passing_metrics_remain_mandatory']
                and protection['other_original_lower_floors_remain_mandatory']
                and not protection['successful_full_gate_case_available'], 'All native finite acceptance and passing protections mandatory')
    p.c.require(next_['status'] == 'CPU_CORRECTION_PROPOSAL_CONTRACT_PREPARATION_ONLY_NO_SOLVE_OR_POINT'
                and not next_['new_correction_solve_authorized'] and not next_['new_parameter_point_authorized']
                and not next_['requires_automatic_all_passing_derivative_acquisition'], 'Next scope only a concrete CPU correction contract')
    for key in ('new_GPU_calls', 'new_network_calls', 'new_parameter_VJPs', 'new_parameter_vectors_constructed',
                'new_parameter_points', 'new_correction_solves', 'new_updates'):
        p.c.require(s[key] == 0, 'No new execution or parameter construction')
    plot = p.read(p.NS + '/plot_receipt_v1.json')
    p.c.require(plot['status'] == 'PASS_E371_STATIC_NATIVE_INTERACTION_FIGURE', 'Standalone figure rendered')
    for binding in plot['input_bindings'] + plot['artifact_bindings'] + [plot['source_binding']]:
        p.c.require(p.c.snapshot(binding['path'])['binding'] == binding, 'Exact standalone plot and inputs')
    for row in protocol['protected']:
        p.c.verify(row)
    notice = (f'> **2026-10-18 E371全部失败导数与保护要求CPU汇总完成**：20直接+8恢复覆盖28指标，26失败指标当前导数齐备，原采集清单无剩余请求；145通过指标仍缺导数且全部保留真实输出验收。'
              '全身内部jerk与20指标局部同向、7反向（右手姿态接缝、右臂姿态三项、嘴部三项）；26失败指标325对中115对反向，不能由两两冲突断定组合方向不可行。'
              f'最强既有左指接缝/右臂内部姿态冲突{conflict["cosine"]:.6f}保留。两已测通过门仍保护：嘴部接缝与22方向反向、速度接缝与6方向反向。'
              f'Decimal60独立378夹角/756原生斜率/28门限尺度、27重点/54通过门关系及八支持复核通过，CPU{s["CPU_seconds"]:.3f}秒。'
              '全部173原门、42活动区间、1440物理下界及既有其他下界/存在上界仍强制，每个实际点记录所有数值恶化；无全通过案例或有限步安全保证。'
              '下一步只在CPU准备一份具体修正提案契约，先固定约束与验收规则；本轮无权重/向量构造、求解、新点、全图重读、GPU、新回传、更新、训练或论文修改，质量仍147/173。'
              f'见[汇总与保护要求]({target})及[局部交互图]({p.NS}/native_interactions_v1.png)。')
    changes = {}
    for name in ('PROGRESS.md', 'PAPER_WORKBENCH.md', 'paper-workbench/tasks.md'):
        text = (ROOT / name).read_text('utf8')
        p.c.require('E371全部失败导数与保护要求CPU汇总完成' not in text, 'Unique E371 delivery')
        pos = 0 if name == 'PROGRESS.md' else text.index('\n') + 1
        local = notice.replace('](logs/', '](../logs/') if name.startswith('paper-workbench/') else notice
        add = '\n' + local + '\n\n'
        if name.endswith('tasks.md'):
            add += '- [x] P1 完成E371全部失败导数CPU汇总；378夹角/756斜率/28尺度独立复核，保留115失败指标反向对、145未测通过导数的真实保护及完整173/42/1440/上下界，无GPU/求解/模型变更。\n\n'
        changes[name] = text[:pos] + add + text[pos:]
    name = 'paper-workbench/experiments.md'
    text = (ROOT / name).read_text('utf8')
    p.c.require('| E-371 |' not in text, 'Unique E371 experiment')
    pos = text.index('| E-370 |')
    row = (f'| E-371 | 全部失败导数/全身jerk交互与保护CPU汇总 | 20直接+8恢复；378夹角/756斜率/28尺度独立复核 | '
           f'26失败均有导数；325失败对中115反向；jerk20同向/7反向 | [汇总及保护要求](../{target}) | '
           '145通过导数仍缺，原173/42/1440/上下界强制；下一仅CPU修正契约 | 无GPU/权重/向量/求解/新点/训练/论文修改，质量147/173 |\n')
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
    p.c.require('27 open / 356 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'], 'One CPU task delivered and no broken links')
    p.c.require(commands[1]['stdout'].splitlines()[1:] == ['  - missing chapter: 致谢', '  - task board contains 27 open tasks'], 'Only existing warnings')
    for row in s['input_snapshots'] + protocol['protected']:
        p.c.verify(row)
    p.c.require(p.c.snapshot(p.SOURCE)['binding'] == s['source_binding'], 'Executed source unchanged after delivery')
    binding = p.save('post_delivery_checks_v1.json', dict(
        status='PASS_E371_CPU_FAILURE_DERIVATIVE_CONSOLIDATION_DELIVERED', summary_binding=p.c.snapshot(target)['binding'],
        independent_CPU_review_binding=s['independent_CPU_review_binding'], protection_binding=s['protection_binding'],
        plot_receipt_binding=p.c.snapshot(p.NS + '/plot_receipt_v1.json')['binding'], plot_visually_inspected=True,
        finalizer_binding=p.c.snapshot(SOURCE)['binding'], workbench_commands=commands,
        operational_bindings=[p.c.snapshot(x)['binding'] for x in (*changes.keys(), 'paper-workbench/DASHBOARD.md')],
        all_small_inputs_and_protected_files_unchanged=True, new_GPU_calls=0, new_network_calls=0, new_parameter_VJPs=0,
        new_parameter_vectors_constructed=0, new_parameter_points=0, new_correction_solves=0, new_updates=0,
        no_full_map_reread=True, no_optimizer_weights_selected=True, automatic_later_batches=False,
        training_authorized=False, quality='LOCAL_REGRESSION_STOP', paper_files_edited=False))
    print(json.dumps(dict(status='PASS_E371_DELIVERY', binding=binding)), flush=True)


if __name__ == '__main__':
    main()
