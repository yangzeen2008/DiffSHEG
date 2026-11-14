# -*- coding: utf-8 -*-
"""Deliver velocity interactions and the two measured passing-guard obligations."""
from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import analyze_e369_right_velocity_interaction_v1 as p

SOURCE = 'assets/finalize_e369_cpu_analysis_v1.py'


def main():
    p.c.framework_free()
    target = p.NS + '/execution_summary_20261018_v1.json'
    s = p.read(target)
    p.c.require(s['status'] == 'PASS_E369_CPU_RIGHT_VELOCITY_NATIVE_INTERACTION_ANALYSIS', 'Analysis passed')
    for row in s['input_snapshots']:
        p.c.verify(row)
    p.c.require(p.c.snapshot(p.SOURCE)['binding'] == s['source_binding'], 'Executed source unchanged')
    for key in ('interaction_binding', 'support_review_binding', 'coverage_binding',
                'independent_CPU_review_binding', 'next_CPU_preparation_requirements_binding'):
        p.c.require(p.c.snapshot(s[key]['path'])['binding'] == s[key], 'Exact reviewed small output')
    review = p.read(s['independent_CPU_review_binding']['path'])
    interaction = p.read(s['interaction_binding']['path'])
    support = p.read(s['support_review_binding']['path'])
    coverage = p.read(s['coverage_binding']['path'])
    next_ = p.read(s['next_CPU_preparation_requirements_binding']['path'])
    protocol = p.read(p.PRE + 'protocol_v1.json')
    p.c.require(review['status'] == 'PASS_E369_DECIMAL351_ANGLES_702_NATIVE_SLOPES_27_CAP_SCALES'
                and review['actual_pair_angle_count'] == 351 and review['native_directional_slope_count'] == 702
                and review['cap_relative_gradient_norm_count'] == 27 and review['focus_relation_count'] == 72
                and review['passing_guard_relation_count'] == 52 and review['pair_cosine_max_abs_difference'] < 1e-13
                and review['native_slope_max_relative_difference'] < 1e-12
                and review['cap_relative_norm_max_relative_difference'] < 1e-12, 'Independent Decimal60 review passed')
    focus = interaction['right_velocity_against_other24']
    opposing = [r for r in focus if r['other_metric'].startswith('component_mse/face_reconstruction/')
                or r['other_metric'].endswith('/right_arm')]
    aligned = [r for r in focus if r not in opposing]
    p.c.require(len(focus) == 72 and len(opposing) == 18 and len(aligned) == 54
                and all(r['cosine'] < 0 and r['other_native_slope_along_negative_unit_velocity_gradient'] > 0 for r in opposing)
                and all(r['cosine'] > 0 and r['other_native_slope_along_negative_unit_velocity_gradient'] < 0 for r in aligned)
                and not any(r['finite_step_guarantee'] for r in focus), '54 alignments and18 mouth/right-arm oppositions retained')
    guard_relations = interaction['passing_guard_relations']
    guard_counts = {}
    for metric in ('component_mse/face_reconstruction/seam/mouth_jaw', p.VELOCITY[0]):
        relations = [r for r in guard_relations if r['passing_metric'] == metric]
        p.c.require(len(relations) == 26 and all(r['native_cap_margin'] > 0 and not r['finite_step_guarantee'] for r in relations)
                    and all((r['passing_native_slope_along_negative_unit_descent_gradient'] > 0) == (r['cosine'] < 0) for r in relations),
                    'Passing native margins recorded without converting to finite-step guarantees')
        guard_counts[metric] = sum(r['cosine'] < 0 for r in relations)
    p.c.require(guard_counts == {'component_mse/face_reconstruction/seam/mouth_jaw': 21, p.VELOCITY[0]: 6},
                'Passing mouth and velocity seam both have measured opposing directions')
    mutual = [r for r in guard_relations if {r['passing_metric'], r['descent_metric']} == set(guard_counts)]
    p.c.require(len(mutual) == 2 and all(r['cosine'] < 0 for r in mutual), 'Two currently passing guards locally oppose each other')
    by = {(r['velocity_metric'], r['other_metric']): r for r in focus}
    paired = {kind: [by[(p.VELOCITY[i], 'component_mse/gesture_' + kind + '/' + part + '/right_fingers')]['cosine']
                     for i, part in enumerate(('seam', 'interior', 'full'))] for kind in ('jerk', 'acceleration')}
    p.c.require(all(0 < value < 1 for values in paired.values() for value in values), 'Corresponding velocity/jerk/acceleration supports aligned but distinct')
    conflict = s['most_negative_measured_pair']
    p.c.require(conflict['first'] == 'component_mse/gesture_pose/seam/left_fingers'
                and conflict['second'] == 'component_mse/gesture_pose/interior/right_arm' and conflict['cosine'] < 0,
                'Strongest previous measured conflict preserved')
    p.c.require(len(support['checks']) == 8 and not support['left_finger_amplitude_derivative_available']
                and coverage['actual_metric_derivative_coverage'] == 27 and coverage['unmeasured_failed'] == 1
                and coverage['unmeasured_passing'] == 145 and coverage['remaining_prepared_direct_scalar_count'] == 1
                and coverage['missing_failed_metrics'] == ['component_mse/gesture_jerk/interior/all'], '27 covered metrics,146 derivative gaps')
    full = next(r for r in support['checks'] if r['metric'] == p.VELOCITY[2])
    p.c.require(full['terms'] == [dict(metric=p.VELOCITY[i], weight=w) for i, w in enumerate((3/59, 56/59))], 'Velocity full support retains own original weights')
    priority = next_['descriptive_priority']
    p.c.require(priority['direct_metrics'] == ['component_mse/gesture_jerk/interior/all'] and priority['additional_failed'] == 1
                and not next_['new_GPU_authorized'] and not next_['new_parameter_VJP_authorized'], 'Next scope: only last named failed derivative CPU preparation')
    for key in ('new_GPU_calls', 'new_network_calls', 'new_parameter_VJPs', 'new_parameter_vectors_constructed',
                'new_parameter_points', 'new_correction_solves', 'new_updates'):
        p.c.require(s[key] == 0, 'No new execution or parameter construction')
    for row in protocol['protected']:
        p.c.verify(row)
    support_cos = interaction['right_velocity_support_cosines']
    jerk_text = '/'.join(f'{x:.6f}' for x in paired['jerk'])
    acceleration_text = '/'.join(f'{x:.6f}' for x in paired['acceleration'])
    notice = (f'> **2026-10-18 E369右手指速度CPU交互分析完成**：速度接缝/内部/整段与对应jerk余弦{jerk_text}、与对应加速度{acceleration_text}；'
              '与手指姿态、双手jerk/加速度、全身姿态及右手0:10幅度误差共54关系局部同向，右臂姿态/嘴部重建18关系反向。'
              f'速度接缝/内部余弦{support_cos["seam_interior"]:.6f}，整段/内部{support_cos["full_interior"]:.6f}，保留独立接缝门和原3/59、56/59恢复。'
              '两项已有导数的通过指标也需保护：嘴部接缝与21个已测下降方向反向，速度接缝与6个反向，两者相互反向；这些计数不是新增质量失败，有限步变化仍须真实输出验收。'
              f'既有最强左指接缝/右臂内部姿态冲突{conflict["cosine"]:.6f}保留。'
              f'Decimal60独立351夹角/702原生斜率/27门限尺度、72重点关系/52通过门关系、八恢复及173原谓词通过，CPU{s["CPU_seconds"]:.3f}秒。'
              '当前27导数（25失败/2通过），仍缺全身内部jerk一项失败及145通过导数。下一步仅CPU准备全身内部jerk单项；'
              f'无GPU、全图重读、回传、权重/组合向量、求解、新点、更新、训练或论文修改，质量仍147/173。见[局部关系与通过指标保护]({target})。')
    changes = {}
    for name in ('PROGRESS.md', 'PAPER_WORKBENCH.md', 'paper-workbench/tasks.md'):
        text = (ROOT / name).read_text('utf8')
        p.c.require('E369右手指速度CPU交互分析完成' not in text, 'Unique E369 delivery')
        pos = 0 if name == 'PROGRESS.md' else text.index('\n') + 1
        local = notice.replace('](logs/', '](../logs/') if name.startswith('paper-workbench/') else notice
        add = '\n' + local + '\n\n'
        if name.endswith('tasks.md'):
            add += '- [x] P1 完成E369右手速度CPU交互分析；351夹角/702斜率/27尺度独立复核，保留18反向关系和两个通过指标保护，明确最后一项失败导数缺口，无GPU或模型变更。\n\n'
        changes[name] = text[:pos] + add + text[pos:]
    name = 'paper-workbench/experiments.md'
    text = (ROOT / name).read_text('utf8')
    p.c.require('| E-369 |' not in text, 'Unique E369 experiment')
    pos = text.index('| E-368 |')
    row = (f'| E-369 | 右手指速度与既测运动/通过门CPU交互 | 19直接+8恢复；351夹角/702斜率/27尺度独立复核 | '
           '54同向、嘴部/右臂18反向；两通过门相互反向；接缝内部0.474 | '
           f'[局部关系与通过门保护](../{target}) | 当前27导数，缺1失败/145通过；下一CPU准备全身内部jerk | 无GPU/权重/求解/新点/更新/训练/论文修改，质量147/173 |\n')
    changes[name] = text[:pos] + row + text[pos:]
    for name, text in changes.items():
        (ROOT / name).write_text(text, 'utf8')
    commands = []
    for action in ('update', 'check'):
        result = subprocess.run([str(ROOT / '.venv/Scripts/python.exe'), '-B', '-X', 'utf8',
                                 str(ROOT / 'paper-workbench/tools/workbench.py'), action],
                                cwd=ROOT, capture_output=True, text=True, encoding='utf8', timeout=60)
        commands.append(dict(action=action, returncode=result.returncode, stdout=result.stdout, stderr=result.stderr))
        p.c.require(result.returncode == 0, 'Workbench command passed')
        print(json.dumps(commands[-1], ensure_ascii=False), flush=True)
    p.c.require('27 open / 353 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],
                'One CPU task delivered and no broken links')
    p.c.require(commands[1]['stdout'].splitlines()[1:] == ['  - missing chapter: 致谢', '  - task board contains 27 open tasks'], 'Only existing warnings')
    for row in s['input_snapshots'] + protocol['protected']:
        p.c.verify(row)
    p.c.require(p.c.snapshot(p.SOURCE)['binding'] == s['source_binding'], 'Executed source unchanged after delivery')
    binding = p.save('post_delivery_checks_v1.json', dict(
        status='PASS_E369_CPU_RIGHT_VELOCITY_INTERACTION_DELIVERED', summary_binding=p.c.snapshot(target)['binding'],
        independent_CPU_review_binding=s['independent_CPU_review_binding'], finalizer_binding=p.c.snapshot(SOURCE)['binding'],
        workbench_commands=commands, operational_bindings=[p.c.snapshot(x)['binding'] for x in (*changes.keys(), 'paper-workbench/DASHBOARD.md')],
        all_small_inputs_and_protected_files_unchanged=True, new_GPU_calls=0, new_network_calls=0,
        new_parameter_VJPs=0, new_parameter_vectors_constructed=0, new_parameter_points=0, new_correction_solves=0,
        new_updates=0, no_full_map_reread=True, no_optimizer_weights_selected=True, automatic_later_batches=False,
        training_authorized=False, quality='LOCAL_REGRESSION_STOP', paper_files_edited=False))
    print(json.dumps(dict(status='PASS_E369_DELIVERY', binding=binding)), flush=True)


if __name__ == '__main__':
    main()
