# -*- coding: utf-8 -*-
"""Deliver the reviewed local interaction findings; preserve all original gates."""
from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import analyze_e367_left_acceleration_interaction_v1 as p

SOURCE = 'assets/finalize_e367_cpu_analysis_v1.py'


def main():
    p.c.framework_free()
    target = p.NS + '/execution_summary_20261018_v1.json'
    s = p.read(target)
    p.c.require(s['status'] == 'PASS_E367_CPU_LEFT_ACCELERATION_NATIVE_INTERACTION_ANALYSIS', 'Analysis passed')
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
    p.c.require(review['status'] == 'PASS_E367_DECIMAL276_ANGLES_552_NATIVE_SLOPES_24_CAP_SCALES'
                and review['actual_pair_angle_count'] == 276 and review['native_directional_slope_count'] == 552
                and review['cap_relative_gradient_norm_count'] == 24
                and review['pair_cosine_max_abs_difference'] < 1e-13
                and review['native_slope_max_relative_difference'] < 1e-12
                and review['cap_relative_norm_max_relative_difference'] < 1e-12, 'Independent Decimal60 review passed')
    focus = interaction['left_acceleration_against_other23']
    by_metric = {r['other_metric']: r for r in focus}
    opposing = [r for r in focus if r['other_metric'].startswith('component_mse/face_reconstruction/')
                or r['other_metric'].startswith('component_mse/gesture_pose/')
                and r['other_metric'].endswith(('/right_fingers', '/right_arm'))]
    aligned = [r for r in focus if r not in opposing]
    p.c.require(len(focus) == 23 and len(opposing) == 9 and len(aligned) == 14
                and all(r['cosine'] < 0 and r['other_native_slope_along_negative_unit_left_acceleration_gradient'] > 0 for r in opposing)
                and all(r['cosine'] > 0 and r['other_native_slope_along_negative_unit_left_acceleration_gradient'] < 0 for r in aligned)
                and not any(r['finite_step_guarantee'] for r in focus), '14 local alignments and9 oppositions explicitly retained')
    left_jerk = by_metric['component_mse/gesture_jerk/interior/left_fingers']['cosine']
    passing_mouth = by_metric['component_mse/face_reconstruction/seam/mouth_jaw']
    p.c.require(left_jerk > .99 and passing_mouth['other_current_passed']
                and passing_mouth in opposing, 'High left jerk alignment does not waive passing mouth protection')
    conflict = s['most_negative_measured_pair']
    p.c.require(conflict['first'] == 'component_mse/gesture_pose/seam/left_fingers'
                and conflict['second'] == 'component_mse/gesture_pose/interior/right_arm'
                and conflict['cosine'] < 0, 'Existing strongest measured opposition preserved')
    p.c.require(len(support['checks']) == 7 and support['new_support_recoveries'] == 0
                and not support['left_finger_amplitude_derivative_available']
                and all(r['left_acceleration_coefficient'] == 0 for r in support['checks'])
                and coverage['actual_metric_derivative_coverage'] == 24
                and coverage['unmeasured_failed'] == 3 and coverage['unmeasured_passing'] == 146
                and coverage['remaining_prepared_direct_scalar_count'] == 3, '24 derivatives and149 derivative gaps, seven prior identities')
    priority = next_['descriptive_priority']
    p.c.require(priority['direct_metrics'] == ['component_mse/gesture_velocity/seam/right_fingers',
                                              'component_mse/gesture_velocity/interior/right_fingers']
                and priority['additional_failed'] == 2 and not next_['new_GPU_authorized']
                and not next_['new_parameter_VJP_authorized'], 'Next priority is CPU preparation only, right velocity pair')
    for key in ('new_GPU_calls', 'new_network_calls', 'new_parameter_VJPs', 'new_parameter_vectors_constructed',
                'new_parameter_points', 'new_correction_solves', 'new_updates'):
        p.c.require(s[key] == 0, 'No extra execution or parameter construction')
    for row in protocol['protected']:
        p.c.verify(row)

    notice = (f'> **2026-10-18 E367左手指内部加速度CPU交互分析完成**：与左手内部jerk局部余弦{left_jerk:.6f}，'
              '与左指姿态、全身姿态、右手jerk/加速度及右手0:10幅度误差共14关系同向；'
              '与右指姿态、右臂姿态、嘴部重建共9关系反向，包含目前通过的嘴部接缝。'
              '降低左手加速度的单指标方向会在一阶意义上增加这些反向指标，不能当作共同修正。'
              f'既有最强左指接缝姿态/右臂内部姿态冲突{conflict["cosine"]:.6f}保持。'
              f'Decimal60独立276夹角/552原生斜率/24门限尺度、七恢复及173原谓词复核通过，CPU{s["CPU_seconds"]:.3f}秒。'
              '导数覆盖仍24项（23失败/1通过），仍缺全身内部jerk、右指内部及整段速度3项失败导数，以及146项通过导数；'
              '剩余3预备回传包含通过中的右指速度接缝，其与内部可按原支持权重条件恢复整段。'
              f'下一CPU准备按剩余原门超限优先右指速度接缝/内部两项（族最大超限{priority["max_cap_relative_excess"]*100:.3f}%），'
              '不是最小采集数或最优求解证明。无全图重读、GPU、新回传、组合向量/权重、求解、新点、更新、训练或论文修改；'
              f'无左手幅度导数及有限步保证，质量仍147/173。见[局部交互与剩余导数缺口]({target})。')
    changes = {}
    for name in ('PROGRESS.md', 'PAPER_WORKBENCH.md', 'paper-workbench/tasks.md'):
        text = (ROOT / name).read_text('utf8')
        p.c.require('E367左手指内部加速度CPU交互分析完成' not in text, 'Unique E367 delivery')
        pos = 0 if name == 'PROGRESS.md' else text.index('\n') + 1
        local = notice.replace('](logs/', '](../logs/') if name.startswith('paper-workbench/') else notice
        add = '\n' + local + '\n\n'
        if name.endswith('tasks.md'):
            add += '- [x] P1 完成E367左手加速度CPU交互分析；276夹角/552斜率/24尺度独立复核通过，保留9项反向关系和通过嘴部门，明确3失败导数缺口，无GPU或模型变更。\n\n'
        changes[name] = text[:pos] + add + text[pos:]
    name = 'paper-workbench/experiments.md'
    text = (ROOT / name).read_text('utf8')
    p.c.require('| E-367 |' not in text, 'Unique E367 experiment')
    pos = text.index('| E-366 |')
    row = (f'| E-367 | 左手指内部加速度CPU交互 | 17直接+7恢复；276夹角/552斜率/24尺度独立复核 | '
           f'与左手jerk余弦{left_jerk:.6f}；14同向、右指/右臂/嘴部9反向 | '
           f'[局部关系与剩余缺口](../{target}) | 当前24导数；缺3失败/146通过；下一CPU准备右指速度两项 | '
           '无GPU/权重/新点/求解/更新/训练/论文修改，质量147/173 |\n')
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
    p.c.require('27 open / 350 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],
                'One CPU task delivered and no broken links')
    p.c.require(commands[1]['stdout'].splitlines()[1:] == ['  - missing chapter: 致谢', '  - task board contains 27 open tasks'],
                'Only existing workbench warnings')
    for row in s['input_snapshots'] + protocol['protected']:
        p.c.verify(row)
    p.c.require(p.c.snapshot(p.SOURCE)['binding'] == s['source_binding'], 'Executed source unchanged after delivery')
    binding = p.save('post_delivery_checks_v1.json', dict(
        status='PASS_E367_CPU_LEFT_ACCELERATION_INTERACTION_DELIVERED', summary_binding=p.c.snapshot(target)['binding'],
        independent_CPU_review_binding=s['independent_CPU_review_binding'], finalizer_binding=p.c.snapshot(SOURCE)['binding'],
        workbench_commands=commands, operational_bindings=[p.c.snapshot(x)['binding'] for x in (*changes.keys(), 'paper-workbench/DASHBOARD.md')],
        all_small_inputs_and_protected_files_unchanged=True, new_GPU_calls=0, new_network_calls=0,
        new_parameter_VJPs=0, new_parameter_vectors_constructed=0, new_parameter_points=0,
        new_correction_solves=0, new_updates=0, no_full_map_reread=True, no_optimizer_weights_selected=True,
        automatic_later_batches=False, training_authorized=False, quality='LOCAL_REGRESSION_STOP', paper_files_edited=False))
    print(json.dumps(dict(status='PASS_E367_DELIVERY', binding=binding)), flush=True)


if __name__ == '__main__':
    main()
