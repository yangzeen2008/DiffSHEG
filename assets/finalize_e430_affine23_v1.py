# coding: utf-8
"""Independently inspect serialized23 arrays and every retained original bound."""
from pathlib import Path
from fractions import Fraction as F
import collections
import json
import subprocess
import sys
import time

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import consolidate_e430_affine23_v1 as p
from assets.finalize_e400_composite_output_v1 import arrays
c = p.c
SOURCE = 'assets/finalize_e430_affine23_v1.py'


def main():
    c.framework_free()
    began = time.monotonic()
    plan, review, outcome = p.load('CPU_plan_v1.json'), p.load('CPU_review_v1.json'), p.load('CPU_outcome_v1.json')
    c.require(review['status'] == 'PASS_E430_COMPLETE23_MODEL_NO_SOLVE'
              and outcome['status'] == 'PASS_E430_CPU_RESOURCES_CLOSED' and not outcome['errors']
              and review['CPU_seconds'] < 90 and outcome['parent_seconds'] < 110
              and review['CPU_peak_RSS_bytes'] < 2 << 30, 'Actual bounded CPU model completed')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):
        c.verify(row)
    c.require(review['parameter_map_opens'] == 0 and review['parameter_map_open_attempts'] == [], 'No parameter-map open attempted')
    for key in ('model_binding', 'arrays_binding', 'certificate_replay_binding', 'subset_binding', 'next_CPU_scope_binding'):
        bound = review[key]
        c.require(c.snapshot(bound['path'])['binding'] == bound, 'Saved artifact SHA: '+key)
    get = lambda key: p.read(plan['inputs'][key]['binding']['path'])
    model, old_model, registry, report = p.read(review['model_binding']['path']), get('old_model'), get('registry'), get('report')
    data, old = arrays(review['arrays_binding']['path']), arrays(plan['inputs']['old_arrays']['binding']['path'])
    shapes = {key: list(value[0]) for key, value in data.items()}
    c.require(shapes == dict(native_plus=[173,23], native_minus=[173,23], primitive_base=[5985],
        primitive_response=[5985,23], conjunctive_matrix=[11970,23], conjunctive_rhs=[11970],
        original20_unit_parameter_Gram=[20,20]), 'All actual23 serialized dimensions; no invented23 Gram')
    c.require(model['direction_order'][:22] == old_model['direction_order']
              and len(model['direction_order']) == 23, 'Old22 direction order exact')
    for key, value in old_model.items():
        if key not in ('status', 'direction_order'):
            c.require(model[key] == value, 'Entire original model component preserved: '+key)
    for key in ('primitive_base', 'conjunctive_rhs', 'original20_unit_parameter_Gram'):
        c.require(data[key][1].tobytes() == old[key][1].tobytes(), 'Original base/RHS/only20 Gram bytes exact')
    for key in ('native_plus', 'native_minus', 'primitive_response', 'conjunctive_matrix'):
        current, original = data[key][1], old[key][1]
        for i in range(data[key][0][0]):
            c.require(current[i*23:i*23+22].tobytes() == original[i*22:(i+1)*22].tobytes(),
                      'Every old22 coefficient bit, including signed zero')
    native = {x['metric']: x for x in report['native_rows']}
    transitions = {(x['frame_to'],x['joint_index']): x for x in report['peak_transitions']}
    face = {(x['frame'],x['channel_index']): x for x in report['raw_face_coordinates']}
    A, C, families = data['primitive_response'][1], data['conjunctive_matrix'][1], collections.Counter()
    for row in model['primitive_rows']:
        i, family, key, lineage = row['index'], row['family'], row['key'], row['lineage']
        families[family] += 1
        if family == 'MSE':
            base, slope = native[key]['original_native_value'], native[key]['plus_unit_direction_derivative']
        elif family == 'amplitude_energy':
            item = report['amplitude_energy_primitives'][key]
            base, slope = item['value'], item['slope']
        elif family == 'transition_energy':
            item = transitions[(lineage['frame_to'],lineage['joint_index'])]
            base, slope = item['energy'], item['energy_plus_derivative']
        else:
            c.require(family == 'raw_face', 'Original four physical primitive families')
            item = face[(lineage['frame'],lineage['channel_index'])]
            base, slope = item['value'], item['raw_coordinate_plus_derivative']
        c.require(base == row['base'] == data['primitive_base'][1][i]
                  and A[i*23+22].hex() == float(slope).hex(), 'Every new actual primitive selected independently')
        for j in range(23):
            c.require(C[(2*i)*23+j].hex() == A[i*23+j].hex()
                      and C[(2*i+1)*23+j].hex() == (-A[i*23+j]).hex(), 'All23 upper/lower signs and bits')
    c.require(dict(families) == dict(MSE=96, amplitude_energy=56, transition_energy=2773, raw_face=3060),
              'Every original primitive family complete')
    for i, metric in enumerate(registry['metric_order']):
        for label in ('plus', 'minus'):
            for j in range(23):
                c.require(data['native_'+label][1][i*23+j].hex()
                          == float(registry[label+'_response_rows'][i][j]).hex(), 'All173 actual signed23 responses')
            c.require(data['native_'+label][1][i*23+22].hex()
                      == float(native[metric][label+'_unit_direction_derivative']).hex(), 'New native response matches report')
    contract = get('contract')
    c.require(model['native173_original_direct_guards'] == contract['native_guard_rows']
              and model['canonical42_original_direct_guards'] == contract['canonical42_direct_native_predicates'],
              'Original173 and42 direct guards exact')
    face_index = {(x['lineage']['frame'],x['lineage']['channel_index']): x['index']
                  for x in model['primitive_rows'] if x['family'] == 'raw_face'}
    for row, guard in zip(model['original1440_floor_links'], contract['original1440_other_face_floor_records']):
        c.require(row['original_floor'] == guard and row['primitive_index']
                  == face_index[(guard['frame'],guard['channel_index'])], 'All1440 original floor links')
    for row, guard in zip(model['existential_obligations'], contract['existential_range_obligations']):
        c.require(row['operator'] == guard['operator'] and row['metric'] == guard['metric']
                  and row['candidate_primitive_indices'] == [face_index[(frame,ch)] for frame in range(60) for ch in guard['indices']]
                  and not row['future_witness_selected'], 'All original OR alternatives and no witness selection')
    c.require(len(model['original1440_floor_links']) == 1440 and len(model['existential_obligations']) == 7
              and sum(len(x['candidate_primitive_indices']) for x in model['existential_obligations']) == 13680,
              'All floors, OR groups and13680 alternatives')
    certificate, projection, replay = get('certificate'), get('projection'), p.read(review['certificate_replay_binding']['path'])
    unpack = lambda value: F(int(value['numerator']), int(value['denominator']))
    exact, rhs = [F(0) for _ in range(23)], F(0)
    c.require(len(certificate['multipliers']) == len(certificate['original_side_indices']) == 23,
              'Same actual current23-term certificate')
    for raw, side in zip(certificate['multipliers'], certificate['original_side_indices']):
        y = unpack(raw)
        c.require(y >= 0 and 0 <= side < 11970, 'Original exact nonnegative weight and side')
        for j in range(23):
            exact[j] += y*F(C[side*23+j])
        rhs += y*F(model['conjunctive_rhs_exact'][side])
    c.require(all(x == 0 for x in exact[:22]) and [unpack(x) for x in replay['exact_projected_columns']] == exact
              and exact[22] == unpack(projection['exact_certificate_new_entry']) != 0
              and rhs == unpack(certificate['weighted_original_RHS_exact']) == unpack(replay['weighted_original_RHS']) < 0,
              'Independent fixed-certificate replay on actual serialized23 side matrix')
    subset, old_subset = p.read(review['subset_binding']['path']), get('old_subset')
    for key in ('retained_side_indices', 'removed_intrinsic_tangent_plane_sides'):
        c.require(subset[key] == old_subset[key], 'No new screen-side exclusion')
    c.require(len(subset['retained_side_indices']) == 9086
              and len(subset['removed_intrinsic_tangent_plane_sides']) == 2884,
              'Same diagnostic classification; complete model retains11970 sides')
    clean = outcome['owned_cleanup']
    handle = clean['popen_close']
    c.require(clean['job_empty'] and clean['job_close']['closed'] and not clean['failure_facts']
              and handle['physical_handle_closed'] and handle['primary_failure'] is None
              and not handle['secondary_failures'], 'Actual original CPU Job and physical handle closed')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    original = handle['original_process']
    exited = not_live(dict(pid=original['pid'],native_birth_100ns=original['native_create_time_100ns']))
    independent = p.save('independent_serialized23_review_v1.json', dict(
        status='PASS_E430_SERIALIZED23_ALL_ORIGINAL_CONSTRAINTS_PRESERVED',
        source_binding=c.snapshot(SOURCE)['binding'], original_process_exit=exited,
        serialized_shapes=shapes, family_counts=dict(families), original22_coefficient_bits_preserved=True,
        all23_side_signs_checked=True, original_bounds_RHS_and_guards_unchanged=True,
        original1440_floor_links_retained=True, OR_groups=7, OR_alternatives=13680,
        current_certificate_original22_exact_zero=True, current_certificate_new_entry=float(exact[22]),
        same9086_screen_indices_no_new_exclusion=True, full11970_sides_retained=True,
        new_solves=0, new_GPU_calls=0, new_AD_calls=0, CPU_seconds=time.monotonic()-began))
    title = 'E430完整23方向约束模型与独立序列化复核完成'
    body = '\n'.join(['# E430 完整23方向约束模型', '',
        '已将新真实方向整合为173×23正反原生响应、5985×23原子响应和11970×23上下界系数。96项MSE、56项幅度能量、2773项过渡能量及3060个面部坐标完整。', '',
        '独立读取实际写出的NPZ数组检查：旧22列全部Float64位保持，包括带符号的零；原基值、RHS数组和全部精确边界字符串未变。原模型每个组件原样保留，1440下限链接、7组OR及13680个候选均保持，未选择见证或修正系数。仅保留历史20方向Gram，没有虚构23方向Gram。', '',
        f'对新11970×23上下界矩阵独立用固定23项精确乘子重放：原22列仍精确为零，新列为{float(exact[22]):.15g}，与真实保护报告一致。这份旧证书失效，扩展约束可行性仍未评估；没有修正点、训练或质量改善结论。', '',
        f'CPU计算{review["CPU_seconds"]:.3f}秒，父流程{outcome["parent_seconds"]:.3f}秒，原进程/Job/物理句柄关闭。参数图打开由审计钩子禁止；无大参数读取、GPU、网络、AD、求解、参数点、更新或训练。质量仍147/173，论文正文未修改。', '',
        '下一步是仅CPU准备并评估与原方案相同的9086侧诊断筛查，变量扩展为23，不新增排除项；完整模型保留全部11970侧和OR义务。未来最多两次25秒LP、90秒CPU，浮点不可行须精确证书，支持上限24；筛查可行不代表完整平方模型或实际非线性系统可行。本轮没有启动任何求解。', ''])
    with (p.OUT/'result_summary_zh.md').open('x', encoding='utf8') as handle:
        handle.write(body)
    summary = p.save('execution_summary_20261018_v1.json', dict(
        status='PASS_E430_COMPLETE_AFFINE23_MODEL_NO_SOLVE',
        CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],
        CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],
        independent_review_binding=independent, model_binding=review['model_binding'],
        arrays_binding=review['arrays_binding'], certificate_replay_binding=review['certificate_replay_binding'],
        subset_binding=review['subset_binding'], next_CPU_scope_binding=review['next_CPU_scope_binding'],
        native_shape=[173,23], primitive_shape=[5985,23], side_shape=[11970,23],
        CPU_seconds=review['CPU_seconds'], parent_seconds=outcome['parent_seconds'],
        original_resources_closed=True, original22_coefficient_bits_preserved=True,
        all_original_bounds_RHS_guards_floors_ORs_retained=True,
        current_fixed_certificate_new_entry=float(exact[22]), feasibility_status='NOT_ASSESSED',
        original_quality='147/173', new_solves=0, new_GPU_calls=0, new_network_calls=0,
        new_AD_calls=0, new_parameter_points=0, new_updates=0, training_authorized=False,
        paper_files_edited=False))
    notice = (
        f'> **2026-10-18 {title}**：173×23原生/5985×23原子/11970×23上下界完整，'
        '旧22列系数逐位、原基值/RHS/全部界值/173及42守卫/1440下限/7 OR及13680候选保持。'
        f'新序列化矩阵精确重放固定23项证书：原22列零、新列{float(exact[22]):.10g}，'
        '与真实报告一致；可行性仍未评估。'
        f'CPU{review["CPU_seconds"]:.3f}秒、资源闭，无参数大图打开/GPU/网络/AD/求解/点/训练/正文修改，'
        '质量147/173。下一仅CPU同一9086侧筛查扩至23变量，未自动求解。'
        f'见[完整23方向模型与独立复核]({summary["path"]})。')
    changed = []
    for name in ('PROGRESS.md', 'PAPER_WORKBENCH.md', 'paper-workbench/tasks.md'):
        path = ROOT/name
        original = path.read_text('utf8')
        c.require(title not in original, 'Unique E430 delivery')
        pos = 0 if name == 'PROGRESS.md' else original.index('\n')+1
        local = notice.replace('](logs/', '](../logs/') if name.startswith('paper-workbench/') else notice
        addition = '\n'+local+'\n\n'
        if name.endswith('tasks.md'):
            addition += '- [x] P1 完成E430完整23方向仿射模型及独立序列化审核，旧22列与全部原约束保持，固定证书新列重放一致；无GPU/求解/点/训练。\n\n'
        path.write_text(original[:pos]+addition+original[pos:], 'utf8')
        changed.append(name)
    path = ROOT/'paper-workbench/experiments.md'
    original = path.read_text('utf8')
    c.require('| E-430 |' not in original, 'Unique E430 ledger')
    pos = original.index('| E-429 |')
    row = (
        '| E-430 | 完整23方向仿射模型整合 | 173×23/5985×23/11970×23，旧22位及原约束保持 | '
        f'CPU{review["CPU_seconds"]:.3f}秒、资源闭，固定旧证书新列非零一致 | '
        f'[完整模型与独立序列化复核](../{summary["path"]}) | 可行性未评估，质量147/173 | '
        '下一同一9086侧诊断筛查23变量，CPU准备后最多2 LP，本轮未求解 |\n')
    path.write_text(original[:pos]+row+original[pos:], 'utf8')
    changed.append('paper-workbench/experiments.md')
    commands = []
    for action in ('update', 'check'):
        result = subprocess.run([str(ROOT/'.venv/Scripts/python.exe'), '-B', '-X', 'utf8',
            str(ROOT/'paper-workbench/tools/workbench.py'), action], cwd=ROOT,
            capture_output=True, text=True, encoding='utf8', timeout=60)
        c.require(result.returncode == 0, 'Workbench refresh/check')
        commands.append(dict(action=action, returncode=result.returncode, stdout=result.stdout, stderr=result.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'], 'No broken workbench links')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):
        c.verify(row)
    p.save('post_delivery_checks_v1.json', dict(status='PASS_E430_COMPLETE23_MODEL_DELIVERED_NO_SOLVE',
        summary_binding=summary, workbench_commands=commands,
        operational_bindings=[c.snapshot(x)['binding'] for x in (*changed, 'paper-workbench/DASHBOARD.md')],
        original_sources_and_manuscripts_unchanged=True, no_follow_on_solve_GPU_point_or_training=True))
    print(json.dumps(dict(status='PASS_E430_COMPLETE23_MODEL_DELIVERED', summary=summary,
                          CPU_seconds=review['CPU_seconds'])), flush=True)


if __name__ == '__main__':
    main()
