# coding: utf-8
"""Independent rational and actual-report check of the observed22-column conflict."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D, localcontext
import collections
import json
import math
import subprocess
import sys
import time

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import assess_e422_screen22_r2_v1 as p
from assets.finalize_e400_composite_output_v1 import arrays
c = p.c
SOURCE = 'assets/finalize_e422_screen22_v1.py'


def pack(value):
    return dict(numerator=str(value.numerator), denominator=str(value.denominator))


def unpack(value):
    return F(int(value['numerator']), int(value['denominator']))


def exited_original(clean):
    handle = clean['popen_close']
    c.require(clean['job_empty'] and clean['job_close']['closed'] and not clean['failure_facts']
              and handle['physical_handle_closed'] and handle['primary_failure'] is None
              and not handle['secondary_failures'], 'Original CPU Job and physical handle closed')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    original = handle['original_process']
    return not_live(dict(pid=original['pid'], native_birth_100ns=original['native_create_time_100ns']))


def main():
    c.framework_free()
    began = time.monotonic()
    plan, review, outcome = p.load('CPU_plan_v1.json'), p.load('CPU_review_v1.json'), p.load('CPU_outcome_v1.json')
    c.require(outcome['status'] == 'PASS_E422_CPU_SCREEN_AND_RESOURCES_CLOSED' and not outcome['errors']
              and review['status'] == 'PASS_E422_BOUNDED_RELAXED_SCREEN_COMPLETED'
              and review['classification'] == 'EXACT_RETAINED_AFFINE_SCREEN_INFEASIBLE'
              and review['actual_LP_calls'] == 2 and review['CPU_seconds'] < 90
              and outcome['parent_seconds'] < 110 and review['CPU_peak_RSS_bytes'] < 2 << 30,
              'Exactly two actual CPU LPs and complete original bounded process')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):
        c.verify(row)
    get = lambda key: p.read(plan['inputs'][key]['binding']['path'])
    model, subset, old_certificate = get('model'), get('subset'), get('old_certificate')
    bound = review['certificate_binding']
    c.require(c.snapshot(bound['path'])['binding'] == bound, 'Actual durable certificate SHA')
    certificate = p.read(bound['path'])
    kept = subset['retained_side_indices']
    intrinsic = {2*row['index']+1 for row in model['primitive_rows']
                 if row['family'] in ('MSE','amplitude_energy','transition_energy') and D(row['lower_exact']) == 0}
    c.require(len(model['direction_order']) == 22 and len(model['primitive_rows']) == 5985
              and len(model['conjunctive_rhs_exact']) == 11970 and len(intrinsic) == 2884
              and len(kept) == 9086 and kept == sorted(set(range(11970))-intrinsic),
              'Same complete22 model and uniformly classified9086 screen, no new exclusions')
    primary, dual = p.load('LP_1_result_v1.json'), p.load('LP_2_result_v1.json')
    c.require(primary['status'] == 2 and dual['status'] == 0 and dual['objective'] < 0
              and len(dual['x']) == 9086
              and certificate['support'] == [i for i,value in enumerate(dual['x']) if value > 0]
              and certificate['original_side_indices'] == [kept[i] for i in certificate['support']],
              'One primary and one dual, original returned positive support without pruning/search')
    sides, weights = certificate['original_side_indices'], [unpack(x) for x in certificate['multipliers']]
    c.require(len(sides) == len(weights) == 23 and len(set(sides)) == 23
              and all(y > 0 for y in weights) and sum(weights) == 1 and not intrinsic.intersection(sides),
              'Actual normalized positive23-side certificate, no removed intrinsic lower plane')
    data = arrays(plan['inputs']['arrays']['binding']['path'])
    C = data['conjunctive_matrix'][1]
    c.require(data['conjunctive_matrix'][0] == (11970,22)
              and data['primitive_response'][0] == (5985,22), 'Actual serialized22 dimensions')
    normals = [sum((y*F(C[side*22+j]) for side,y in zip(sides,weights)),F(0)) for j in range(22)]
    c.require(all(value == 0 for value in normals), 'Independent exact cancellation in all22 columns')
    native = {row['metric']:row for row in model['native173_original_direct_guards']}
    targets = {row['metric']:row for row in model['retained_two_local_targets']}
    rows, restored = [], []
    families, roles = collections.Counter(), collections.Counter()
    rhs, restored_rhs = F(0), F(0)
    with localcontext() as context:
        context.prec = 240
        for side,y in zip(sides,weights):
            row = model['primitive_rows'][side//2]
            family, lineage = row['family'], row['lineage']
            guard = native.get(lineage.get('native'))
            families[family] += 1
            if family == 'amplitude_energy':
                lower = max(D(0),D(guard['exact_real_lower_amplitude']))**2
                upper = D(guard['exact_real_upper_amplitude'])**2
            elif family == 'MSE':
                lower = D(0)
                upper = D.from_float(min(guard['proposal_required_native_upper'],
                    targets.get(guard['metric'],{}).get('local_prediction_upper',math.inf)))
            elif family == 'transition_energy':
                lower, upper = D(0), D.from_float(lineage['effective_native_angle_cap'])**2
            else:
                c.require(family == 'raw_face', 'Original four physical families only')
                lower, upper = D.from_float(lineage['effective_raw_lower']), D.from_float(lineage['effective_raw_upper'])
            c.require(lower == D(row['lower_exact']) and upper == D(row['upper_exact']),
                      'Selected original physical bounds reconstructed independently')
            original_rhs = upper-D.from_float(row['base']) if side%2 == 0 else D.from_float(row['base'])-lower
            c.require(original_rhs == D(model['conjunctive_rhs_exact'][side]), 'Original exact RHS and sign')
            if side%2 and family != 'raw_face':
                c.require(family == 'amplitude_energy' and lower > 0, 'Only genuine positive energy lower gates selected')
            term_rhs = F(model['conjunctive_rhs_exact'][side])
            rhs += y*term_rhs
            restored_rhs += y*term_rhs
            if guard is not None and side%2 == 0 and guard['metric'] in targets:
                target = targets[guard['metric']]
                c.require(target['actual_scientific_cap'] == guard['original_native_cap'], 'Same original scientific cap')
                delta = F(target['actual_scientific_cap'])-F(row['upper_exact'])
                c.require(delta >= 0, 'Fixed-weight original cap control never tightens a bound')
                restored_rhs += y*delta
                restored.append(dict(original_side_index=side, metric=guard['metric'], weighted_RHS_change_exact=pack(y*delta)))
            role = ('raw_face_floor_or_range_guard' if family == 'raw_face' else
                    'expanded_transition_guard' if guard is None else
                    'passing_native_guard' if guard['currently_passed'] else 'failed_native_target')
            roles[role] += 1
            rows.append(dict(original_side_index=side, primitive_index=side//2, key=row['key'], family=family,
                side='upper' if side%2 == 0 else 'lower', base=row['base'],
                bound_exact=str(upper if side%2 == 0 else lower), RHS_exact=str(original_rhs),
                multiplier=pack(y), role=role, lineage=lineage,
                native_metric=None if guard is None else guard['metric'],
                contains_retained_stronger_target=guard is not None and guard['metric'] in targets,
                not_a_minimality_or_unique_cause_claim=True))
    c.require(rhs == unpack(certificate['weighted_original_RHS_exact']) < 0
              and certificate['all22_weighted_normals_exactly_zero'] and restored_rhs < 0,
              'Exact normalized negative RHS; original-cap fixed-weight control remains negative')
    registry_binding = model['admitted22_registry_binding']
    c.require(c.snapshot(registry_binding['path'])['binding'] == registry_binding, 'Actual22 registry SHA')
    registry = p.read(registry_binding['path'])
    c.require(len(registry['original_column_reports']) == 22, 'All22 actual source reports retained')
    checked = 0
    for j,entry in enumerate(registry['original_column_reports']):
        c.require(c.snapshot(entry['binding']['path'])['binding'] == entry['binding'], 'Actual original direction report SHA')
        report = p.read(entry['binding']['path'])
        nr = {x['metric']:x for x in report['native_rows']}
        tr = {(x['frame_to'],x['joint_index']):x for x in report['peak_transitions']}
        face = {(x['frame'],x['channel_index']):x for x in report['raw_face_coordinates']}
        for row in rows:
            family, lineage = row['family'], row['lineage']
            if family == 'MSE':
                slope = nr[row['key']]['plus_unit_direction_derivative']
            elif family == 'amplitude_energy':
                slope = report['amplitude_energy_primitives'][row['key']]['slope']
            elif family == 'transition_energy':
                slope = tr[(lineage['frame_to'],lineage['joint_index'])]['energy_plus_derivative']
            else:
                slope = face[(lineage['frame'],lineage['channel_index'])]['raw_coordinate_plus_derivative']
            if row['side'] == 'lower':
                slope = -slope
            c.require(float(slope).hex() == C[row['original_side_index']*22+j].hex(),
                      'Every selected actual report slope matches serialized matrix Float64 bits')
            checked += 1
    c.require(checked == 506, 'All23 selected physical sides across22 actual direction reports')
    for key,subset_key in [('native173_original_direct_guards','all_original_native173_guards'),
                          ('canonical42_original_direct_guards','all_original42_guards'),
                          ('original1440_floor_links','original1440_floor_links'),
                          ('existential_obligations','original7_existential_obligations'),
                          ('retained_two_local_targets','original_two_stronger_local_targets')]:
        c.require(model[key] == subset[subset_key], 'Every original guard/floor/upper/OR/target retained')
    c.require(len(model['original1440_floor_links']) == 1440 and len(model['existential_obligations']) == 7
              and sum(len(x['candidate_primitive_indices']) for x in model['existential_obligations']) == 13680
              and review['OR_evaluation'] == 'NO_FEASIBLE_CONJUNCTIVE_SCREEN_POINT_TO_CHECK_OR_GROUPS',
              'OR alternatives preserved; no false point-based OR claim when conjunction infeasible')
    exits = [exited_original(outcome['owned_cleanup']), exited_original(p.load('preflight_process_v1.json')['owned_cleanup'])]
    original_failure = 'logs/e422_retained_screen22_20261018'
    c.require(not (ROOT/original_failure/'CPU_consumed_v1.json').exists()
              and not (ROOT/original_failure/'LP_1_started_v1.json').exists(),
              'Original field-adaptation preflight failed before any LP')
    old_plan = p.read(original_failure+'/CPU_plan_v1.json')
    for row in old_plan['sources']+old_plan['protected']:
        c.verify(row)
    exits.append(exited_original(p.read(original_failure+'/preflight_process_v1.json')['owned_cleanup']))
    face_rows = [row for row in rows if row['family'] == 'raw_face']
    independent = p.save('independent_exact22_screen_conflict_v1.json', dict(
        status='PASS_E422_EXACT22_SCREEN_CONFLICT_INDEPENDENTLY_VERIFIED',
        finalizer_binding=c.snapshot(SOURCE)['binding'], original_process_exits=exits,
        all22_weighted_normals_exactly_zero=True, strictly_positive_normalized_multipliers=len(weights),
        weighted_original_RHS_exact=pack(rhs), weighted_original_RHS_float=float(rhs),
        conflict_rows=rows, primitive_family_counts=dict(families), native_roles=dict(roles),
        actual_original_report_slopes_rechecked=checked, original_bounds_and_RHS_reconstructed=True,
        no_removed_intrinsic_zero_lower_side_used=True,
        current23_certificate_shared_original_sides=sorted(set(sides)&set(old_certificate['original_side_indices'])),
        fixed_weight_original_scientific_cap_control=dict(restored_rows=restored,
            weighted_RHS_exact=pack(restored_rhs), weighted_RHS_float=float(restored_rhs),
            still_strictly_negative=True, actual_model_and_caps_unchanged=True, new_LP_calls=0),
        raw_face_protection_rows=face_rows, raw_face_involvement_not_a_necessity_or_unique_cause_claim=True,
        certificate_not_claimed_minimal=True, original_preflight_failure_preserved_no_LP=True,
        no_nonlinear_or_full_squared_infeasibility_or_quality_claim=True,
        verification_seconds=time.monotonic()-began))
    future = p.save('next_CPU_certificate23_information_scope_v1.json', dict(
        status='PREPARED_CPU_ONLY23_TERM_CONFLICT_AND_INFORMATION_AUDIT_NO_DERIVATIVE_OR_SOLVE',
        original22_model_binding=plan['inputs']['model']['binding'],
        original22_arrays_binding=plan['inputs']['arrays']['binding'], admitted22_registry_binding=registry_binding,
        new_exact_certificate_binding=review['certificate_binding'], independent_conflict_binding=independent,
        previous22_exact_certificate_binding=plan['inputs']['old_certificate']['binding'],
        acquired22_parameter_maps_plan_binding=c.snapshot('logs/e417_reference_first_direction_preparation_20261018/CPU_reference_plan_v1.json')['binding'],
        original20_parameter_information_manifest_binding=c.snapshot('logs/e370_all_jerk_preparation_20261018/fixed48_current20_and_recovered28_information_v1.json')['binding'],
        scope='Read-only trace all23 new certificate sides to original physical/native/parameter information and compare with the previous22-term certificate. Audit the new raw-face floor/range row and existing22 map recoverability without full map reads. Record exact multipliers separately from Float64 coefficient rounding. Assess whether another aggregate would add information or repeat measured directions; do not automatically acquire a23rd direction, output/parameter AD or GPU batch. Do not remove a face/amplitude floor, relax scientific limits, choose a different representation or perform another solve to force feasibility. No LP, full parameter reads, AD, new direction/point, radius/step/witness selection, update/training or holdout.',
        worker_seconds=90, parent_seconds=110, CPU_RSS_bytes=2 << 30,
        maximum_LP_calls=0, full_parameter_map_reads=0, new_GPU_calls=0, new_network_calls=0,
        new_AD_calls=0, new_parameter_directions=0, new_parameter_points=0, new_updates=0,
        automatic_retries=0, training_authorized=False))
    deliver(plan, review, outcome, rhs, restored_rhs, rows, dict(families), independent, future)


def deliver(plan, review, outcome, rhs, restored_rhs, rows, families, independent, future):
    title = 'E422真实22方向CPU筛查仍有冲突，23项精确证书独立复核通过'
    face_rows = [row for row in rows if row['family'] == 'raw_face']
    body = '\n'.join(['# E422 22方向CPU筛查结果', '',
        '同一9086侧诊断线性筛查扩展到22个真实方向后仍不可行。正式执行仅两次LP：零目标可行性检查和一次获准的对偶证书求解；没有额外求解、支持裁剪、搜索或重试。', '',
        f'取得23条原约束组成的精确证书：权重严格为正、和为1，22列加权系数全部精确为0，加权原右端为{float(rhs):.15g}<0。独立直接读取原矩阵，并回查22份真实方向报告的506个斜率，逐位一致；所选原物理上下界及RHS按240位Decimal独立重建通过。', '',
        f'证书物理类型为{families}。其中包含右眼眨眼通道eyeBlinkRight在帧索引5的一条原有下限，原始保护来源包含other_face/min与既有1440物理下限。它是当前冲突组合的一部分，不能据此断言其是唯一原因或应删去它；本轮没有删除或放宽任何面部或动作幅度门。', '',
        f'固定新证书权重，在只读代数对照中将已保留的更严格局部目标恢复到原科学上界后，加权右端仍为{float(restored_rhs):.15g}<0；实际模型和LP未改变。全部11970侧、173/42原门、1440下限以及7组OR的13680候选保留；由于合取筛查已不可行，没有虚构可行点或声称完成点上的OR验收。', '',
        '旧22项证书在新增方向上的失效已由E420/E421证实；本轮发现的是另一组新的23项冲突。新增方向提供了真实信息，但不足以使这组局部线性筛查可行。这不是原网络、完整平方模型或非线性系统无解的证明，更不是训练失败或质量改善结论。', '',
        f'CPU计算{review["CPU_seconds"]:.3f}秒，父流程{outcome["parent_seconds"]:.3f}秒，原预检及正式CPU进程/Job/物理句柄已关闭。首次预检的返回字段适配遗漏记录保留，发生在任何LP之前；独立修复版通过真实22列与原锚点复核后才执行上述两次LP。无GPU、网络/参数求导、参数点、更新、训练或论文正文修改，质量仍147/173。', '',
        '下一步只在CPU核对23项冲突的物理来源、原眼部下限和已有参数信息覆盖，评估是否需要新的信息；不自动重复采集梯度、增加方向、求解或启动GPU。', ''])
    with (p.OUT/'result_summary_zh.md').open('x', encoding='utf8') as handle:
        handle.write(body)
    summary = p.save('execution_summary_20261018_v1.json', dict(
        status='PASS_E422_EXACT22_SCREEN_CONFLICT_DELIVERED',
        CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],
        CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],
        independent_conflict_binding=independent, certificate_binding=review['certificate_binding'],
        model_binding=plan['inputs']['model']['binding'], arrays_binding=plan['inputs']['arrays']['binding'],
        next_CPU_scope_binding=future, coefficient_count=22, retained_sides=9086,
        full_original_sides=11970, actual_LP_calls=2, certificate_terms=23,
        all22_weighted_normals_exactly_zero=True, weighted_original_RHS_float=float(rhs),
        primitive_family_counts=families, actual_report_slopes_rechecked=506,
        original_scientific_cap_control_rhs=float(restored_rhs), new_raw_face_lower_rows=face_rows,
        original_resources_closed=True, CPU_seconds=review['CPU_seconds'], parent_seconds=outcome['parent_seconds'],
        original_quality='147/173', new_GPU_calls=0, new_AD_calls=0, new_parameter_points=0,
        new_updates=0, training_authorized=False, paper_files_edited=False,
        nonlinear_infeasibility_not_proved=True, no_automatic_followup_solve_or_derivative=True))
    notice = (
        f'> **2026-10-18 {title}**：同一9086侧扩为22变量、正式2 LP；23项全正归一化精确乘子，'
        f'22列全零、原加权RHS {float(rhs):.10g}，独立回查22份真实报告506斜率逐位一致。'
        '新证书含14幅度能量/5 MSE/3过渡/1原面部下限（eyeBlinkRight，帧索引5）；参与证书非唯一根因或删门依据。'
        f'原科学上界固定权重对照仍负，原11970侧/173及42门/1440下限/7 OR全13680候选保持。'
        f'CPU{review["CPU_seconds"]:.3f}秒、资源闭；首次字段预检失败在LP前已隔离修复、原记录保持。'
        '旧证书失效与新23项冲突不矛盾，非非线性无解/质量结论；质量147/173，无GPU/AD/点/训练/正文修改。'
        '下一仅CPU审查新23项物理来源与已有参数信息，不自动追加梯度/LP。'
        f'见[精确冲突与独立复核]({summary["path"]})。')
    changed = []
    for name in ('PROGRESS.md', 'PAPER_WORKBENCH.md', 'paper-workbench/tasks.md'):
        path = ROOT/name
        original = path.read_text('utf8')
        c.require(title not in original, 'Unique E422 delivery')
        pos = 0 if name == 'PROGRESS.md' else original.index('\n')+1
        local = notice.replace('](logs/', '](../logs/') if name.startswith('paper-workbench/') else notice
        addition = '\n'+local+'\n\n'
        if name.endswith('tasks.md'):
            addition += '- [x] P1 完成E422真实22方向9086侧CPU筛查及23项精确证书独立复核，22列抵消/负原RHS/506真实斜率通过，资源闭；不推断非线性无解。\n\n'
        path.write_text(original[:pos]+addition+original[pos:], 'utf8')
        changed.append(name)
    path = ROOT/'paper-workbench/experiments.md'
    original = path.read_text('utf8')
    c.require('| E-422 |' not in original, 'Unique E422 ledger')
    pos = original.index('| E-421 |')
    row = (
        '| E-422 | 同一9086侧筛查扩至22方向 | 2 LP/23项精确证书/22列全抵消/506真实斜率 | '
        f'仍不可行，原RHS {float(rhs):.8g}，原科学界对照仍负；CPU{review["CPU_seconds"]:.3f}秒、资源闭 | '
        f'[精确新冲突与独立复核](../{summary["path"]}) | 仅22方向局部线性筛查，非非线性无解；147/173 | '
        '下一只CPU新23项来源/原眼部下限/已有参数覆盖，不追加LP或梯度 |\n')
    path.write_text(original[:pos]+row+original[pos:], 'utf8')
    changed.append('paper-workbench/experiments.md')
    commands = []
    for action in ('update','check'):
        result = subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',
            str(ROOT/'paper-workbench/tools/workbench.py'),action], cwd=ROOT,
            capture_output=True,text=True,encoding='utf8',timeout=60)
        c.require(result.returncode == 0, 'Workbench refresh/check')
        commands.append(dict(action=action, returncode=result.returncode, stdout=result.stdout, stderr=result.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'], 'No broken links')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):
        c.verify(row)
    p.save('post_delivery_checks_v1.json', dict(status='PASS_E422_TWO_LP_EXACT_CONFLICT_DELIVERED',
        summary_binding=summary, workbench_commands=commands,
        operational_bindings=[c.snapshot(path)['binding'] for path in (*changed,'paper-workbench/DASHBOARD.md')],
        original_sources_and_manuscripts_unchanged=True, no_third_LP_GPU_AD_point_or_training=True))
    c.framework_free()
    print(json.dumps(dict(status='PASS_E422_EXACT22_SCREEN_CONFLICT_DELIVERED', summary=summary,
        LP_calls=2, certificate_terms=23, weighted_original_RHS=float(rhs))),flush=True)


if __name__ == '__main__':
    main()
