# coding: utf-8
"""Independent sparse-recipe and real-output-coordinate witness admission."""
from pathlib import Path
from fractions import Fraction as F
import json
import subprocess
import sys
import time

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0,str(ROOT))
from assets import audit_e423_certificate23_information_v1 as p
from assets.finalize_e399_certificate_information_v1 import independent_features as prior_features, add
from assets.finalize_e400_composite_output_v1 import arrays
c = p.c
SOURCE = 'assets/finalize_e423_certificate23_information_v1.py'


def feature(row,native):
    if row['family'] == 'raw_face':
        return {('R',row['lineage']['frame'],row['lineage']['channel_index']):F(1)}
    return prior_features(row,native)


def main():
    c.framework_free()
    began = time.monotonic()
    plan,review,outcome = p.load('CPU_plan_v1.json'),p.load('CPU_review_v1.json'),p.load('CPU_outcome_v1.json')
    c.require(review['status'] == 'PASS_E423_CPU23_INFORMATION_AND_ACTUAL_OUTPUT_COORDINATE_AUDIT'
              and outcome['status'] == 'PASS_E423_CPU_INFORMATION_RESOURCES_CLOSED' and not outcome['errors']
              and review['CPU_seconds'] < 90 and outcome['parent_seconds'] < 110
              and review['CPU_peak_RSS_bytes'] < 2 << 30,'Actual complete bounded CPU audit')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):
        c.verify(row)
    for key in ('information_binding','composite_math_packet_binding','eye_witness_binding'):
        bound = review[key]
        c.require(c.snapshot(bound['path'])['binding'] == bound,'Actual saved audit artifact SHA')
    get = lambda key:p.read(plan['inputs'][key]['binding']['path'])
    audit = p.read(review['information_binding']['path'])
    packet = p.read(review['composite_math_packet_binding']['path'])
    eye = p.read(review['eye_witness_binding']['path'])
    model,manifest,spec,certificate,registry = get('model'),get('manifest'),get('spec'),get('certificate'),get('registry')
    native = {row['metric']:row for row in model['native173_original_direct_guards']}
    primitives = {row['key']:row for row in model['primitive_rows']}
    amps = {row['lineage']['native']:row for row in model['primitive_rows'] if row['family'] == 'amplitude_energy'}
    def known(metric):
        return feature(amps[metric] if native[metric]['kind'] == 'native_absolute_amplitude_error' else primitives[metric],native)
    raw20 = [known(metric) for metric in manifest['current28_metrics'][:20]]
    acquired = list(raw20)
    seeds = [arrays(plan['inputs'][key]['binding']['path']) for key in ('old_seed','new_seed')]
    cached_ids = set()
    for packet_key,seed in zip(('old_packet','new_packet'),seeds):
        old_packet = get(packet_key)
        coefficients = seed['actual_scalar_coefficients'][1]
        c.require(len(coefficients) == len(old_packet['primitive_terms']),'Whole actual composite seed coefficient list')
        scalar = {}
        for term,value in zip(old_packet['primitive_terms'],coefficients):
            primitive = model['primitive_rows'][term['primitive_index']]
            c.require(primitive['key'] == term['key'] and primitive['family'] == term['family']
                      and float(value).hex() == float(term['actual_signed_Float64_scalar_coefficient']).hex(),
                      'Both previous acquired scalars use their actual saved Float64 weights')
            add(scalar,feature(primitive,native),F(value))
            cached_ids.add(term['primitive_index'])
        acquired.append(scalar)
    for i,(recipe,metric) in enumerate(zip(audit['all28_raw_support_recipes'],manifest['current28_metrics'])):
        reconstructed = {}
        for coefficient,base in zip(recipe['raw20_coordinates'],raw20):
            add(reconstructed,base,p.unpack(coefficient))
        c.require(recipe['metric'] == metric and recipe['native_chain_factor'] == spec['native_chain_factors'][i]
                  and reconstructed == known(metric),'All28 original exact raw-support identities independently reassembled')
    def validate(target,result):
        if result['recoverable']:
            reconstructed = {}
            c.require(len(result['coordinates']) == 22,'Every acquired formal scalar coordinate retained')
            for coefficient,base in zip(result['coordinates'],acquired):
                add(reconstructed,base,p.unpack(coefficient))
            c.require(reconstructed == target,'Positive exact scalar recovery recipe independently verified')
            return True
        functional = {}
        for term in result['witness']['terms']:
            atom = tuple(tuple(value) if isinstance(value,list) else value for value in term['atom'])
            c.require(atom not in functional,'No duplicate formal witness atom')
            functional[atom] = p.unpack(term['coefficient'])
        c.require(0 < len(functional) <= 23,'Explicit bounded formal annihilator')
        evaluate = lambda row:sum((value*row.get(atom,F(0)) for atom,value in functional.items()),F(0))
        c.require(all(evaluate(base) == 0 for base in acquired)
                  and evaluate(target) == p.unpack(result['witness']['target_value']) != 0,
                  'Explicit functional annihilates all22 acquired formal rows but detects target')
        return False
    data = arrays(plan['inputs']['arrays']['binding']['path'])
    A = data['primitive_response'][1]
    c.require(data['primitive_response'][0] == (5985,22),'Actual saved primitive22 response matrix')
    exact_aggregate,machine_aggregate,covered,uncovered = {},{},[],[]
    exact,machine = [F(0) for _ in range(22)],[F(0) for _ in range(22)]
    c.require(len(audit['certificate23_target_rows']) == len(packet['primitive_terms'])
              == len(certificate['multipliers']) == 23,'All actual23-term scalar targets')
    for record,term,side,weight in zip(audit['certificate23_target_rows'],packet['primitive_terms'],
                                      certificate['original_side_indices'],certificate['multipliers']):
        primitive,sign,y = model['primitive_rows'][side//2],1 if side%2 == 0 else -1,p.unpack(weight)
        target = feature(primitive,native)
        c.require(record['original_side_index'] == term['original_side_index'] == side
                  and term['primitive_index'] == side//2 and term['key'] == primitive['key']
                  and term['family'] == primitive['family'] and term['sign'] == sign
                  and term['exact_certificate_multiplier'] == weight,'Original23 physical side identities and weights')
        rounded = F(term['actual_signed_Float64_scalar_coefficient'])
        c.require(float(sign*y).hex() == float(term['actual_signed_Float64_scalar_coefficient']).hex()
                  and rounded-sign*y == p.unpack(term['exact_machine_coefficient_rounding_difference']),
                  'Exact Float64 coefficient conversion residual, never zero-filled')
        add(exact_aggregate,target,sign*y)
        add(machine_aggregate,target,rounded)
        (covered if validate(target,record['coverage_with_acquired22']) else uncovered).append(side)
        c.require(len(term['original22_primitive_response']) == 22,'Every actual directional primitive response')
        for j,value in enumerate(term['original22_primitive_response']):
            c.require(float(value).hex() == A[primitive['index']*22+j].hex(),'All506 packet slopes match original arrays')
            exact[j] += sign*y*F(value)
            machine[j] += rounded*F(value)
    c.require(len(covered) == audit['recoverable_with_acquired22'] == review['recoverable_with22']
              and len(uncovered) == audit['not_formally_recovered_with22'] == review['formal_gaps_with22']
              and not validate(exact_aggregate,audit['exact_aggregate_coverage'])
              and not validate(machine_aggregate,audit['actual_machine_aggregate_coverage']),
              'All positive/negative formal recovery witnesses independently verified')
    c.require(all(value == 0 for value in exact)
              and machine == [p.unpack(value) for value in packet['actual_rounded_coefficient_projected_expectation_exact']]
              and machine == [p.unpack(value) for value in audit['actual_machine_projected_expectations_exact']],
              'Exact22 cancellations and all actual rounded-weight expectations retained')
    primitive = eye['physical_primitive']
    line = primitive['lineage']
    index = eye['normalized_output_index']
    c.require(primitive == model['primitive_rows'][primitive['index']]
              and index == line['normalized_output_index'] == 1110
              and (line['frame'],line['channel_index'],line['channel_name']) == (5,9,'eyeBlinkRight'),
              'Actual raw eye coordinate, not an extrema proxy')
    bank = arrays(plan['inputs']['normals']['binding']['path'])['normals']
    c.require(bank[0] == (20,1,60,192),'All20 stored actual output normals')
    values = [bank[1][j*11520+index] for j in spec['permutation_archive_rows_to_current20']]
    values += [seed['cotangent'][1][index] for seed in seeds]
    c.require(values == eye['existing22_output_covector_values'] and all(value == 0 for value in values),
              'Independent literal output-coordinate evaluation annihilates all22 actual saved covectors')
    component = F(0)
    partials = []
    for term in packet['primitive_terms']:
        row = model['primitive_rows'][term['primitive_index']]
        family,r = row['family'],row['lineage']
        if family == 'raw_face':
            value = r['raw_expression_scale'] if (r['frame'],r['channel_index']) == (5,9) else 0.
        elif family == 'transition_energy':
            value = 0.
        elif family == 'MSE':
            guard = native[row['key']]
            c.require(guard['component'].startswith('gesture') or 9 not in guard['group_indices']
                      or not any(5 in stencil for stencil in guard['stencils']),
                      'Every selected MSE has disjoint eye-coordinate support')
            value = 0.
        else:
            c.require(family == 'amplitude_energy','Declared physical scalar family')
            guard = native[r['native']]
            if not guard['amplitude_kind'].startswith('gesture'):
                ids = native['component_mse/face_reconstruction/full/'+guard['group']]['group_indices']
                c.require(not guard['span'][0] <= 5 < guard['span'][1] or 9 not in ids,
                          'Every selected facial variance excludes this coordinate')
            value = 0.
        partials.append(value)
        component += F(term['actual_signed_Float64_scalar_coefficient'])*F(value)
    c.require(partials == eye['new23_scalar_single_coordinate_partials']
              and sum(value != 0 for value in partials) == 1
              and component == p.unpack(eye['new_machine_scalar_output_component_exact']) != 0
              and float(component) == eye['new_machine_scalar_output_component_float'],
              'Independent structural derivative of the new aggregate has a nonzero actual eye component')
    atom = ('R',5,9)
    c.require(all(row.get(atom,F(0)) == 0 for row in acquired)
              and exact_aggregate[atom] != 0 and machine_aggregate[atom] != 0,
              'Simple coordinate formal witness independently verified as well')
    margin = F(primitive['base'])-F(primitive['lower_exact'])
    c.require(margin == p.unpack(eye['original_raw_lower_margin_exact']) > 0
              and F(primitive['lower_exact']) == max(F(item['raw_bound']) for item in line['lower_lineage'])
              and any(item['native_parent'] == 'existing1440_physical_lower_floor' for item in line['lower_lineage']),
              'Original positive floor margin and actual unchanged strongest lower bound')
    c.require(eye['original_floor_link'] in model['original1440_floor_links'],'Original1440 floor link retained')
    captures = []
    for j,entry in enumerate(registry['original_column_reports']):
        c.require(entry['index'] == j and c.snapshot(entry['binding']['path'])['binding'] == entry['binding'],
                  'All22 actual direction report identities')
        report = p.read(entry['binding']['path'])
        item = next(row for row in report['raw_face_coordinates'] if (row['frame'],row['channel_index']) == (5,9))
        value = item['raw_coordinate_plus_derivative']
        c.require(float(value).hex() == float(eye['existing22_actual_raw_eye_responses'][j]).hex()
                  == A[primitive['index']*22+j].hex(),'Every actual eye response agrees with its original JVP report')
        bound = report.get('original_raw_capture_binding',report.get('original_capture_binding'))
        c.require(bound is not None and c.snapshot(bound['path'])['binding'] == bound,'Genuine frozen full capture binding')
        captures.append(dict(index=j,binding=bound))
    c.require(len(captures) == 22 and eye['nonzero_existing_response_count'] == 22,
              'Objective zero component never misreported as zero network response')
    missing = [dict(primitive_index=term['primitive_index'],key=term['key'],family=term['family'])
               for term in packet['primitive_terms'] if term['primitive_index'] not in cached_ids]
    c.require(missing == audit['uncached_output_primitives'] == packet['uncached_output_primitives']
              and audit['cached_output_primitive_count'] == packet['cached_output_primitive_count'] == 23-len(missing),
              'Exact overlap with already verified independent primitive-output caches')
    maps = get('map_plan')['parameter_maps']
    c.require(len(maps) == len(audit['map_identity_observations']) == 22
              and review['parameter_map_open_audit_hook_installed'] and not review['parameter_file_open_attempts'],
              'No parameter-file opens in original guarded audit')
    for row,observation in zip(maps,audit['map_identity_observations']):
        c.require(observation['binding'] == row['binding'] and not observation['new_full_SHA_read']
                  and c.identity(c.plain(ROOT/row['binding']['path'])) == row['identity'],
                  'Original22 full-map identities only; no new27GB read claimed')
    clean = outcome['owned_cleanup']
    handle = clean['popen_close']
    c.require(clean['job_empty'] and clean['job_close']['closed'] and not clean['failure_facts']
              and handle['physical_handle_closed'] and handle['primary_failure'] is None
              and not handle['secondary_failures'],'Original CPU Job/process/physical handle closed')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    original = handle['original_process']
    exited = not_live(dict(pid=original['pid'],native_birth_100ns=original['native_create_time_100ns']))
    independent = p.save('independent_formal22_and_actual_eye_witness_v1.json',dict(
        status='PASS_E423_INDEPENDENT_RECIPES_AND_ACTUAL_OUTPUT_COORDINATE_WITNESS',
        source_binding=c.snapshot(SOURCE)['binding'],original_process_exit=exited,
        all28_raw_support_recipes_reassembled=True,recovered_target_sides=covered,
        formal_nonmembership_target_sides=uncovered,all_witnesses_checked_against_actual22_formal_scalar_recipes=True,
        all506_projected_primitive_pairs_checked=True,all22_exact_certificate_projections_zero=True,
        actual_machine_projected_expectations_exact=[p.pack(value) for value in machine],
        actual22_saved_output_covectors_zero_at1110=True,actual_new_scalar_coordinate_component=float(component),
        explicit_output_span_nonmembership_witness='Evaluate the covector at flattened output coordinate1110; all22 old values are exactly zero, the new23-term scalar has the recorded nonzero component.',
        no_parameter_Jacobian_independence_or_minimum_VJP_count_claim=True,
        eye_original_positive_lower_margin_exact=p.pack(margin),all22_nonzero_eye_responses_rechecked=True,
        cached_primitive_count=23-len(missing),uncached_output_primitives=missing,
        parameter_files_not_opened=True,new_AD_calls=0,new_GPU_calls=0,new_LP_calls=0,
        verification_seconds=time.monotonic()-began))
    output_plan = p.read('logs/e412_certificate22_output_cotangent_20261018/CPU_plan_v1.json')
    for key in ('bank','contract','original_protocol'):
        c.verify(output_plan['inputs'][key])
    numeric_keys = ('value_abs','value_rel','normal_coordinate_abs','normal_coordinate_rel',
                    'primitive_slope_abs','primitive_slope_rel','composite_pairing_formula')
    future = p.save('next_CPU_certificate23_output_cotangent_scope_v1.json',dict(
        status='PREPARED_CPU_OUTPUT23_COTANGENT_AND22_ACTUAL_JVP_PAIRS_NO_NETWORK',
        composite_packet_binding=review['composite_math_packet_binding'],independent_information_binding=independent,
        eye_witness_binding=review['eye_witness_binding'],bank_binding=output_plan['inputs']['bank']['binding'],
        original_contract_binding=output_plan['inputs']['contract']['binding'],
        original_reference_scope_binding=output_plan['inputs']['original_protocol']['binding'],
        existing22_registry_binding=plan['inputs']['registry']['binding'],original22_capture_bindings=captures,
        old_output_seed_bindings=[plan['inputs'][key]['binding'] for key in ('old_seed','new_seed')],
        cached_output_primitive_count=23-len(missing),uncached_output_primitives=missing,
        inherited_numeric_limits={key:output_plan[key] for key in numeric_keys},
        scope='CPU only construct one physical23-term output cotangent at saved E346 output. At most one output-leaf AD evaluation, no model/network/parameter AD. Extend the genuine scalar and independent analytic path to raw_face/5/9 using the original raw-expression mean/std and flat output index1110; never substitute a min/abs-max derivative. Reuse19 cached independent primitive derivatives where identities match, independently check the remaining3 energy primitives and1 coordinate. Check all23 original values, all11520 aggregate coordinates, the specific nonzero eye component, exact13-primal parity in22 genuine captures, all506 selected primitive slopes and22 composite JVP pairings, retaining actual Float64 rounding residuals. Same original numeric/scientific limits. Report output-space novelty only; full parameter gradient norm/new parameter information remain unknown. No full parameter-map reads, LP, GPU/network VJP, new parameter direction/point/radius/witness, update/training or holdout. Do not automatically acquire another parameter map or direction.',
        worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2 << 30,output_bytes=32 << 20,
        maximum_CPU_output_gradient_evaluations=1,maximum_LP_calls=0,full_parameter_map_reads=0,
        new_network_VJPs=0,new_GPU_calls=0,new_parameter_directions=0,new_parameter_points=0,
        new_updates=0,automatic_retries=0,training_authorized=False,
        later_GPU_acquisition_not_authorized_by_this_CPU_scope=True))
    deliver(plan,review,outcome,audit,eye,covered,uncovered,component,independent,future,missing)


def deliver(plan,review,outcome,audit,eye,covered,uncovered,component,independent,future,missing):
    title = 'E423新23项信息覆盖与真实眼部输出坐标缺口核验完成'
    margin = eye['original_raw_lower_margin_float']
    body = '\n'.join(['# E423 冲突来源与已有信息核查', '',
        '新增证书中的raw_face/5/9是帧索引5的eyeBlinkRight原始系数下限，保护来源包含other_face/min和既有1440个物理下限，未新增或放宽门限。', '',
        f'直接检查已有20份原始输出法向和两个实际组合输出余切向量：全部22个在扁平输出坐标1110上的值都精确为零。新23项组合标量只有原始眼部坐标项依赖该坐标，按原表达式std与实际Float64系数得到的解析导数为{float(component):.15g}，非零。因此“读取第1110个分量”就是一个明确的输出空间分离见证，较仅比较标量名称更直接。本轮仅核对这个分量，没有构造完整新输出余切向量或调用AD。', '',
        f'与此同时，已保存的22个参数方向对该眼部原始坐标的真实响应全部非零，均已回查原JVP报告。原起点离下限仅{margin:.15g}。目标对该坐标的直接导数为零，并不意味着共享网络参数变化不会影响它；这解释了为什么不能以“目标不含眼部”替代对眼部保护的复核。它仍不是唯一根因或最小冲突证明。', '',
        f'将20张原始参数图及两个按实际Float64权重采集的组合图同时纳入已审计形式支持空间。23项中{len(covered)}项有精确恢复配方，{len(uncovered)}项有独立验证的形式不可恢复见证；新完整精确组合及实际机器系数组合也不在该形式空间内。全部28项原支持恢复公式和506个实际投影斜率重放通过。形式支持秩22、输出空间分离均不等于实际参数梯度独立：网络Jacobian仍可能产生抵消，新的参数梯度范数和现有参数方向之外的信息未知，不能承诺一次新VJP必然有效。', '',
        '实际Float64系数与精确有理证书权重的差异单独保留。精确证书对22个方向为零；机器系数组合的22个微小投影不填零，不用它们捏造新参数侧参考。', '',
        f'23项中的{23-len(missing)}项已在前两份独立输出导数缓存中，未缓存的是3项幅度能量及1个原始眼部坐标。下一步只在CPU构造这一个23项组合输出目标，至多一次输出叶子AD，独立核对全部11520坐标和22份已有真实JVP配对；不是逐项补23张参数图，不自动启动GPU。', '',
        f'本轮CPU{review["CPU_seconds"]:.3f}秒，父流程{outcome["parent_seconds"]:.3f}秒；22张大参数图只核对原身份，文件打开由审计钩子禁止。原CPU进程/Job/物理句柄已关闭，无LP、AD、网络、GPU、新参数方向/点、更新或训练，论文正文未修改，质量仍147/173。', ''])
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as handle:
        handle.write(body)
    summary = p.save('execution_summary_20261018_v1.json',dict(
        status='PASS_E423_FORMAL22_AND_ACTUAL_EYE_OUTPUT_INFORMATION_AUDIT',
        CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],
        CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],
        independent_review_binding=independent,information_binding=review['information_binding'],
        composite_math_packet_binding=review['composite_math_packet_binding'],eye_witness_binding=review['eye_witness_binding'],
        next_CPU_scope_binding=future,direct_parameter_maps=22,certificate_terms=23,
        formal_scalar_rank=22,recoverable_with22=len(covered),formal_gaps_with22=len(uncovered),
        actual22_output_covectors_zero_at_eye_coordinate=True,new_scalar_analytic_eye_component=float(component),
        original_eye_lower_margin=margin,all22_measured_eye_responses_nonzero=True,
        cached_output_primitive_count=23-len(missing),uncached_output_primitive_count=len(missing),
        actual_machine_projected_max_abs=review['actual_machine_projected_max_abs'],
        actual_new_parameter_gradient_information_unknown=True,parameter_independence_not_claimed=True,
        CPU_seconds=review['CPU_seconds'],parent_seconds=outcome['parent_seconds'],original_resources_closed=True,
        full_parameter_map_reads=0,new_LP_calls=0,new_AD_calls=0,new_GPU_calls=0,new_network_calls=0,
        new_parameter_directions=0,new_parameter_points=0,new_updates=0,training_authorized=False,
        original_quality='147/173',paper_files_edited=False))
    notice = (
        f'> **2026-10-18 {title}**：现有20原图+2实际组合图纳入形式支持，'
        f'新23项{len(covered)}恢复/{len(uncovered)}形式见证，28支持/506实际投影重放；'
        f'已有22份真实输出法向在eyeBlinkRight帧5/flat1110均精确零，新组合该坐标解析分量{float(component):.9g}非零，'
        f'构成明确输出空间缺口见证。22实际参数方向仍全部改变该坐标，原下限余量{margin:.9g}；'
        '不能把目标零偏导当成网络零响应，也不据此声称实际参数独立或唯一根因。'
        f'CPU{review["CPU_seconds"]:.3f}秒、资源闭，大图只身份核对；无LP/AD/GPU/网络/方向/点/训练/正文修改，质量147/173。'
        '下一CPU单23项输出cotangent/22真JVP配对，19项缓存可复用、新核3能量+1坐标，不自动参数回传。'
        f'见[信息缺口与独立核验]({summary["path"]})。')
    changed = []
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path = ROOT/name
        original = path.read_text('utf8')
        c.require(title not in original,'Unique E423 delivery')
        pos = 0 if name == 'PROGRESS.md' else original.index('\n')+1
        local = notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        addition = '\n'+local+'\n\n'
        if name.endswith('tasks.md'):
            addition += '- [x] P1 完成E423现有22图覆盖新23项的形式审计与真实眼部输出坐标分离见证，核对22实际眼部响应和原下限；无新AD/GPU/LP/方向或点。\n\n'
        path.write_text(original[:pos]+addition+original[pos:],'utf8')
        changed.append(name)
    path = ROOT/'paper-workbench/experiments.md'
    original = path.read_text('utf8')
    c.require('| E-423 |' not in original,'Unique E423 ledger')
    pos = original.index('| E-422 |')
    row = (
        '| E-423 | 新23项信息覆盖与眼部坐标缺口 | 20原图+2组合/精确配方与见证/真实输出flat1110 | '
        f'{len(covered)}可恢复/{len(uncovered)}形式缺口；旧22输出法向该点全零、新组合非零，22真实眼响应非零；CPU{review["CPU_seconds"]:.3f}秒 | '
        f'[信息审计与独立核验](../{summary["path"]}) | 输出信息缺口非参数独立证明；质量147/173 | '
        '下一仅CPU23项单组合输出核验/22真JVP，复用19项缓存，新增3能量+1坐标，无自动GPU |\n')
    path.write_text(original[:pos]+row+original[pos:],'utf8')
    changed.append('paper-workbench/experiments.md')
    commands = []
    for action in ('update','check'):
        result = subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',
            str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,
            capture_output=True,text=True,encoding='utf8',timeout=60)
        c.require(result.returncode == 0,'Workbench refresh/check')
        commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken workbench links')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):
        c.verify(row)
    p.save('post_delivery_checks_v1.json',dict(status='PASS_E423_INFORMATION_AND_EYE_WITNESS_DELIVERED',
        summary_binding=summary,workbench_commands=commands,
        operational_bindings=[c.snapshot(path)['binding'] for path in (*changed,'paper-workbench/DASHBOARD.md')],
        frozen_sources_and_manuscripts_unchanged=True,no_follow_on_AD_GPU_LP_point_or_training=True))
    c.framework_free()
    print(json.dumps(dict(status='PASS_E423_INFORMATION_AND_EYE_WITNESS_DELIVERED',summary=summary,
        recovered=len(covered),formal_gaps=len(uncovered),new_analytic_eye_component=float(component))),flush=True)


if __name__ == '__main__':
    main()
