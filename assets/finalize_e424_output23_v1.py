# coding: utf-8
"""Independently read saved23 output seed, cache lineages and22 real captures."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal,localcontext
import ast
import json
import math
import subprocess
import sys
import time

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0,str(ROOT))
from assets import build_e424_output23_v1 as p
from assets.finalize_e400_composite_output_v1 import arrays
c = p.c
SOURCE = 'assets/finalize_e424_output23_v1.py'


def exited(clean):
    handle = clean['popen_close']
    c.require(clean['job_empty'] and clean['job_close']['closed'] and not clean['failure_facts']
              and handle['physical_handle_closed'] and handle['primary_failure'] is None
              and not handle['secondary_failures'],'Original CPU process/Job/physical handle closed')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    original = handle['original_process']
    return not_live(dict(pid=original['pid'],native_birth_100ns=original['native_create_time_100ns']))


def main():
    c.framework_free()
    began = time.monotonic()
    plan,review,outcome = p.load('CPU_plan_v1.json'),p.load('CPU_review_v1.json'),p.load('CPU_outcome_v1.json')
    c.require(review['status'] == 'PASS_E424_CPU_OUTPUT_COTANGENT_CONSTRUCTED_AND_ADMITTED'
              and outcome['status'] == 'PASS_E424_CPU_OUTPUT_AND_RESOURCES_CLOSED' and not outcome['errors']
              and review['CPU_seconds'] < 90 and outcome['parent_seconds'] < 110
              and review['CPU_peak_RSS_bytes'] < 2 << 30,'Original single-output-AD run completed')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):
        c.verify(row)
    for key in ('complete_review_binding','output_cotangent_binding'):
        bound = review[key]
        c.require(c.snapshot(bound['path'])['binding'] == bound,'Actual saved output artifact SHA')
    get = lambda key:p.read(plan['inputs'][key]['binding']['path'])
    packet,model,eye = get('packet'),get('model'),get('eye')
    full = p.read(review['complete_review_binding']['path'])
    terms = packet['primitive_terms']
    a = arrays(review['output_cotangent_binding']['path'])
    q,aq,pq = a['cotangent'][1],a['independent_cotangent'][1],a['independent_primitive_cotangents'][1]
    weights = a['actual_scalar_coefficients'][1]
    n = 11520
    c.require(all(value[2] == '<f8' for value in a.values())
              and a['cotangent'][0] == a['independent_cotangent'][0] == a['original_anchor_committed'][0] == (1,60,192)
              and a['independent_primitive_cotangents'][0] == (23,1,60,192)
              and len(q) == len(aq) == n and len(terms) == 23,'Complete Double23 primitive and11520 output shapes')
    for key in ('primitive_values','independent_primitive_values','actual_scalar_coefficients'):
        c.require(a[key][0] == (23,),'All23 actual scalar vector dimensions')
    errors,recomposition,values = [],0.,[]
    for k,(x,y) in enumerate(zip(q,aq)):
        limit = plan['normal_coordinate_abs']+plan['normal_coordinate_rel']*abs(y)
        error = abs(x-y)
        c.require(error <= limit,'Every saved output AD coordinate agrees with independent physical adjoint')
        rebuilt = math.fsum(weights[i]*pq[i*n+k] for i in range(23))
        c.require(abs(rebuilt-y) <= limit,'Every independent composite coordinate recomposes from all23 fixed primitives')
        errors.append(error)
        recomposition = max(recomposition,abs(rebuilt-y))
    for i,term in enumerate(terms):
        row = model['primitive_rows'][term['primitive_index']]
        c.require(row['key'] == term['key'] and row['family'] == term['family']
                  and weights[i].hex() == float(term['actual_signed_Float64_scalar_coefficient']).hex(),
                  'Every original physical primitive and actual Float64 coefficient identity')
        limit = plan['value_abs']+plan['value_rel']*abs(row['base'])
        error = max(abs(a[key][1][i]-row['base']) for key in ('primitive_values','independent_primitive_values'))
        c.require(error <= limit,'Original23 physical values reproduced independently')
        values.append(dict(term_index=i,key=term['key'],original_value=row['base'],maximum_error=error,numeric_limit=limit))
    reuse = p.load('actual_primitive_cache_reuse_v1.json')
    old_seeds = {plan['inputs']['cache_seed%d'%j]['binding']['path']:
                 arrays(plan['inputs']['cache_seed%d'%j]['binding']['path']) for j in range(2)}
    counts = {}
    for i,origin in enumerate(reuse['primitive_origins']):
        kind = origin['kind']
        counts[kind] = counts.get(kind,0)+1
        if kind == 'verified_historical_cache':
            path,index = origin['binding']['path'],origin['term_index']
            c.require(path in old_seeds and c.snapshot(path)['binding'] == origin['binding'],
                      'Actual historical independent cache SHA')
            cached = old_seeds[path]
            c.require(pq[i*n:(i+1)*n].tobytes()
                      == cached['independent_primitive_cotangents'][1][index*n:(index+1)*n].tobytes(),
                      'All19 cached independent primitive adjoints reused byte-identically')
    c.require(counts == dict(verified_historical_cache=19,independent_uncached_energy=3,independent_raw_coordinate=1),
              'Exactly19 cached plus3 fresh energies and1 raw coordinate')
    raw_indices = [i for i,term in enumerate(terms) if term['family'] == 'raw_face']
    c.require(len(raw_indices) == 1,'Exactly one original raw eye coordinate')
    raw_index = raw_indices[0]
    line = terms[raw_index]['physical_primitive_lineage']
    c.require(line['normalized_output_index'] == 1110 and (line['frame'],line['channel_index']) == (5,9),
              'Original physical eye coordinate identity')
    for k in range(n):
        want = line['raw_expression_scale'] if k == 1110 else 0.
        c.require(pq[raw_index*n+k].hex() == float(want).hex(),'Complete exact independent raw-coordinate adjoint')
    predicted = eye['new_machine_scalar_output_component_float']
    c.require(q[1110].hex() == aq[1110].hex() == float(predicted).hex() and q[1110] != 0,
              'Actual AD and analytic eye component equal prior structural prediction exactly')
    c.require(all(value == 0 for value in eye['existing22_output_covector_values']),
              'Previously admitted literal-coordinate witness annihilates all22 older output covectors')
    gamma = n*sys.float_info.epsilon/(1-n*sys.float_info.epsilon)
    pairs,primitive_pairs,primal_count,first = [],[],0,None
    actual_saved_pairs = full['original22_real_JVP_pairings']
    actual_saved_primitives = full['independent506_primitive_direction_checks']
    c.require(len(actual_saved_pairs) == 22 and len(actual_saved_primitives) == 506,
              'Actual saved loop records contain all22 by23 checks')
    expected_keys = {(j,term['original_side_index']) for j in range(22) for term in terms}
    c.require({(row['direction_index'],row['original_side_index']) for row in actual_saved_primitives} == expected_keys,
              'Saved506 results cover every required pair without omitted or substituted rows')
    for j in range(22):
        saved = arrays(plan['inputs']['capture%02d'%j]['binding']['path'])
        v = saved['tangent_committed'][1]
        c.require(saved['tangent_committed'][0] == (1,60,192) and saved['tangent_committed'][2] == '<f8',
                  'Original complete actual22 JVP dimensions/types')
        primal = {key:value for key,value in saved.items() if key.startswith('primal_')}
        if first is None:
            first = primal
        c.require(len(primal) == 13 and set(primal) == set(first),'All original13 arrays in every actual capture')
        for key,(shape,data,dtype) in primal.items():
            c.require(shape == first[key][0] and dtype == first[key][2] and data.tobytes() == first[key][1].tobytes(),
                      'All286 original primal arrays bit-identical, including original prefix/mask types')
            primal_count += 1
        c.require(saved['primal_committed'][1].tobytes() == a['original_anchor_committed'][1].tobytes(),
                  'One output AD evaluated at the same original anchor as every real JVP')
        observed = math.fsum(x*y for x,y in zip(q,v))
        analytic = math.fsum(x*y for x,y in zip(aq,v))
        expected = sum((F(weights[i])*F(term['original22_primitive_response'][j]) for i,term in enumerate(terms)),F(0))
        c.require(expected == p.unpack(packet['actual_rounded_coefficient_projected_expectation_exact'][j]),
                  'Actual rounded-weight original expectation retained exactly')
        inherited = math.fsum(abs(weights[i])*(plan['primitive_slope_abs']
            +plan['primitive_slope_rel']*abs(term['original22_primitive_response'][j])) for i,term in enumerate(terms))
        accumulation = gamma*math.fsum(abs(x*y) for x,y in zip(q,v))
        limit = inherited+accumulation
        with localcontext() as context:
            context.prec = 100
            decimal = sum((Decimal.from_float(x)*Decimal.from_float(y) for x,y in zip(q,v)),Decimal(0))
        error = max(abs(observed-float(expected)),abs(analytic-float(expected)),abs(float(decimal)-float(expected)))
        c.require(error <= limit and abs(observed-float(decimal)) <= accumulation+1e-18,
                  'Independent actual22 composite JVP pairings and Decimal100 at inherited gates')
        pairs.append(dict(direction_index=j,actual_admitted_q_dot_saved_JVP=observed,
            analytic_pairing=analytic,Decimal100_pairing=str(decimal),expected_exact=packet['actual_rounded_coefficient_projected_expectation_exact'][j],
            expected_float=float(expected),maximum_abs_error=error,numeric_limit=limit))
        for i,term in enumerate(terms):
            got = math.fsum(pq[i*n+k]*v[k] for k in range(n))
            want = term['original22_primitive_response'][j]
            tolerance = plan['primitive_slope_abs']+plan['primitive_slope_rel']*abs(want)
            c.require(abs(got-want) <= tolerance,'All506 independently recomputed serialized primitive/JVP pairs')
            primitive_pairs.append(dict(direction_index=j,term_index=i,absolute_error=abs(got-want),numeric_limit=tolerance))
    tree = ast.parse((ROOT/p.SOURCE).read_bytes())
    grad_calls = [node for node in ast.walk(tree) if isinstance(node,ast.Call) and ast.unparse(node.func) == 'torch.autograd.grad']
    preflight = p.load('CPU_preflight_v1.json')
    c.require(len(grad_calls) == review['CPU_autograd_calls'] == 1
              and preflight['output_autograd_calls'] == 0 and preflight['analytic_pairs_checked'] == 506
              and review['actual_existing_JVP_pairs_checked'] == 22
              and review['original_primitive_value_checks'] == 23 and primal_count == 286,
              'One actual output-only AD; no extra differentiation in genuine preflight')
    # The inherited worker's summary counter is a legacy literal. Correct the
    # metadata from complete durable records, without editing any old receipt,
    # source, numeric threshold, cached derivative or consumed AD operation.
    c.require(review['independent_primitive_direction_checks'] == 462,
              'Known inherited summary-only literal; full recorded list is506')
    correction = p.save('actual_pair_count_metadata_addendum_v1.json',dict(
        status='CORRECTED_LEGACY_SUMMARY_COUNT_FROM_COMPLETE_SAVED_RECORDS_NO_RERUN',
        original_CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],
        complete_review_binding=review['complete_review_binding'],
        field='independent_primitive_direction_checks',original_summary_literal=462,
        actual_durable_record_count=506,independent_recomputed_count=len(primitive_pairs),
        independent23_by22_required_pair_set_verified=True,
        original_receipt_and_sources_preserved=True,new_AD_calls=0,new_GPU_calls=0,numeric_limits_unchanged=True))
    c.require(all(review[key] == 0 for key in ('actual_LP_calls','new_network_VJPs','new_GPU_calls',
              'new_parameter_directions','new_parameter_points','new_updates')),'No network,parameter,GPU,solve or training acquisition')
    norm = math.fsum(value*value for value in q)
    c.require(norm > 0,'Actual new output seed nonzero; new parameter information remains unmeasured')
    process_exits = [exited(outcome['owned_cleanup']),exited(p.load('preflight_process_v1.json')['owned_cleanup'])]
    independent = p.save('independent_serialized_output23_and22_pairings_v1.json',dict(
        status='PASS_E424_OUTPUT23_SEED_AND22_REAL_PAIRS_INDEPENDENTLY_ADMITTED',
        finalizer_binding=c.snapshot(SOURCE)['binding'],original_process_exits=process_exits,
        count_metadata_addendum_binding=correction,full_output_coordinates=11520,
        maximum_coordinate_abs_error=max(errors),maximum_recomposition_abs_error=recomposition,
        all23_values=values,all506_primitive_pairs=primitive_pairs,all22_real_JVP_pairs=pairs,
        all286_original_primals_bit_identical=True,cached19_primitive_adjoints_bit_identical=True,
        independent3_energy_plus1_coordinate_checked=True,actual_eye_derivative=q[1110],
        actual_output_coordinate_span_separation_from_previous22_preserved=True,
        output_cotangent_squared_norm=norm,eye_component_squared_norm_fraction=q[1110]**2/norm,
        actual_new_parameter_norm_or_out_of_span_information_unknown=True,
        no_parameter_independence_or_quality_claim=True,no_framework_imported=True,
        new_AD_calls=0,new_network_calls=0,new_GPU_calls=0,verification_seconds=time.monotonic()-began))
    future = p.save('next_CPU_network_VJP23_executor_scope_v1.json',dict(
        status='PREPARED_CPU_ONLY_ONE23_TERM_FULL_NETWORK_VJP_EXECUTOR_AND_COST_REVIEW',
        output_cotangent_binding=review['output_cotangent_binding'],independent_output_review_binding=independent,
        composite_math_packet_binding=plan['inputs']['packet']['binding'],
        eye_witness_binding=plan['inputs']['eye']['binding'],count_metadata_addendum_binding=correction,
        original_reference_protocol_binding=plan['inputs']['original_protocol']['binding'],
        admitted22_registry_binding=plan['inputs']['registry']['binding'],
        all22_capture_bindings=[plan['inputs']['capture%02d'%j]['binding'] for j in range(22)],
        actual_primary_adjoint_targets=[dict(direction_index=row['direction_index'],
            actual_admitted_q_dot_saved_JVP=row['actual_admitted_q_dot_saved_JVP']) for row in pairs],
        secondary_original_machine_expectations=[row['expected_exact'] for row in pairs],
        scope='CPU only prepare the executable and cost/stop protocol for one full conditional/generated-history network VJP of this admitted fixed23-term output seed. Reuse real E414/E415 VJP/restoration/owned-stop and stable dot paths, explicitly adapt all22 actual directions. Do not construct/run a model,call parameter AD/GPU,read large parameter maps,choose a new direction/point/step,solve,update/train or read holdout in preparation. Freeze/test source dependencies and all22 actual signed rounded-normalization rules on genuine historical input coordinates. Use stable expanded products on actual rounded directions for future parameter pairing; primary targets are actual saved q dot22 JVP values, not weighted primitive near-zero approximations. Original inherited AD/numeric/scientific gates remain fixed. Use actual saved506 check records and the count addendum; do not copy the archived462 summary literal into another executor.',
        future_network_operation='One fixed linear seed q dot Y at E346; this is the nonlinear23-term scalar derivative at this anchor, not an equality away from the anchor.',
        future_export=dict(raw_parameter_covectors=1,named_tensors=552,coordinates=156042224,
            raw_Float64_bytes=1248337792,separate23_maps_not_required=True),
        future_stable_reference=dict(existing_parameter_maps=22,new_plus_existing_streams=23,
            full_input_bytes=28711769216,actual_signed_normalized_directions=22,
            all_full_SHA_and_named_coordinate_checks_required=True),
        future_cost_requirements='Use E415 actual VJP677.406sec/22-file stableCPU973.594sec and later E417 reference575.203sec only as timing evidence. Include one new1.248GB map,23 full streams28.71GB,all22 stable adjoints and state/resource cleanup under one explicit inclusive clock. User has already allowed duration; operator records a suitable budget without another minute-based permission question. No automatic retry/follow-on derivative or training.',
        actual_new_parameter_gradient_information_unknown=True,output_span_separation_not_parameter_Jacobian_independence=True,
        maximum_CPU_preparation_seconds=90,parent_seconds=110,CPU_RSS_bytes=2 << 30,
        full_parameter_map_reads=0,new_network_VJPs=0,new_GPU_calls=0,new_parameter_directions=0,
        new_parameter_points=0,new_updates=0,automatic_retries=0,training_authorized=False,
        repeated_duration_confirmation_required=False,new_GPU_run_not_part_of_this_CPU_preparation=True))
    deliver(plan,review,outcome,independent,correction,future,pairs,norm,max(errors),q[1110])


def deliver(plan,review,outcome,independent,correction,future,pairs,norm,max_error,eye_value):
    title = 'E424含眼部原下限的23项输出组合与22真实JVP复核完成'
    pair_error = max(row['maximum_abs_error'] for row in pairs)
    body = '\n'.join(['# E424 含眼部保护的组合输出目标', '',
        '在原保存E346输出上完成唯一一次CPU输出叶子求导，得到23项固定组合的完整输出余切向量。19项独立物理导数从已核验缓存逐位复用，3项新幅度能量按原SO(3)/表情方差公式计算，1项原始眼部坐标使用原mean/std与flat1110；没有替代成min、max或abs指标。', '',
        f'全部11520坐标、23个原物理值、506个独立原子导数/JVP配对、22个组合/JVP配对和286个原始数组通过。最终以标准库直接回读保存NPZ和22份真实捕获独立核验，含Decimal100配对。最大坐标差{max_error:.12g}，最大组合配对差{pair_error:.12g}，沿用原数值规则和科学门限。', '',
        f'实际求导所得眼部坐标分量为{eye_value:.15g}，与上轮解析预测逐位一致；已有22个输出目标在该坐标上都为零，因此原先的输出信息缺口确实进入了新组合。输出种子平方范数为{norm:.15g}，非零。输出空间分离不等于实际参数梯度独立：完整网络回传的范数及已有参数方向之外的信息仍未测量，尚无动作质量改善结论。', '',
        '旧执行器CPU摘要遗留的462项计数字段已用追加说明纠正：完整保存记录包含全部506项，独立重算及23×22完整索引集均通过。原摘要、执行器源码、导数数据和阈值保留不改，没有重跑求导。当前独立验收和交付摘要采用实际506项计数。', '',
        f'CPU工作进程{review["CPU_seconds"]:.3f}秒，父流程{outcome["parent_seconds"]:.3f}秒，预检未求导；两阶段原进程/Job/物理句柄已关闭。没有GPU、网络/参数VJP、求解、参数方向/点、更新、训练或论文正文修改，质量仍147/173。', '',
        '下一步仅CPU准备一张完整网络组合参数图的执行器和成本/停止协议：使用22个真实JVP配对作为主参考，预计需对新图加已有22图共23个文件、28.71GB进行稳定核验，不是分别采23张梯度图。时间由执行器记录，不再为分钟数询问；本CPU准备范围不自动执行新的GPU回传。', ''])
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as handle:
        handle.write(body)
    summary = p.save('execution_summary_20261018_v1.json',dict(
        status='PASS_E424_OUTPUT23_SEED_AND22_REAL_PAIRINGS_ADMITTED',
        CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],
        CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],
        independent_review_binding=independent,count_metadata_addendum_binding=correction,
        output_cotangent_binding=review['output_cotangent_binding'],next_CPU_scope_binding=future,
        CPU_seconds=review['CPU_seconds'],parent_seconds=outcome['parent_seconds'],CPU_output_autograd_calls=1,
        full_output_coordinates_checked=11520,primitive_values_checked=23,primitive_pairs_checked=506,
        real_JVP_pairs_checked=22,original_primal_arrays_verified=286,cached_primitive_adjoints=19,
        uncached_energy_adjoints=3,independent_raw_coordinate_adjoints=1,
        maximum_coordinate_abs_error=max_error,maximum_composite_pair_abs_error=pair_error,
        actual_eye_derivative=eye_value,actual_eye_component_matches_prior_prediction_bitwise=True,
        output_cotangent_squared_norm=norm,original_resources_closed=True,
        original_quality='147/173',actual_new_full_parameter_gradient_unknown=True,
        new_network_VJPs=0,new_GPU_calls=0,new_parameter_directions=0,new_parameter_points=0,
        new_updates=0,actual_LP_calls=0,training_authorized=False,paper_files_edited=False))
    notice = (
        f'> **2026-10-18 {title}**：单次CPU输出AD，19项缓存逐位复用+3新能量+1原眼部坐标；'
        f'11520坐标/23原值/506原子配对/22组合真JVP/286原始数组独立回读通过，最大坐标差{max_error:.3g}。'
        f'实际eye flat1110分量{eye_value:.9g}与原预测逐位一致，输出缺口已进入组合，非参数独立或质量证明。'
        '旧摘要462计数以完整506记录和独立重算追加纠正，未重跑AD、原记录/源码/门限保持。'
        f'CPU{review["CPU_seconds"]:.3f}秒、资源闭，无GPU/网络参数VJP/求解/方向/点/训练/正文修改，质量147/173。'
        '下一仅CPU准备一次完整组合VJP及22稳定配对/23文件28.71GB总成本和停止协议，不自动GPU。'
        f'见[组合输出种子与独立核验]({summary["path"]})。')
    changed = []
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path = ROOT/name
        original = path.read_text('utf8')
        c.require(title not in original,'Unique E424 delivery')
        pos = 0 if name == 'PROGRESS.md' else original.index('\n')+1
        local = notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        addition = '\n'+local+'\n\n'
        if name.endswith('tasks.md'):
            addition += '- [x] P1 完成E424单23项含眼部坐标的输出种子与11520坐标/506原子/22真JVP/286原值独立核验，缓存19+新3能量+1坐标，资源闭；未参数回传或GPU。\n\n'
        path.write_text(original[:pos]+addition+original[pos:],'utf8')
        changed.append(name)
    path = ROOT/'paper-workbench/experiments.md'
    original = path.read_text('utf8')
    c.require('| E-424 |' not in original,'Unique E424 ledger')
    pos = original.index('| E-423 |')
    row = (
        '| E-424 | 含原眼部下限的23项输出组合 | 单CPU输出AD/缓存19+新3能量+1坐标/11520坐标/506原子/22真JVP | '
        f'独立回读通过，眼部实际分量与预测逐位同；CPU{review["CPU_seconds"]:.3f}秒、资源闭 | '
        f'[输出种子与独立复核](../{summary["path"]}) | 输出信息新增非参数独立/质量改善；147/173 | '
        '下一CPU准备单组合参数VJP/22稳定配对/23流28.71GB成本与停止，不自动GPU |\n')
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
    p.save('post_delivery_checks_v1.json',dict(status='PASS_E424_OUTPUT23_AND22_PAIRINGS_DELIVERED',
        summary_binding=summary,workbench_commands=commands,
        operational_bindings=[c.snapshot(path)['binding'] for path in (*changed,'paper-workbench/DASHBOARD.md')],
        sources_and_protected_manuscripts_unchanged=True,
        no_follow_on_parameter_VJP_GPU_solve_or_training=True))
    c.framework_free()
    print(json.dumps(dict(status='PASS_E424_OUTPUT23_AND22_PAIRINGS_DELIVERED',summary=summary,
        primitive_pairs=506,actual_eye_derivative=eye_value,output_norm=math.sqrt(norm))),flush=True)


if __name__ == '__main__':
    main()
