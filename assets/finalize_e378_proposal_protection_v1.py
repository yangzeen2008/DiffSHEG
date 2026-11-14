# -*- coding: utf-8 -*-
"""Deliver complete prospective protection and honest, unmeasured cost alternatives."""
from pathlib import Path
from fractions import Fraction
import json
import subprocess
import sys

ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import compile_e378_proposal_protection_v2 as p
SOURCE='assets/finalize_e378_proposal_protection_v1.py'


def main():
    p.c.framework_free()
    plan,review,outcome=(p.load(x) for x in ('CPU_attribution_plan_v1.json','CPU_attribution_review_v1.json','CPU_outcome_v1.json'))
    clean=outcome['owned_cleanup']
    p.c.require(review['status']=='PASS_E378_COMPLETE_OUTPUT_PROTECTION_CONTRACT_AND_COST_CPU'
        and outcome['status']=='PASS_E378_CPU_ATTRIBUTION_AND_ORIGINAL_RESOURCES_CLOSED' and not outcome['errors']
        and review['CPU_seconds']<90 and outcome['parent_seconds']<110 and review['CPU_peak_RSS_bytes']<2<<30,
        'Bounded CPU-only compiler completed')
    p.c.require(clean['job_empty'] and clean['job_close']['closed'] and clean['popen_close']['physical_handle_closed'] and not clean['failure_facts'],'Original CPU Job and process handle closed')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):p.c.verify(row)
    for b in review['report_bindings']:p.c.require(p.c.snapshot(b['path'])['binding']==b,'Complete frozen contract/cost/replay result binding')
    contract=p.load('prospective_output_protection_contract_v1.json');cost=p.load('response_acquisition_cost_options_v1.json');replay=p.load('two_saved_case_expression_review_v1.json')
    get=lambda key:p.read(plan['inputs'][key]['binding']['path'])
    quality=get('quality');native={r['metric']:r for r in contract['native_guard_rows']};caps={r['metric']:r for r in quality['requirements']}
    p.c.require(len(native)==173 and set(native)==set(caps) and sum(r['currently_passed'] for r in native.values())==147
        and sum(r['current_parameter_derivative_available'] for r in native.values())==28,'All native guards and coverage, not just observed21 failures')
    for key,r in native.items():p.c.require(r['original_native_cap']==r['proposal_required_native_upper']==caps[key]['required_maximum']==min(caps[key]['original_B1_value'],caps[key]['original_CFM_value']) and r['scientific_tolerance']==0,'No new quality caps or tolerances')
    p.c.require(len(contract['canonical42_direct_native_predicates'])==42 and all(native[r['metric']]['original_native_cap']==r['strict_dual_reference_cap'] for r in contract['canonical42_direct_native_predicates']),'All42 direct native amplitude predicates')
    mse=[r for r in native.values() if r['kind']=='native_component_MSE'];amp=[r for r in native.values() if r['kind']=='native_absolute_amplitude_error']
    peak=[r for r in native.values() if r['kind']=='native_maximum_adjacent_angle'];ranges=[r for r in native.values() if r['kind']=='native_absolute_face_extreme_error']
    p.c.require([len(mse),len(amp),len(peak),len(ranges)]==[96,56,15,6],'Original family counts')
    for r in mse:p.c.require(sum((Fraction(t['weight_numerator'],t['weight_denominator']) for t in r['exact_same_anchor_support_terms']),Fraction(0))==1,'Exact rational support weights sum to one')
    atoms=contract['conjunctive_peak_transition_rows'];faces=contract['conjunctive_raw_face_coordinate_rows']
    p.c.require(len(atoms)==2773 and {(r['frame_to'],r['joint_index']) for r in atoms}=={(t,j) for t in range(1,60) for j in range(47)},'Every physical transition once')
    for r in atoms:
        owners={q['metric'] for q in peak if r['frame_to'] in q['committed_endpoints'] and r['joint_index'] in q['group_indices']}
        p.c.require(set(r['native_parent_metrics'])==owners and r['effective_native_angle_cap']==min(native[k]['original_native_cap'] for k in owners),'Each transition effective cap derives from all original parent guards')
    p.c.require(len(faces)==3060 and {(r['frame'],r['channel_index']) for r in faces}=={(t,ch) for t in range(60) for ch in range(51)}
        and contract['raw_face_lower_and_upper_inequality_count']==6120,'Every raw face coordinate has both bounds')
    original_floors=get('full_floors');oldfloor={(r['frame'],r['channel_index']):r for r in original_floors['all_lower_floor_records']}
    embedded=0
    for r in faces:
        p.c.require(r['effective_raw_lower']==max(q['raw_bound'] for q in r['lower_lineage']) and r['effective_raw_upper']==min(q['raw_bound'] for q in r['upper_lineage']),'Raw bounds have explicit original lineage')
        entries=[q for q in r['lower_lineage'] if q['native_parent']=='existing1440_physical_lower_floor']
        if entries:
            p.c.require((r['frame'],r['channel_index']) in oldfloor and len(entries)==1 and entries[0]['raw_bound']==original_floors['required_raw_floor'],'Existing physical floor unchanged');embedded+=1
    p.c.require(embedded==1440 and contract['original1440_other_face_floor_records']==original_floors['all_lower_floor_records'] and len(contract['existential_range_obligations'])==7,'Original1440 floors plus six native existential clauses and original upper obligation')
    p.c.require(len(contract['MSE_same_anchor_basis'])==64 and len(set(contract['MSE_same_anchor_basis']))==64
        and len(contract['amplitude_energy_same_anchor_basis'])==49 and len(set(contract['amplitude_energy_same_anchor_basis']))==49,'Canonical algebraic primitives, no minimum-rank claim')
    native_basis=cost['sufficient_local_native_basis'];jvp=cost['restricted20_direction_output_JVP_option'];N=156042224
    p.c.require(native_basis['conditional_additional_VJPs']==45+48+8+4==105 and native_basis['all_active_extrema_unique_and_abs_sign_nonzero']
        and native_basis['conditional_full_export_bytes']==105*N*8 and cost['naive_native_full_exports_bytes']==145*N*8,
        'Conditional current-active native response cost dimensions independently checked')
    p.c.require(jvp['output_response_Float64_bytes']==20*60*192*8==1843200
        and jvp['existing_parameter_direction_input_bytes']==20*N*8
        and not jvp['real_model_JVP_executor_implemented'] and not jvp['real_complete_reference_JVP_support_verified'] and not jvp['runtime_or_peak_memory_measured']
        and cost['no_route_selected_no_batch_size_or_runtime_fixed'],'JVP is an unverified candidate route, not a promised runtime or ready executor')
    p.c.require([r['actual_parameter_VJPs'] for r in cost['historical_actual_VJP_complete_case_records']]==[1,2,1],'Historical mixed cases not falsely labelled per-VJP marginal cost')
    p.c.require(len(replay['cases'])==2 and len(replay['MSE_identity_checks'])==192 and len(replay['face_energy_identity_checks'])==14,'Both saved physical cases and exact bookkeeping independently reviewed')
    before,after=replay['cases'];p.c.require(before['point']=='anchor_E346' and after['point']=='fixed_candidate'
        and not before['violated_peak_atoms'] and not before['violated_face_lower_atoms']
        and len(after['violated_peak_atoms'])==1 and len(after['failed_peak_native_metrics'])==4 and len(after['violated_face_lower_atoms'])==1
        and not after['violated_face_upper_atoms'] and not after['failed_existential_obligations'],'Actual previous violation locations preserved by the structural expansion')
    failed=get('prior_CPU_compilation_stop');p.c.require(failed['status']=='E378_CPU_ATTRIBUTION_STOP_NO_RETRY' and failed['owned_cleanup']['job_empty'] and failed['owned_cleanup']['popen_close']['physical_handle_closed'],'Earlier CPU cost-label failure preserved and original resources closed')
    need=p.save('next_CPU_directional_response_feasibility_requirements_v1.json',dict(
        status='CPU_ONLY_REAL_COMPLETE_REFERENCE_DIRECTIONAL_RESPONSE_FEASIBILITY_AUDIT_NEXT',
        prospective_protection_binding=p.c.snapshot(p.NS+'/prospective_output_protection_contract_v1.json')['binding'],
        cost_options_binding=p.c.snapshot(p.NS+'/response_acquisition_cost_options_v1.json')['binding'],
        next_scope='Audit the actual frozen E9 complete-reference four-window rollout for a possible20-direction output-response/JVP executor: functional temporary state, generated-prefix dependency, attention/autograd operators, randomness and restoration, directional input streaming, duality with all existing28 current covectors, output serialization and owned-stop budget. CPU source/API audit and executor preparation only; do not execute the network, request new parameter VJPs, select coefficients/margins, claim JVP compatibility or start GPU. If direct forward-AD is unsupported, record the real blocker before proposing any alternative with measured costs.',
        original_all173_42_1440_upper_still_mandatory=True,current20_span_feasibility_unknown=True,
        no_new_model_calls_or_GPU_or_gradients_or_solve_authorized=True,no_safe_radius_or_runtime_inferred=True,
        training_authorized=False,sealed_holdout_authorized=False))
    summary=dict(status='PASS_E378_COMPLETE_OUTPUT_PROTECTION_AND_COST_CONTRACT_CPU_DELIVERED',
        report_bindings=review['report_bindings'],CPU_review_binding=p.c.snapshot(p.NS+'/CPU_attribution_review_v1.json')['binding'],
        CPU_outcome_binding=p.c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],prior_technical_CPU_stop_binding=plan['inputs']['prior_CPU_compilation_stop']['binding'],
        CPU_seconds=review['CPU_seconds'],parent_seconds=outcome['parent_seconds'],CPU_peak_RSS_bytes=review['CPU_peak_RSS_bytes'],
        original_native_caps=173,original_passing_caps=147,original_canonical_regions=42,component_metrics=96,amplitude_metrics=56,peak_metrics=15,face_extreme_metrics=6,
        physical_peak_transitions=2773,raw_face_coordinates=3060,raw_face_lower_upper_inequalities=6120,original1440_floors_explicitly_retained=True,
        native_extreme_existential_clauses=6,existing_original_upper_obligation_retained=True,no_existential_witness_selected=True,
        current_available_parameter_metric_derivatives=28,remaining_missing_current_native_derivatives=145,
        conditional_local_native_sufficient_additional_VJPs=105,conditional_local_native_full_export_bytes=105*N*8,
        local_active_scalar_shortcut_does_not_cover_branch_switches_or_every_atomic_row=True,
        alternative_restricted_basis_JVPs=20,alternative_output_response_bytes=1843200,existing_direction_input_bytes=20*N*8,
        real_model_JVP_support_unverified=True,real_JVP_runtime_and_memory_unmeasured=True,route_not_selected=True,
        all_existing28_adjoint_checks_required_before_response_admission=True,
        two_actual_saved_case_profiles_reproduced_exactly=True,missing_response_coefficients_not_constructed_or_zero_filled=True,
        prospective_proposal_is_not_executable_or_proven_feasible=True,no_new_candidate_or_improvement_claim=True,
        current_rejected_case_quality=dict(passed_metrics=146,total_metrics=173,passed_regions=31,total_regions=42,passed_floors=1439,total_floors=1440),
        next_CPU_requirements_binding=need,original_CPU_resources_closed=True,new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,new_solves=0,new_parameter_points=0,new_updates=0,
        training_authorized=False,paper_files_edited=False,quality='LOCAL_REGRESSION_STOP')
    binding=p.save('execution_summary_20261018_v1.json',summary);target=binding['path']
    notice=(f'> **2026-10-18 E378完整提案保护表达式与成本CPU契约完成**：原173严格门全部保留（96误差/56强度/15峰值/6面部范围），含147原通过门及42直接原生区域；峰值展开2773关节过渡，面部3060坐标6120上下界，原1440物理下限及存在上界明确保留，6原生存在谓词不自动指定单一见证。'
        '两真实保存输出精确复现；192误差支持恒等式/14面部能量恒等式复核，原候选同一峰值事件触发4别名和单眼格越界保持。64误差支持+49强度能量为充分代数基（非最小性结论），当前活跃峰值8/极值4仅局部复用；缺145参数导数的充分局部方案需105额外回传/131075468160字节导出，不能保护全部换分支原子约束。'
        '20既有单位方向输出响应仅需1843200字节矩阵、仍须读24966755840字节方向输入，但真实完整模型JVP执行器/兼容性/耗时/内存未证，不能拿历史VJP时长估JVP；历史1/2/1回传批次口径已核清，旧CPU停止记录保留。'
        f'CPU{review["CPU_seconds"]:.3f}秒，原CPU Job/句柄关闭；未采响应、未选路线/预算/新余量/系数，未知响应不填零，不称可行、安全或质量改善。'
        '下一仅CPU审计真实完整rollout的方向响应可行性/算子/恢复和流式成本，任何GPU、真实网络调用、导数、新点、求解、训练或论文修改均未授权。'
        f'见[完整保护与成本契约]({target})。')
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        f=ROOT/name;text=f.read_text('utf8');p.c.require('E378完整提案保护表达式与成本CPU契约完成' not in text,'Unique CPU protection/cost publication')
        pos=0 if name=='PROGRESS.md' else text.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        add='\n'+local+'\n\n'
        if name.endswith('tasks.md'):add+='- [x] P1 完成E378完整173门提案保护表达式/2773角度过渡/3060面部坐标与存在谓词、真实输出复核及响应采集成本契约；无模型调用、导数或求解。\n\n'
        f.write_text(text[:pos]+add+text[pos:],'utf8');changed.append(name)
    f=ROOT/'paper-workbench/experiments.md';text=f.read_text('utf8');p.c.require('| E-378 |' not in text,'Unique protection contract row');pos=text.index('| E-377 |')
    row=(f'| E-378 | 完整提案输出保护与响应成本CPU契约 | 原173/42/1440/上界，2773角度过渡、3060面部坐标 | 两真实输出/192支持/14能量恒等式复核；局部105回传131GB，20方向响应矩阵1.84MB但真实JVP未证 | [完整保护与成本](../{target}) | 未选路线/未知响应不填零；无可行性或有限步安全保证 | CPU{review["CPU_seconds"]:.3f}秒；无GPU/模型调用/导数/新点/求解/训练/论文修改 |\n')
    f.write_text(text[:pos]+row+text[pos:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        r=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr));p.c.require(r.returncode==0,'Workbench update/check passed')
    p.c.require('27 open / 365 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'One protection/cost task delivered, no broken links')
    p.c.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks'],'Only existing warnings')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):p.c.verify(row)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E378_COMPLETE_PROPOSAL_PROTECTION_AND_COST_DELIVERED_CPU_ONLY',summary_binding=binding,
        finalizer_binding=p.c.snapshot(SOURCE)['binding'],workbench_commands=commands,operational_bindings=[p.c.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],
        all_frozen_sources_inputs_and_protected_files_unchanged=True,original_CPU_resources_closed=True,no_new_GPU_model_derivative_or_solve=True,training_authorized=False,paper_files_edited=False))
    print(json.dumps(dict(status=summary['status'],binding=receipt,CPU_seconds=review['CPU_seconds'])),flush=True)


if __name__=='__main__':main()
