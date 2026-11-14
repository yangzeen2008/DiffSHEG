# -*- coding: utf-8 -*-
"""Publish saved-data attribution and original dual-reference requirements."""
from pathlib import Path
import json,math,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e327_finite_failure_attribution_v1 as p
from assets.experimental_rollout_pair_quality_v1 import profile

def main():
    plan=p.load('CPU_plan_v1.json');a=p.load('author_review_v1.json');o=p.load('actual_outcome_v1.json')
    p.c.require(o['status']=='PASS_CPU_ATTRIBUTION_AND_ORIGINAL_HANDLE_CLOSED' and o['original_process_closed'] and not o['errors'],'Actual CPU case passed and original handle closed')
    p.c.require(a['activity_failures_count']==9 and a['failures_on_active_linear_bound']==8 and sum(a['CFM_regression_categories'].values())==24 and a['CFM_regressions_inherited']+a['CFM_regressions_new']==24,'Every original failure accounted for')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):p.c.verify(row)
    metrics=p.read(plan['inputs']['metrics']['binding']['path'])['metrics'];refs=p.read(plan['inputs']['references']['binding']['path'])['metrics'];base=profile(refs['baseline_B1']);cfm=profile(refs['CFM_proposed_point']);actual=profile(metrics['restored_proposed_point'])
    p.c.require(set(base)==set(cfm)==set(actual) and len(actual)==173,'Exact same original173 metric keys')
    requirements=[]
    for key in sorted(actual):
        threshold=min(base[key],cfm[key]);requirements.append(dict(metric=key,original_B1_value=base[key],original_CFM_value=cfm[key],required_maximum=threshold,current_value=actual[key],current_failure=actual[key]>threshold,scientific_tolerance=0,requirement='value<=min(original_B1,original_CFM)'))
    strict_binding=p.save('dual_reference_quality_requirements_v1.json',dict(status='DERIVED_EXISTING_DUAL_REFERENCE_173_REQUIREMENTS_NOT_A_NEW_GATE',source_binding=p.c.snapshot('assets/finalize_e327_failure_requirements_v1.py')['binding'],original_input_bindings=[plan['inputs'][k]['binding'] for k in ('metrics','references')],metric_count=173,requirements=requirements,
        missing_parameter_covectors_not_implied_available=True,local_linear_prediction_is_not_finite_quality_acceptance=True,scientific_tolerance=0,new_parameter_solutions=0,new_GPU_calls=0,new_updates=0,training_authorized=False))
    dual_fail=sum(x['current_failure'] for x in requirements)
    next_contract=dict(status='CPU_REFORMULATION_REQUIREMENTS_ONLY_NOT_EXECUTION_AUTHORIZATION',existing42_gradient_maps_reusable=True,all42_activity_requirement_binding=a['requirement_binding'],all173_quality_requirement_binding=strict_binding,
        original_references_unchanged=True,original_scientific_tolerance=0,
        known_activity_information=dict(dual_reference_tightened_regions=a['dual_reference_tightened_regions'],face_composite_gradient_derivable_without_GPU=True),
        missing_information=dict(whole_body_amplitude_includes_joints_outside_four_known_limb_groups=True,pose_error_parameter_covectors_missing=True,seam_face_jerk_parameter_covector_missing=True,maximum_angle_parameter_covector_missing=True),
        nonlinear_policy='One saved residual is an endpoint observation, not a certified error bound; a later margin is a prospective design choice requiring fresh finite verification',
        protected_metric_policy='Retain every original173 criterion versus both references, including all currently passing criteria; do not constrain only the present failures',
        existing_ray_shrink_is_not_a_meaningful_linear_fix=True,new_parameter_solution_created=False,new_GPU_batch_authorized=False,training_authorized=False)
    next_binding=p.save('next_CPU_reformulation_requirements_v1.json',next_contract)
    summary=dict(status='PASS_CPU_FAILURE_ATTRIBUTION_AND_DUAL_REFERENCE_REQUIREMENTS',review_binding=p.c.snapshot(p.NS+'/author_review_v1.json')['binding'],outcome_binding=p.c.snapshot(p.NS+'/actual_outcome_v1.json')['binding'],
        failures_accounted=dict(original_activity=9,active_linear_boundary=8,CFM_metrics=24,CFM_inherited=a['CFM_regressions_inherited'],CFM_new=a['CFM_regressions_new'],CFM_new_metric_names=a['new_CFM_regression_metrics']),
        CFM_regression_categories=a['CFM_regression_categories'],regional_CFM_failures_passing_old_activity_gate=a['known_regional_CFM_amplitude_failures_passing_original_B1'],
        tightened_regional_bounds=a['dual_reference_tightened_regions'],candidate_failures_under_dual_activity_requirements=a['candidate_dual_reference_region_failures'],linear_prediction_failures_under_dual_activity_requirements=a['linear_prediction_dual_reference_region_failures'],
        original173_dual_reference_failure_union=dual_fail,all42_endpoint_identities_verified=True,independent_saved_energy_checks=a['raw_energy_parity_checks'],independent_saved_energy_max_error=a['raw_energy_parity_max_error'],independent_nonactivity_checks=a['independent_nonactivity_check_count'],
        existing_correction_ray=a['existing_correction_ray'],original173_requirement_binding=strict_binding,activity_requirement_binding=a['requirement_binding'],next_CPU_requirement_binding=next_binding,
        CPU_seconds=a['CPU_seconds'],parent_seconds=o['whole_seconds'],CPU_peak_RSS_bytes=a['CPU_peak_RSS_bytes'],original_process_closed=True,new_GPU_calls=0,new_parameter_points=0,new_parameter_solutions=0,new_updates=0,training_authorized=False,quality='LOCAL_REGRESSION_STOP',paper_files_edited=False,
        finding='The original42 activity solver used only B1 amplitude-error bounds, whereas finite acceptance also requires the original CFM reference and other metrics. Both reference intersection and unrepresented quality criteria must be accounted for. Eight finite activity failures touched a linear boundary; the ninth exhausted positive predicted slack.')
    binding=p.save('execution_summary_20261018_v1.json',summary);target=binding['path']
    notice=f'> **2026-10-18 E327纯CPU失败归因与双参照要求完成**：9项活动失败已逐项分解，8项在原线性边界；固定修正方向线性步长数值上仅约1。24项CFM退化为12区域幅度+4整体幅度+6姿态+1接缝jerk+1最大角度，其中22项原起点已有、2项新增；10项区域幅度通过旧B1门但未通过CFM门。已保存原两参照交集的42活动要求（22行收紧）及完整173项质量要求，未改变验收标准；168项独立能量与24项非活动指标核对通过。CPU{a["CPU_seconds"]:.3f}秒，进程关闭；无新求解/参数点/GPU/更新/论文修改，质量STOP保持。见[归因与后续约束要求]({target})。'
    changed=[]
    for path in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        f=ROOT/path;text=f.read_text(encoding='utf8');p.c.require('E327纯CPU失败归因与双参照要求完成' not in text,'One current attribution record');pos=0 if path=='PROGRESS.md' else text.index('\n')+1;local=notice.replace(']('+p.NS,'](../'+p.NS) if path.startswith('paper-workbench/') else notice;add='\n'+local+'\n\n'
        if path.endswith('tasks.md'):add+='- [x] P1 纯CPU逐项归因9活动失败与24质量退化，核验保存输出与约束参照，保存原42/173双参照要求；无新点、求解、GPU、训练或论文修改。\n\n'
        f.write_text(text[:pos]+add+text[pos:],encoding='utf8');changed.append(path)
    f=ROOT/'paper-workbench/experiments.md';lines=f.read_text(encoding='utf8').splitlines();p.c.require(not any(x.startswith('| E-327 |') for x in lines),'Unique experiment ID');i=next(i for i,x in enumerate(lines) if x.startswith('|---'))
    lines.insert(i+1,f'| E-327 | E326失败归因与原双参照约束要求 | CPU只读保存端点，未求解或运行模型 | 9活动失败逐项分解；24退化中22继承+2新增，10幅度项通过B1却差于CFM；168能量/24非活动指标核对通过 | [CPU结果与42/173要求](../{target}) | 原验收交集已保存，42活动22行收紧；固定方向无有意义线性缩步余地 | 单点余项非曲率界；尚缺部分质量指标的参数梯度，STOP保持，无新GPU/更新/论文修改 |')
    f.write_text('\n'.join(lines)+'\n',encoding='utf8');changed.append('paper-workbench/experiments.md')
    for row in plan['protected']:p.c.verify(row)
    final=p.save('final_delivery_verification_v1.json',dict(status='PASS_CPU_ATTRIBUTION_REQUIREMENTS_AND_PRESERVATION',source_binding=p.c.snapshot('assets/finalize_e327_failure_requirements_v1.py')['binding'],summary_binding=binding,requirement_bindings=[strict_binding,a['requirement_binding'],next_binding],operational_bindings=[p.c.snapshot(x)['binding'] for x in changed],protected_bindings=[x['binding'] for x in plan['protected']],original_process_closed=True,new_GPU_calls=0,new_parameter_solutions=0,new_updates=0,paper_files_edited=False))
    print(json.dumps(dict(status=summary['status'],binding=final,all173_dual_reference_failures=dual_fail,CFM_categories=a['CFM_regression_categories'])),flush=True)

if __name__=='__main__':main()
