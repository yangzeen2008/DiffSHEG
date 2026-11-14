# coding: utf-8
"""Publish the single deterministic repair; local passage never admits a model."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D
import json,math,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e452_one_coordinate_floor_v1 as p
from assets.finalize_e431_screen23_v1 import closed
c=p.c;SOURCE='assets/finalize_e452_one_coordinate_floor_v1.py'

def main():
    c.framework_free();plan=p.load('CPU_plan_v1.json');review=p.load('CPU_review_v1.json');out=p.load('CPU_outcome_v1.json');scope=p.read(p.SCOPE)
    c.require(review['status']=='PASS_E452_ONE_REPAIR_AND_EXACT_REVIEW_COMPLETED' and out['status']=='PASS_E452_CPU_AND_RESOURCES_CLOSED' and not out['errors'] and closed(out['owned_cleanup']),'One repair completed and original worker/Job/physical handles closed')
    c.require(review['CPU_seconds']<180 and out['parent_seconds']<210 and review['CPU_peak_RSS_bytes']<2<<30,'Original frozen budgets')
    c.require(review['new_coefficients']==review['changed_coefficient_count']==1 and review['automatic_retries']==0 and review['parameter_map_open_attempts']==[],'Single coefficient construction, no retry or parameter-map read')
    for key in ['new_solver_calls','new_proxy_points','new_parameter_points','new_Gram_constructions','new_GPU_calls','new_AD_calls','new_updates']:c.require(review[key]==0,'No new solve, proxy, parameter tensor, GPU or training')
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap)
    for key in ['candidate_binding','exact_review_binding']:
        b=review[key];c.require(c.snapshot(b['path'])['binding']==b,'Actual archived candidate/exact result SHA')
    candidate=p.read(review['candidate_binding']['path']);exact=p.read(review['exact_review_binding']['path']);original=p.read(scope['selected_solver_outcome_binding']['path']);diagnosis=p.read(scope['audit_diagnosis_binding']['path']);metadata=candidate['construction']
    xs=candidate['coefficients'];old=original['selected_coefficients'];changed=[j for j,(a,b) in enumerate(zip(old,xs)) if a!=b]
    c.require(len(xs)==len(old)==23 and changed==[1] and xs==exact['coefficients'] and all(math.isfinite(v) for v in xs),'One named changed coordinate at exactly the archived point')
    response=diagnosis['original_response_row'];sigma=diagnosis['fixed_coefficient_sigma'];j=changed[0]
    c.require(j==scope['coordinate_index'] and sigma==.015625 and metadata['bound_relaxed'] is False and metadata['margin_added']==0 and metadata['solver_calls']==0,'Immutable scale/bound, no margin or optimizer')
    # Recompute the returned point, not the executor threshold: the affine raw
    # value must equal old exact raw plus the single exact response increment.
    old_value=F(int(diagnosis['exact_raw_value']['numerator']),int(diagnosis['exact_raw_value']['denominator']))
    lower=F(int(diagnosis['exact_lower_bound']['numerator']),int(diagnosis['exact_lower_bound']['denominator']))
    increment=F(xs[j])-F(old[j]);actual_value=F(diagnosis['affine_base'])+sum((F(v)*F(x) for v,x in zip(response,xs)),F(0))
    c.require(actual_value==old_value+F(response[j])*increment and actual_value>=lower and old_value<lower,'Independent exact affine increment and old/new floor decisions')
    selected_z=metadata['new_z'];c.require(F(xs[j])==F(selected_z)*F(sigma) and selected_z==xs[j]/sigma,'Original binary coefficient conversion')
    toward_old=math.nextafter(selected_z,math.inf if old[j]>xs[j] else -math.inf)
    adjacent_value=actual_value+F(response[j])*F(sigma)*(F(toward_old)-F(selected_z))
    c.require(adjacent_value<lower,'Independent adjacent-float proof of boundary rounding; no new candidate constructed')
    c.require(p.preparation.fraction(actual_value-lower)==metadata['exact_remaining_floor_slack'],'Saved exact remaining floor slack')
    c.require(exact['full11970_sides_checked'] and exact['scientific_tolerance']==0 and exact['modeled_squared_rows']==83 and exact['unknown_squared_curvature_rows']==2842 and exact['raw_face_affine_rows']==3060,'Full original83 model and zero scientific tolerance')
    c.require(len(exact['all173_surrogate_native_guards'])==173 and len(exact['canonical42_surrogate'])==42 and len(exact['all_OR_groups'])==7 and exact['OR_alternatives_checked']==13680,'Complete original native/canonical/OR coverage')
    passed=exact['exact_mixed_surrogate_passed']
    c.require(passed==review['exact_mixed_surrogate_passed'] and len(exact['violations'])==review['exact_failed_sides'],'One actual scientific result, not execution-success substitution')
    if passed:
        c.require(not exact['violations'] and not exact['negative_unmodeled_affine_energies'] and all(g['exact_real_mixed_surrogate_passed'] for g in exact['all173_surrogate_native_guards']) and all(g['mixed_surrogate_passed'] for g in exact['canonical42_surrogate']) and all(g['passed'] for g in exact['all_OR_groups']) and exact['passed_exact_floor1440']==1440,'Every original local guard passed')
    proof=p.save('independent_single_coordinate_boundary_proof_v1.json',dict(status='PASS_RETURNED_COORDINATE_AND_DIRECTED_ROUNDING_PROOF',changed_indices=changed,coefficient_increment_exact=p.preparation.fraction(increment),old_raw_value_exact=p.preparation.fraction(old_value),returned_raw_value_exact=p.preparation.fraction(actual_value),unchanged_lower_bound_exact=p.preparation.fraction(lower),returned_floor_slack_exact=p.preparation.fraction(actual_value-lower),adjacent_z_toward_original= toward_old,adjacent_floor_slack_exact=p.preparation.fraction(adjacent_value-lower),nearest_feasible_binary64_coordinate_only=True,not_global_minimum_distance_claim=True,new_coefficients=0,new_solver_calls=0,not_independent_full83_review=True))
    comparison=p.save('original_to_one_repair_comparison_v1.json',dict(status='LOCAL83_SURROGATE_PASSED_ONLY' if passed else 'SINGLE_REPAIR_REJECTED_NO_RETRY',old_candidate_binding=scope['selected_solver_outcome_binding'],new_candidate_binding=review['candidate_binding'],old_exact_failed_sides=1,new_exact_failed_sides=len(exact['violations']),old_native173_passed=172,new_native173_passed=exact['passed_surrogate_native173'],old_canonical42_passed=42,new_canonical42_passed=exact['passed_surrogate_canonical42'],old_floor1440_passed=1439,new_floor1440_passed=exact['passed_exact_floor1440'],remaining_violations=exact['violations'],changed_coordinate_count=1,coefficient_increment_float=float(increment),real_quality='147/173',real_quality_reevaluated=False))
    common={key:scope[key] for key in ['actual83_model_binding','existing69_factor_binding','new14_factor_binding','original_full_model_binding','original_full_arrays_binding','original_scale_plan_binding','original_scale_arrays_binding']}
    common.update(selected_candidate_binding=review['candidate_binding'],selected_exact_review_binding=review['exact_review_binding'],selected_CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],selected_CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],boundary_proof_binding=proof,comparison_binding=comparison,starting_solver_outcome_binding=scope['selected_solver_outcome_binding'],starting_checkpoint_binding=scope['selected_checkpoint_binding'],original_audit_binding=scope['audit_review_binding'])
    next_name='next_CPU_independent_repair_review_scope_v1.json' if passed else 'next_CPU_failed_repair_audit_scope_v1.json'
    next_text=('Read-only independent CPU exact review of exactly the one E452 archived coefficient vector; never reconstruct or adjust a new vector. Recompute all83 factor energies and remaining5902 affine primitives using independently coded exact fractions and all original11970 sides,173 native guards,42 canonical,1440 floors,7OR/13680 alternatives. Verify original coefficient1 directed rounding from immutable E449 start, unchanged sigma/bounds, source hashes and archived resource closure. Do not reuse E450/E451 fixed-point values or factor derivatives as new-point values. If independently all pass, prepare ONE subsequent physical saved-output proxy construction from original anchor and23 genuine stored output JVPs, with original Float64 physical/native metrics and all original guards; do not generate that proxy in this stage. No coefficient/direction changes or alternate point, objective/LP/QP solve, scans/Gram/Hessian, parameter-map/tensor/network/GPU/AD/update/training/holdout or automatic later execution. Local exact passage does not establish Float64 physical feasibility, real network quality, full curvature or parameter admission. Original quality147/173 remains not reevaluated.' if passed else 'Read-only CPU audit of this single failed E452 repair and exact changed guards at the archived coefficient vector. No new coefficients, direction, alternate coordinate, solver, margin/radius scan or retry; no proxy/parameter/GPU/AD/update/training/holdout. Preserve all original bounds and rejected point. Prepare only a bounded next step from the actual failure evidence.')
    future=p.save(next_name,dict(status='PREPARED_READ_ONLY_INDEPENDENT_E452_REVIEW' if passed else 'PREPARED_FAILED_REPAIR_READ_ONLY_AUDIT',**common,scope=next_text,worker_seconds=180,parent_seconds=210,CPU_RSS_bytes=2<<30,new_solver_calls=0,new_coefficients=0,new_proxy_points=0,new_parameter_points=0,new_Gram_constructions=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,automatic_retries=0,training_authorized=False))
    gate='局部83因子混合代理全部原约束通过；真实网络尚未验收' if passed else '单坐标修补仍未通过，候选拒绝；不自动尝试其他坐标'
    next_label='下一在CPU独立重算该唯一存档点；通过后只准备物理输出代理，不自动生成代理。' if passed else '下一只在CPU审查此次失败守卫，不自动修补或重新求解。'
    text='\n'.join(['# E452 一次单系数精确边界修补及完整复核','',
        '**'+gate+'。**','',
        f'- 只执行预先固定的坐标1修补一次：其余22个系数不动，系数增量{float(increment):.12g}。用原始眼部下限的精确分数阈值和一次定向相邻浮点取整，没有优化器、备用坐标、额外余量或重试。',
        f'- 修补后raw_face/27/11精确下限余量{float(actual_value-lower):.12g}；向原点方向的相邻浮点仍失败，独立精确增量证明与档案相符。这仅证明该坐标上的边界取整，不代表全局最短参数距离。该余量很薄，不能据此保证后续Float64物理输出复核通过。',
        f'- 实际完整11970侧的精确失败1→{len(exact["violations"])}；局部代理原生指标172/173→{exact["passed_surrogate_native173"]}/173，区域{exact["passed_surrogate_canonical42"]}/42，下限1439/1440→{exact["passed_exact_floor1440"]}/1440，OR{review["OR_groups_passed"]}/7，全部13680候选均检查。83已建模平方量、2842未建模曲率仿射平方量、3060原始表情仿射量未替换；科学容差仍为0。',
        f'- 原CPU执行{review["CPU_seconds"]:.3f}秒，父监督{out["parent_seconds"]:.3f}秒，峰值RSS{review["CPU_peak_RSS_bytes"]}字节；原进程、Job和物理句柄均已关闭。',
        '- 本轮的独立证明覆盖单坐标构造/原界/相邻浮点；完整83因子结果仍需下一阶段用独立实现复核，不能把同一精确内核的输出称为独立全量复核。',
        '- 没有构造物理输出代理、真实参数点或真实网络输出；没有GPU、AD、训练。真实质量仍147/173、未重测；论文正文未修改。','',next_label,''])
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write(text)
    summary=p.save('execution_summary_20261019_v1.json',dict(status='E452_ONE_COORDINATE_EXACT83_LOCAL_GATES_PASSED_ONLY' if passed else 'E452_SINGLE_REPAIR_STILL_REJECTED',CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],candidate_binding=review['candidate_binding'],exact_review_binding=review['exact_review_binding'],independent_boundary_proof_binding=proof,comparison_binding=comparison,next_CPU_scope_binding=future,readable_result_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],exact_surrogate_passed=passed,exact_failed_sides=len(exact['violations']),full_independent83_review_completed=False,original_process_exited=True,new_coefficients=1,changed_coordinate_count=1,new_solver_calls=0,new_GPU_calls=0,new_updates=0,real_parameter_admitted=False,real_quality_reevaluated=False,real_quality='147/173',paper_files_edited=False))
    notice=f'> **2026-10-19 E452一次CPU单系数精确修补完成**：只改原坐标1，{review["CPU_seconds"]:.3f}秒，精确失败1→{len(exact["violations"])}侧；完整11970侧、局部代理{exact["passed_surrogate_native173"]}/173、{exact["passed_surrogate_canonical42"]}/42、{exact["passed_exact_floor1440"]}/1440及{review["OR_groups_passed"]}/7 OR通过。{gate}；没有优化器/重试/物理代理/参数点/GPU/训练，资源闭，真实147/173未重测。{next_label}见[单系数修补与全约束结果](logs/e452_one_coordinate_floor_20261019/result_summary_zh.md)。'
    changed_files=[]
    for name in ['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md']:
        file=ROOT/name;body=file.read_text('utf8');c.require('E452一次CPU单系数精确修补完成' not in body,'Unique delivery');pos=0 if name=='PROGRESS.md' else body.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        file.write_text(body[:pos]+'\n'+local+'\n\n'+body[pos:],'utf8');changed_files.append(name)
    file=ROOT/'paper-workbench/experiments.md';body=file.read_text('utf8');c.require('| E-452 |' not in body,'Unique ledger');pos=body.index('| E-451 |')
    row=f'| E-452 | 一次单系数CPU精确修补及全部原约束检查 | 11970侧/173/42/1440/7OR，改坐标1一次 | 精确失败1→{len(exact["violations"])}；局部代理通过={passed}；CPU{review["CPU_seconds"]:.3f}秒、资源闭 | [修补与完整结果](../logs/e452_one_coordinate_floor_20261019/result_summary_zh.md) | 局部模型通过非物理/网络准入；真实147/173未重测 | {next_label} |\n'
    file.write_text(body[:pos]+row+body[pos:],'utf8');changed_files.append('paper-workbench/experiments.md');commands=[]
    for action in ['update','check']:
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(result.returncode==0,'Workbench update/check');commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken workbench links')
    diff=subprocess.run(['git','diff','--check','--']+changed_files+['paper-workbench/DASHBOARD.md'],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(diff.returncode==0,'Scoped whitespace check')
    for source in [p.SOURCE,SOURCE]:compile((ROOT/source).read_bytes(),source,'exec')
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E452_ACTUAL_REPAIR_RESULT_AND_NEXT_INDEPENDENT_SCOPE_DELIVERED',summary_binding=summary,finalizer_binding=c.snapshot(SOURCE)['binding'],workbench_commands=commands,scoped_git_diff_check=dict(returncode=diff.returncode,stdout=diff.stdout,stderr=diff.stderr),operational_bindings=[c.snapshot(n)['binding'] for n in changed_files+['paper-workbench/DASHBOARD.md']],prior_runs_models_factors_original_coefficients_STOP_records_manuscripts_unchanged=True,no_automatic_retry_or_later_execution=True))
    c.framework_free();print(json.dumps(dict(status='E452_DELIVERED',local_exact_passed=passed,receipt=receipt)),flush=True)

if __name__=='__main__':main()
