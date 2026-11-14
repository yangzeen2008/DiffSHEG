# coding: utf-8
"""Publish the unsuccessful single local proposal without a feasibility claim."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import review_e439_returned_correction_v1 as p
from assets.finalize_e431_screen23_v1 import closed
c=p.c;SOURCE='assets/finalize_e439_returned_correction_v1.py'

def main():
    c.framework_free();plan=p.load('CPU_plan_v1.json');r=p.load('CPU_review_v1.json');out=p.load('CPU_outcome_v1.json');solver=p.proposal.load('actual_solver_result_v1.json');actual=p.proposal.load('actual_CPU_review_v1.json');actual_out=p.proposal.load('actual_CPU_outcome_v1.json')
    c.require(out['status']=='PASS_E439_REVIEW_AND_RESOURCES_CLOSED' and not out['errors'] and r['status']=='PASS_E439_ONE_RETURNED_LOCAL_PROPOSAL_INDEPENDENTLY_REVIEWED' and actual_out['status']=='PASS_E438_CPU_AND_RESOURCES_CLOSED' and not actual_out['errors'] and actual['solver_calls']==solver['solver_calls']==1 and r['new_solver_calls']==0,'One original proposal and complete independent readback')
    c.require(solver['seconds']<120 and actual['CPU_seconds']<180 and actual_out['parent_seconds']<210 and r['CPU_seconds']<180 and out['parent_seconds']<210 and actual['CPU_peak_RSS_bytes']<2<<30 and r['CPU_peak_RSS_bytes']<2<<30,'Fixed resources respected')
    exits=[closed(actual_out['owned_cleanup']),closed(out['owned_cleanup'])];c.require(all(exits),'Both original worker processes gone and resources closed')
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row)
    for key in ('old_vs_returned_profile_binding','returned_gradient_binding','returned_coefficients_binding','exact_review_binding'):
        b=r[key];c.require(c.snapshot(b['path'])['binding']==b,'Durable actual input/output SHA')
    profile=p.read(r['old_vs_returned_profile_binding']['path']);oldmax=max(x['old_fixed_scale_excess'] for x in profile['rows']);newmax=max(x['returned_fixed_scale_excess'] for x in profile['rows']);dominant=sorted([x for x in profile['rows'] if x['returned_failed']],key=lambda x:x['returned_fixed_scale_excess'],reverse=True)
    c.require(not solver['success'] and solver['status']==8 and not r['exact_surrogate_passed'] and r['exact_failed_sides']==27 and r['OR_groups_passed']==7,'Observed local solver failure and independent rejection, no exact admission')
    oldscope=p.read(p.proposal.SCOPE);model_binding=oldscope['original_full_model_binding'];arrays_binding=oldscope['original_full_arrays_binding']
    next_scope=p.save('next_CPU_local_failure_audit_scope_v1.json',dict(status='PREPARED_READ_ONLY_LOCAL_FAILURE_AND_MODEL_LIMIT_AUDIT',original_problem_plan_binding=c.snapshot(p.proposal.NS+'/CPU_plan_v1.json')['binding'],original_full_model_binding=model_binding,original_full_arrays_binding=arrays_binding,actual69_model_binding=oldscope['actual69_model_binding'],actual69_factors_binding=oldscope['actual69_factor_binding'],initial_coefficients_binding=oldscope['original23_coefficients_binding'],returned_coefficients_binding=r['returned_coefficients_binding'],independent_exact_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],bound_comparison_binding=r['old_vs_returned_profile_binding'],returned_factor_gradient_binding=r['returned_gradient_binding'],scope='Read-only CPU audit of the SAME initial and returned23 vectors and single SLSQP status8, with all original constraints/scales unchanged. Trace dominant modeled bound debts, the9 unmodeled affine positivity violations, positive lower-energy constraints, raw floor and dynamic OR; distinguish endpoint improvement from feasibility. Use existing analytic factors/gradients and source to check coefficient-unit/row-scaling/constraint signs, objective versus feasibility pressure, endpoint derivative consistency and any evidence of conflicting local conditions. Do not attribute status8 to a unique cause without evidence or infer global/physical infeasibility, necessity of new GPU gradients, or model-quality change. The strongest normalized remaining failures are modeled rows, so do not assume removing the9 affine positivity planes repairs the result. Determine the smallest defensible next CPU preparation only; no alternative solver call, QP/LP/linear solve, certificate/support search, changed coefficients, full/partial output proxy or parameter point, margin/radius/step/witness scan, new Gram/Hessian, curvature fit, parameter-map read, AD/GPU/network/update/training/holdout. Preserve the original failed run and all11970 physical sides/173 native/42 canonical/1440 floors/7OR13680; no dropped/relaxed constraints or clipping. No automatic retries or subsequent execution.',worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,new_solver_calls=0,new_coefficients=0,new_proxy_points=0,new_parameter_points=0,new_Gram_constructions=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,automatic_retries=0,training_authorized=False))
    lines=['# E439 单次CPU曲率修正未得到可行候选','',
        '**本次局部求解未成功；没有通过精确验收的新候选。原运行及独立复核已完整保存。**','',
        f'SLSQP实际调用1次，{solver["iterations"]}次迭代、耗时{solver["seconds"]:.3f}秒，status={solver["status"]}：{solver["message"]}。没有重试、额外求解、换参数或放宽科学界值。','',
        '唯一返回的23系数向量经第二套无框架有理计算复核：11970个混合代理侧中27侧失败，7组OR/13680候选全部通过；173项混合代理原生守卫、42区域和1440下限也全部重新检查。148/173、32/42和1439/1440属于本次混合代理数值，不能记为真实模型质量。','',
        f'同一冻结局部模型里，原失败26侧、返回27侧；20侧持续失败、6侧转好、7侧新增失败。最大固定缩放违反量{oldmax:.9g}→{newmax:.9g}，但减少不等于可行，也不是质量分数。',
        '剩余最大违反项是已建模的手指姿态和幅度条件；其后仍有9个未建模能量的负仿射预测及其他下界。不能只把失败归因于这9个非负切平面，更不能据此删除它们或宣称真实网络无解。','',
        '独立复核还在返回系数处重算1587个因子导数，与已验收的二次系数诊断一致。当前没有证据把status8唯一归因于某个实现错误，也没有取得局部或全局不可行证书。','',
        f'原求解及精确复核CPU{actual["CPU_seconds"]:.3f}秒、父监督{actual_out["parent_seconds"]:.3f}秒；独立复核CPU{r["CPU_seconds"]:.3f}秒、父监督{out["parent_seconds"]:.3f}秒，两批原进程/Job/物理句柄均关闭。','',
        '本轮仅保存求解器返回系数，没有构造输出代理、参数张量或真实参数点；无GPU/网络/AD/训练。真实质量147/173未重测，论文正文未修改。','',
        '下一步只CPU审查同一初始/返回向量的局部失败来源和模型限制，再选择最小后续准备；不自动重跑求解或新增GPU实验。','',
        '| 返回向量的主要混合代理超界 | 原单位超界 | 固定缩放超界 | 已建曲率模型 |','|---|---:|---:|---|']
    for row in dominant[:10]:lines.append(f'| {row["key"]} | {row["returned_excess"]:.10g} | {row["returned_fixed_scale_excess"]:.10g} | {row["modeled_factor_row"]} |')
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines)+'\n')
    summary=p.save('execution_summary_20261019_v1.json',dict(status='E439_SINGLE_LOCAL_PROPOSAL_NOT_ADMITTED_INDEPENDENT_REVIEW_COMPLETE',original_solver_result_binding=r['returned_coefficients_binding'],original_solver_review_binding=c.snapshot(p.proposal.NS+'/actual_CPU_review_v1.json')['binding'],original_solver_outcome_binding=c.snapshot(p.proposal.NS+'/actual_CPU_outcome_v1.json')['binding'],independent_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],independent_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],initial_vs_returned_binding=r['old_vs_returned_profile_binding'],next_CPU_scope_binding=next_scope,readable_result_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],actual_solver_calls=1,solver_success=False,solver_status=8,exact_mixed_surrogate_passed=False,returned_exact_failed_sides=27,returned_OR_groups_passed=7,new_returned_coefficient_vectors=1,new_accepted_candidates=0,infeasibility_certificate_obtained=False,root_cause_not_uniquely_identified=True,original_quality='147/173',real_quality_reevaluated=False,original_process_exits=exits,new_proxy_points=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,training_authorized=False,paper_files_edited=False))
    notice=('> **2026-10-19 E439单次CPU曲率修正未得到可行候选，独立复核完成**：实际SLSQP1次/15迭代/6.015秒，status8线搜索失败；唯一返回系数经11970精确侧/173混合守卫/42/1440/7OR13680独立复核，27侧失败、7OR全通过，无准入候选。固定缩放最大违反量0.014714→0.004864仍未可行，主导剩余项为已建模手指姿态/幅度；不能只归咎9负仿射项或声称真实无解。1587返回点因子导数核对通过、两批资源闭，未重试/生成代理或参数点/GPU/训练，真实质量147/173未重测。下一只CPU审查局部失败来源和模型限制。见[本次失败及独立证据](logs/e439_returned_correction_review_20261019/result_summary_zh.md)。')
    changed=[]
    for name in ['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md']:
        path=ROOT/name;body=path.read_text('utf8');c.require('E439单次CPU曲率修正未得到可行候选' not in body,'Unique delivery');pos=0 if name=='PROGRESS.md' else body.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        path.write_text(body[:pos]+'\n'+local+'\n\n'+body[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';body=path.read_text('utf8');c.require('| E-439 |' not in body,'Unique ledger');pos=body.index('| E-438 |')
    row='| E-439 | 单次混合曲率CPU修正 | SLSQP1次/status8/唯一返回系数完整精确独立复核 | 27侧失败、无准入候选；1587返回因子导数通过、资源闭 | [未成功结果与证据](../logs/e439_returned_correction_review_20261019/result_summary_zh.md) | 非不可行证书；真实质量147/173未重测，无代理/参数点/GPU/训练 | 下一只CPU局部失败来源和模型限制审查，不重试 |\n'
    path.write_text(body[:pos]+row+body[pos:],'utf8');changed.append('paper-workbench/experiments.md');commands=[]
    for action in ['update','check']:
        res=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        c.require(res.returncode==0,'Workbench update/check');commands.append(dict(action=action,returncode=res.returncode,stdout=res.stdout,stderr=res.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken links')
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E439_UNSUCCESSFUL_PROPOSAL_HONESTLY_RECORDED',summary_binding=summary,finalizer_binding=c.snapshot(SOURCE)['binding'],workbench_commands=commands,operational_bindings=[c.snapshot(n)['binding'] for n in changed+['paper-workbench/DASHBOARD.md']],original_sources_models_initial_and_returned_coefficients_proxy_and_manuscripts_unchanged=True,no_solver_retry=True))
    c.framework_free();print(json.dumps(dict(status='E439_NO_ADMITTED_PROPOSAL_REVIEW_DELIVERED',receipt=receipt)),flush=True)

if __name__=='__main__':main()
