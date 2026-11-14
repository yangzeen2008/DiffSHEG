# coding: utf-8
"""Independent two-endpoint reductions and evidence-limited failure conclusion."""
from pathlib import Path
from decimal import Decimal as D
import collections,json,math,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import audit_e440_local_failure_v1 as p
from assets.finalize_e400_composite_output_v1 import arrays
from assets.finalize_e431_screen23_v1 import closed
c=p.c;SOURCE='assets/finalize_e440_local_failure_v1.py'

def main():
    c.framework_free();began=time.monotonic();plan=p.load('CPU_plan_v1.json');review=p.load('CPU_review_v1.json');out=p.load('CPU_outcome_v1.json');scope=p.read(p.SCOPE)
    c.require(out['status']=='PASS_E440_AUDIT_AND_RESOURCES_CLOSED' and not out['errors'] and review['status']=='PASS_E440_READ_ONLY_TWO_ENDPOINT_FAILURE_AUDIT' and review['existing_coefficient_endpoint_evaluations']==2 and review['CPU_seconds']<90 and out['parent_seconds']<110 and review['CPU_peak_RSS_bytes']<2<<30 and review['parameter_map_open_attempts']==[],'Completed bounded two-stored-endpoint audit')
    exited=closed(out['owned_cleanup']);c.require(exited,'Original worker gone and all native resources closed')
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row)
    b=review['diagnostic_arrays_binding'];c.require(c.snapshot(b['path'])['binding']==b,'Actual raw audit archive SHA');raw=arrays(b['path']);model=p.read(scope['original_full_model_binding']['path']);A=arrays(scope['original_full_arrays_binding']['path'])['primitive_response'][1]
    x0=p.read(scope['initial_coefficients_binding']['path'])['x'];x1=p.read(scope['returned_coefficients_binding']['path'])['returned_coefficients'];sigma=review['coefficient_binary_scale'];dz=[float(v)/sigma-float(u)/sigma for u,v in zip(x0,x1)]
    old_grad={(r['primitive_index'],r['direction_index']):r['analytic_factor_gradient'] for r in p.proposal.load('preflight_CPU_review_v1.json')['all1587_factor_gradient_checks']};new_grad={(r['primitive_index'],r['direction_index']):r['returned_factor_gradient'] for r in p.read(scope['returned_factor_gradient_binding']['path'])['rows']}
    scales=[]
    for i,row in enumerate(model['primitive_rows']):
        m=max(abs(row['base']),abs(float(row['lower_exact'])),abs(float(row['upper_exact'])),max(abs(A[i*23+j]) for j in range(23))*sigma);scales.append(math.ldexp(1.,-math.frexp(m)[1]) if m else 1.)
    c.require(min(scales)==review['primitive_scale_min'] and max(scales)==review['primitive_scale_max'],'Original fixed binary physical-unit scales independently reconstructed')
    independent=[];side_components=0
    for endpoint,reference in [('initial',old_grad),('returned',new_grad)]:
        reported=next(r for r in review['endpoint_diagnostics'] if r['endpoint']==endpoint);slack=raw[endpoint+'_constraint_slacks'][1];J=raw[endpoint+'_constraint_Jacobian'][1];g_obj=raw[endpoint+'_objective_gradient'][1];g_feas=raw[endpoint+'_scaled_feasibility_gradient'][1];negative=[min(float(v),0.) for v in slack]
        phi=.5*math.fsum(v*v for v in negative);l1=math.fsum(-v for v in negative);linf=max(-v for v in negative)
        c.require(abs(phi-reported['scaled_feasibility_objective'])<=1e-12 and abs(l1-reported['scaled_L1_violation'])<=1e-12 and linf==reported['scaled_max_violation'],'Independent all11977 scaled violation reductions; numeric identity checks only')
        for j in range(23):
            products=[v*float(J[k*23+j]) for k,v in enumerate(negative) if v];want=math.fsum(products);u=2.**-53;k=2*11977+8;bound=2*k*u/(1-k*u)*math.fsum(abs(v) for v in products)+8*math.ulp(want)
            c.require(abs(float(g_feas[j])-want)<=bound,'Independent all23 feasibility-gradient reductions')
        for i in range(5985):
            if i%128==0:c.require(time.monotonic()-began<90,'Independent CPU90sec')
            for j in range(23):
                g=reference[i,j] if (i,j) in reference else A[i*23+j]
                upper=-g*scales[i]*sigma;lower=g*scales[i]*sigma;limit=1e-8+1e-7*max(abs(upper),abs(lower))
                c.require(abs(J[2*i*23+j]-upper)<=limit and abs(J[(2*i+1)*23+j]-lower)<=limit,'Both endpoints all original11970 signed constraint derivatives');side_components+=2
        dot=math.fsum(float(a)*float(b) for a,b in zip(g_obj,g_feas));onorm=math.sqrt(math.fsum(float(v)*float(v) for v in g_obj));fnorm=math.sqrt(math.fsum(float(v)*float(v) for v in g_feas));cosine=dot/(onorm*fnorm) if onorm and fnorm else None
        if cosine is not None:c.require(abs(cosine-reported['gradient_cosine'])<=1e-12,'Independent objective/feasibility gradient cosine')
        independent.append(dict(endpoint=endpoint,objective_gradient_dot_feasibility_gradient=dot,objective_feasibility_cosine=cosine,scaled_feasibility_objective=phi,scaled_L1=l1,scaled_Linf=linf,feasibility_gradient_norm=fnorm,derivative_of_feasibility_along_known_endpoint_displacement=math.fsum(float(g)*v for g,v in zip(g_feas,dz))))
    returned=review['endpoint_diagnostics'][1];groups=returned['group_contributions'];modeled_share=groups['factor_upper']['scaled_squared_violation_objective']/returned['scaled_feasibility_objective'];affine_share=groups['unmodeled_affine_zero_lower']['scaled_squared_violation_objective']/returned['scaled_feasibility_objective']
    c.require(side_components==550620 and len(review['all69_endpoint_slack_curvature_identities'])==69 and all(r['numeric_identity_error']<=r['numeric_identity_limit'] for r in review['all69_endpoint_slack_curvature_identities']),'Complete two-endpoint derivative and69 known-displacement identities')
    c.require(all(r['all7_OR_strictly_passing_at_endpoint'] for r in review['endpoint_diagnostics']) and all(not r['endpoint_active_sets_changed'] for r in review['all7_OR_endpoint_branch_checks']),'Seven ORs strictly pass and same active sets at both observed endpoints, path unknown')
    c.require(returned['violated_zero_Jacobian_rows']==0 and returned['feasibility_gradient_norm']>0 and returned['gradient_cosine']>0,'No flat violated row and no observed opposing objective/feasibility gradients')
    exact_initial=p.proposal.load('preflight_exact_mixed_surrogate_review_v1.json');exact_returned=p.proposal.load('actual_exact_mixed_surrogate_review_v1.json');c.require(len(exact_initial['violations'])==26 and len(exact_returned['violations'])==27 and not exact_returned['exact_mixed_surrogate_passed'],'Failed run and exact acceptance preserved')
    independent_binding=p.save('independent_endpoint_reduction_review_v1.json',dict(status='PASS_E440_TWO_EXISTING_ENDPOINT_DIAGNOSTICS_INDEPENDENTLY_REDUCED',source_binding=c.snapshot(SOURCE)['binding'],diagnostic_arrays_binding=b,independent_endpoint_metrics=independent,original_side_derivative_components_checked=550620,existing_factor_derivative_checks=3174,known_endpoint_quadratic_identities=69,modeled_upper_share_of_returned_squared_violation=modeled_share,unmodeled_zero_lower_share_of_returned_squared_violation=affine_share,objective_opposition_not_observed_at_returned_endpoint=True,OR_endpoint_inactivity_does_not_prove_path_inactivity=True,merit_multipliers_and_solver_history_unavailable=True,unique_root_cause_not_proved=True,original_worker_exit=exited,CPU_seconds=time.monotonic()-began,new_solver_calls=0,new_coefficients=0,new_proxy_points=0,new_parameter_points=0,new_Gram_constructions=0,new_GPU_calls=0,new_AD_calls=0))
    future=p.save('next_CPU_feasibility_first_preparation_scope_v1.json',dict(status='PREPARED_CPU_FEASIBILITY_FIRST_EXECUTOR_PREPARATION_ONLY',original_problem_plan_binding=scope['original_problem_plan_binding'],returned_coefficients_binding=scope['returned_coefficients_binding'],initial_coefficients_binding=scope['initial_coefficients_binding'],original_full_model_binding=scope['original_full_model_binding'],original_full_arrays_binding=scope['original_full_arrays_binding'],actual69_model_binding=scope['actual69_model_binding'],actual69_factors_binding=scope['actual69_factors_binding'],two_endpoint_audit_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],independent_reductions_binding=independent_binding,scope='Prepare ONE CPU feasibility-first Phase-I proposal executor as a TESTABLE NEXT EXPERIMENT, not an established fix or solver retry. Reuse the same69 factor/2856 affine squared/3060 raw-face mixed model, original11970 bounds plus7 full-alternative OR constraints, exact gates and fixed binary row/coefficient scales. Initial vector is the already returned23 coefficients; no initializer or weight search. Candidate objective Phi=.5*sum_i min(scaled_slack_i,0)^2 over ALL11977 slacks, gradient=sum_i min(slack_i,0)*constraint_Jacobian_i. Coefficient distance is diagnostic only, not blended into this feasibility objective. Freeze one installed local numerical method/options and owned worker/parent budget before any future optimization; retain full exact-real surrogate173/42/1440/7OR acceptance and separate physical-output/native and real-network validation requirements. Do not call a positive Phi minimum a proof of infeasibility or a rounded zero Phi real/scientific acceptance. Nonconvex lower/OR and unmodeled positivity restrictions remain; no constraints are dropped, clipped or relaxed. Current stage prepares code and preflights on the same stored initial/returned endpoints only, without actual optimization, new coefficient vector, output/parameter point, radius/step/margin/witness scan, new Gram/Hessian, parameter-map read, derivative acquisition, GPU/network/update/training/holdout. Compare real values/analytic gradients and preserve the SLSQP status8 archive. Objective conflict was NOT established (returned cosine positive near zero), so feasibility-first is a cleaner feasibility experiment, not an asserted explanation of status8. No automatic actual solve or later batch.',worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,new_solver_calls=0,new_coefficients=0,new_proxy_points=0,new_parameter_points=0,new_Gram_constructions=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,automatic_retries=0,training_authorized=False))
    lines=['# E440 局部失败来源与下一项CPU实验','',
        '**没有发现两个已存系数点上的导数、约束符号或缩放错误；尚未证明status8的唯一原因。**','',
        f'- 返回点的平方违反量约{modeled_share*100:.3f}%来自已建模上界，约{affine_share*100:.3f}%来自未建模能量的仿射零下界。因此不能把9个负仿射能量当作唯一卡点，也不能靠删掉它们宣称修复。',
        '- 所有11970上下界导数的符号、二进制缩放和系数单位，在初始与返回点均重核；共3174个因子导数及69组“既有位移的二次余项”关系通过核对。没有试新步长或新点。',
        '- 7组OR在两个端点均严格通过，极值位置一致；求解器中间路径未保存，不能断言OR在整个路径都未参与。',
        f'- 返回点可行性平方违反量为{returned["scaled_feasibility_objective"]:.10g}，对应梯度范数{returned["feasibility_gradient_norm"]:.10g}，尚非零。原距离目标与该梯度的余弦为{returned["gradient_cosine"]:.10g}（正且接近零），没有观察到明显对立；不能把失败直接归因于目标冲突。',
        '- 在原实际位移方向上，返回端的可行性导数为正，不能凭初始端下降就继续外推这个方向；本轮没有做任何新方向或步长试验。','',
        '下一项更直接的实验是“先减少违反量”：准备单次Phase-I CPU提案，以全部11977个既有缩放约束的负余量平方和为目标，原系数距离仅作记录。这个目标值下降或局部停住都不证明可行/无解，仍须原零容差精确复核；这只是待验证方案，不是已经确认的修复。','',
        '精确初始失败26侧，数值回调只显出25侧，反映一个极小面部下界残差被浮点舍入掩盖；精确返回仍27侧失败。因此保留独立有理验收，不以求解器或回调浮点状态代替验收。','',
        f'本轮CPU{review["CPU_seconds"]:.3f}秒、父监督{out["parent_seconds"]:.3f}秒，原进程/Job/句柄关闭。仅评估两个已经保存的系数点，无新求解/系数/代理或参数点/Gram/GPU/训练。真实模型147/173未重测，论文正文未修改。','',
        '下一仅CPU准备Phase-I执行器，在同一初始/返回点做真实函数和显式导数预检，不自动调用优化器。','']
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    summary=p.save('execution_summary_20261019_v1.json',dict(status='PASS_E440_LOCAL_FAILURE_EVIDENCE_AUDIT_DELIVERED_NO_UNIQUE_CAUSE',CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],independent_review_binding=independent_binding,next_CPU_scope_binding=future,readable_result_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],modeled_upper_squared_violation_share=modeled_share,affine_zero_lower_squared_violation_share=affine_share,returned_objective_feasibility_gradient_cosine=returned['gradient_cosine'],objective_conflict_not_established=True,unique_status8_cause_not_proved=True,initial_exact_failed_sides=26,returned_exact_failed_sides=27,existing_endpoint_evaluations=2,original_quality='147/173',real_quality_reevaluated=False,new_solver_calls=0,new_coefficients=0,new_proxy_points=0,new_parameter_points=0,new_Gram_constructions=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,training_authorized=False,paper_files_edited=False))
    notice=(f'> **2026-10-19 E440局部求解失败的两端点审查完成**：未发现两个存档点上的导数/上下界符号/缩放错误；3174因子导数、550620侧导数组件、69既有位移二次关系核对通过。返回平方违反量{modeled_share*100:.2f}%由已建模上界贡献，不能只归咎9负仿射项；7OR在两端点严格通过、路径未知。距离目标与可行性梯度余弦+0.0007806，未证实目标对立或status8唯一原因。下一准备可行性优先Phase-I CPU实验，不声称已修复；本轮无新求解/系数/点/Gram/GPU/训练，真实质量147/173未重测。见[失败证据与下一实验](logs/e440_local_failure_audit_20261019/result_summary_zh.md)。')
    changed=[]
    for name in ['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md']:
        path=ROOT/name;body=path.read_text('utf8');c.require('E440局部求解失败的两端点审查完成' not in body,'Unique delivery');pos=0 if name=='PROGRESS.md' else body.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        path.write_text(body[:pos]+'\n'+local+'\n\n'+body[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';body=path.read_text('utf8');c.require('| E-440 |' not in body,'Unique ledger');pos=body.index('| E-439 |')
    row='| E-440 | 两既有端点的局部失败来源 | 完整导数/缩放/违反量分组/既有位移二次关系 | 未见端点导数错误；97.24%平方违反量来自建模上界；未证实唯一根因 | [证据审查](../logs/e440_local_failure_audit_20261019/result_summary_zh.md) | 非无解或已修复证明；27侧失败保持、真实147/173未重测 | 下一仅CPU准备可行性优先Phase-I实验，不实际优化 |\n'
    path.write_text(body[:pos]+row+body[pos:],'utf8');changed.append('paper-workbench/experiments.md');commands=[]
    for action in ['update','check']:
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        c.require(result.returncode==0,'Workbench update/check');commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken links')
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E440_FAILURE_AUDIT_AND_WORKBENCH_RECORDED',summary_binding=summary,finalizer_binding=c.snapshot(SOURCE)['binding'],workbench_commands=commands,operational_bindings=[c.snapshot(n)['binding'] for n in changed+['paper-workbench/DASHBOARD.md']],original_failed_run_models_vectors_proxy_and_manuscripts_unchanged=True,new_solver_calls=0))
    c.framework_free();print(json.dumps(dict(status='PASS_E440_AUDIT_DELIVERED',receipt=receipt,modeled_upper_share=modeled_share)),flush=True)

if __name__=='__main__':main()
