# coding: utf-8
"""Stdlib independent preflight review; never imports/calls an optimizer."""
from pathlib import Path
import ast,json,math,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e441_feasibility_first_v1 as p
from assets.finalize_e400_composite_output_v1 import arrays
from assets.finalize_e431_screen23_v1 import closed
c=p.c;SOURCE='assets/finalize_e441_feasibility_first_v1.py'

def main():
    c.framework_free();began=time.monotonic();plan=p.load('CPU_plan_v1.json');review=p.load('preflight_CPU_review_v1.json');out=p.load('preflight_CPU_outcome_v1.json')
    c.require(out['status']=='PASS_E441_CPU_AND_RESOURCES_CLOSED' and out['errors']==[] and review['status']=='PASS_E441_TWO_STORED_ENDPOINTS_NO_SOLVE_PREFLIGHT','Real preparation completed')
    c.require(review['solver_calls']==0 and review['new_coefficients']==0 and review['callback_unique_evaluations']==2 and review['parameter_map_open_attempts']==[],'Only two existing vectors, no solve or parameter reads')
    c.require(review['CPU_seconds']<plan['preflight_worker_seconds'] and out['parent_seconds']<plan['preflight_parent_seconds'] and review['CPU_peak_RSS_bytes']<plan['CPU_RSS_bytes'],'Actual preflight stayed within frozen resources')
    exit_fact=closed(out['owned_cleanup']);c.require(exit_fact,'Original process physically exited, Job and process handles closed')
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row)
    c.require(not any(f.name.startswith('actual_') for f in p.OUT.iterdir()),'No actual solver phase consumed or output')
    helper=ast.parse((ROOT/p.HELPER).read_bytes());driver=ast.parse((ROOT/p.SOURCE).read_bytes())
    minimize=[n for n in ast.walk(helper) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='minimize'];c.require(len(minimize)==1,'One future optimizer call site')
    args={k.arg:k.value for k in minimize[0].keywords};c.require(args['jac'].value is True and args['method'].value=='L-BFGS-B' and args['bounds'].value is None,'Explicit joint objective/gradient; no finite differences or coefficient box')
    worker=next(n for n in driver.body if isinstance(n,ast.FunctionDef) and n.name=='worker');actual=next(n for n in worker.body if isinstance(n,ast.If) and isinstance(n.test,ast.Name) and n.test.id=='actual')
    def solver_calls(tree):return [n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='solve_once']
    c.require(len(solver_calls(worker))==1 and len(solver_calls(actual))==1,'Only actual=True branch reaches future optimizer; preparation path not optimized')
    raw=arrays(review['diagnostic_arrays_binding']['path']);old=arrays(p.prior.NS+'/two_existing_endpoint_diagnostics_v1.npz');scope=p.read(p.SCOPE)
    x0=p.read(scope['initial_coefficients_binding']['path'])['x'];x1=p.read(scope['returned_coefficients_binding']['path'])['returned_coefficients'];sigma=review['original_binary_coefficient_scale'];independent=[];jacobian_components=0
    for label,x in [('initial',x0),('returned',x1)]:
        c.require(time.monotonic()-began<90,'Independent bounded CPU90sec')
        slack=raw[label+'_slacks'];jac=raw[label+'_Jacobian'];gradient=raw[label+'_Phase_I_gradient'];z=raw[label+'_z'];reported=next(r for r in review['existing_endpoint_preflight'] if r['endpoint']==label)
        c.require(slack[0]==(11977,) and jac[0]==(11977,23) and gradient[0]==(23,) and z[0]==(23,),'Actual complete callback shapes')
        c.require(slack[1]==old[label+'_constraint_slacks'][1] and jac[1]==old[label+'_constraint_Jacobian'][1] and gradient[1]==old[label+'_scaled_feasibility_gradient'][1],'All stored callback values and components identical to independent E440 audit')
        jacobian_components+=len(jac[1]);c.require(all(float(v)/sigma==float(w) for v,w in zip(x,z[1])),'Exactly the two original coefficient vectors in unchanged binary units')
        negative=[min(float(v),0.) for v in slack[1]];products=[v*v for v in negative];phi=.5*math.fsum(products);u=2.**-53;k=2*11977+8;factor=2*k*u/(1-k*u);phi_limit=factor*.5*math.fsum(abs(v) for v in products)+8*math.ulp(phi)
        c.require(abs(phi-reported['Phi'])<=phi_limit,'Independent all11977 squared violation reduction, not an acceptance tolerance')
        worst=0.
        for j in range(23):
            products=[v*float(jac[1][i*23+j]) for i,v in enumerate(negative) if v];want=math.fsum(products);limit=factor*math.fsum(abs(v) for v in products)+8*math.ulp(want);err=abs(float(gradient[1][j])-want)
            c.require(err<=limit,'All23 Phase-I components independently reduced over every negative slack');worst=max(worst,err/limit if limit else 0.)
        c.require(sum(v<0 for v in slack[1])==reported['numeric_failed_slacks'] and all(r['tied_active_count']==1 and r['slack_raw']>0 and not r['witness_selected_or_persisted'] for r in reported['all7_OR_records']),'Original endpoint constraint/OR diagnostics preserved; no tie exercise claimed')
        c.require(sum(r['candidate_count'] for r in reported['all7_OR_records'])==13680,'All13680 OR alternatives retained')
        independent.append(dict(endpoint=label,independent_Phi=phi,numeric_reduction_error_bound=phi_limit,maximum_gradient_error_over_reduction_bound=worst,gradient_norm=math.sqrt(math.fsum(float(g)*float(g) for g in gradient[1])),exact_original_vector_and_all_callbacks_preserved=True))
    exact=p.read(review['exact_review_binding']['path']);previous=p.prior.proposal.load('actual_exact_mixed_surrogate_review_v1.json')
    c.require({k:v for k,v in exact.items() if k!='new_candidate_coefficients'}=={k:v for k,v in previous.items() if k!='new_candidate_coefficients'},'Every exact11970/173/42/1440/7OR result unchanged at known returned vector')
    c.require(exact['coefficients']==x1 and exact['new_candidate_coefficients']==0 and len(exact['violations'])==27 and not exact['exact_mixed_surrogate_passed'] and exact['scientific_tolerance']==0 and exact['OR_alternatives_checked']==13680,'Original exact gate rejects known failed endpoint; no rounded Phi acceptance')
    c.require(jacobian_components==550942 and plan['maximum_solver_calls']==1 and plan['preflight_solver_calls']==0 and plan['automatic_retries']==0 and not plan['automatic_future_solve'],'Frozen no-retry/no-auto-next scope')
    independent_binding=p.save('independent_preflight_review_v1.json',dict(status='PASS_E441_TWO_STORED_ENDPOINTS_AND_PHASE_I_REDUCTIONS',source_binding=c.snapshot(SOURCE)['binding'],independent_endpoint_metrics=independent,all11977_Jacobian_components_compared=jacobian_components,analytic_gradient_components_independently_reduced=46,original_sigma=sigma,original_exact_returned_gate_results_unchanged=True,exact_failed_sides=27,original_worker_exit=exit_fact,solver_method_reviewed_not_executed=True,OR_tie_behavior_not_runtime_tested=True,CPU_seconds=time.monotonic()-began,new_solver_calls=0,new_coefficients=0,new_proxy_points=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0))
    ready=p.save('startup_acceptance_v1.json',dict(status='PASS_E441_PHASE_I_EXECUTOR_PREPARED_NO_SOLVE',plan_binding=c.snapshot(p.NS+'/CPU_plan_v1.json')['binding'],preflight_review_binding=c.snapshot(p.NS+'/preflight_CPU_review_v1.json')['binding'],preflight_outcome_binding=c.snapshot(p.NS+'/preflight_CPU_outcome_v1.json')['binding'],independent_review_binding=independent_binding,solver_calls=0,new_coefficients=0,actual_optimization_exercised=False,original_exact_gate_rejection_preserved=True,actual_solve_requires_next_named_stage=True))
    future=p.save('next_single_CPU_phase_I_execution_scope_v1.json',dict(status='PREPARED_ONE_CPU_PHASE_I_EXPERIMENT_NOT_YET_RUN',startup_acceptance_binding=ready,plan_binding=c.snapshot(p.NS+'/CPU_plan_v1.json')['binding'],scope='Run exactly one frozen CPU L-BFGS-B Phase-I experiment from the existing E438 returned23 vector, using original E431 coefficient/row/OR binary scales. Every11977 original slack enters Phi=.5*sum(min(slack,0)^2); original coefficient distance diagnostic only. Analytic gradient; one method/options; no restarts/fallback/initializer/weight/radius/margin/witness search. Preserve all evaluation and iteration records and archive one returned finite coefficient vector even on numeric non-success when available. Full exact-real mixed surrogate review of original11970/173/42/1440/7OR13680 remains mandatory; Phi reduction, zero Float64 Phi or optimizer success cannot grant acceptance. Positive local minimum does not certify infeasibility. Nonconvex lower/OR, unknown2856 squared curvature and affine positivity restriction remain. No new physical output proxy or parameter point, parameter-map read, Gram/Hessian, gradient acquisition, GPU/network/update/training/holdout or automatic next batch. Retain original SLSQP status8 archive. This preparation did not execute the future solver.',solver_seconds=plan['solver_seconds'],worker_seconds=plan['future_worker_seconds'],parent_seconds=plan['future_parent_seconds'],CPU_RSS_bytes=plan['CPU_RSS_bytes'],maximum_solver_calls=1,maximum_returned_coefficients=1,automatic_retries=0,new_proxy_points=0,new_parameter_points=0,new_Gram_constructions=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,training_authorized=False))
    lines=['# E441 可行性优先CPU执行器准备','',
        '**已完成执行器和真实存档点预检；本轮没有调用优化器或生成新系数。**','',
        '- 下一实验只最小化全部11977条原约束的负余量平方和；23维显式梯度为负余量与原约束Jacobian的乘积。原距离目标仅记录，不再混入目标。',
        '- 方法固定为本机SciPy1.13.1的单次L-BFGS-B：maxiter500、maxfun3000、maxcor10、maxls30、ftol1e-15、gtol1e-12；这些是数值停止设置，不是科学容差。单次求解120秒、worker180秒、父监督210秒、2GiB内存；无自动重试或后续批次。',
        '- 从已经保存的返回系数启动，但沿用原E431系数建立的二进制单位和全部行/OR缩放，逐值核对一致；不重新居中或重新缩放。原11970侧、7OR/13680候选均纳入违反量目标，精确验收仍要求全部通过。',
        '- 独立对照两个既有点的23954个余量及550942个Jacobian分量，并独立归约46个梯度分量；没有做新点有限差分、AD或Gram构造。OR在这两个点为唯一活动分支且通过，未测试相等分支处的非光滑行为。',
        '- 两点Phi分别为0.00014219232166822374和0.00002319292058157486；这是原存档值的重现，不是本轮优化改善。返回点的完整精确复核仍27侧失败，拒绝结果保持一致。',
        '- Phase-I把违反量作为优化目标，不向L-BFGS-B提交硬约束；这可能折中不同约束，不能用局部停止或正最小值证明无解，也不能用浮点Phi为零代替精确准入。原界值没有放宽。',
        '- 保留69个因子能量、2856个未知曲率平方量的仿射模型和3060个原始面部仿射量。正下界与OR带来非凸性，仿射非负限制也可能过于保守；可行性优先只是下一项待验证实验，尚未证实修复了status8。',
        '- 后续实际执行会保存每次目标求值及每次迭代的系数、Phi、梯度、最大违反量、失败数和OR状态，避免仅存终点而无法定位路径。',
        f'- 本轮CPU{review["CPU_seconds"]:.3f}秒、父监督{out["parent_seconds"]:.3f}秒，原进程/Job/句柄已关闭。无新求解/系数/代理或参数点/GPU/训练；真实质量147/173未重测，论文正文未修改。','',
        '下一命名阶段仅执行一次冻结CPU Phase-I实验及精确复核；不自动生成输出代理、真实参数点或启动训练。','']
    with (p.OUT/'preparation_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    summary=p.save('execution_summary_20261019_v1.json',dict(status='PASS_E441_FEASIBILITY_FIRST_EXECUTOR_PREPARED_NO_SOLVE',startup_acceptance_binding=ready,independent_review_binding=independent_binding,next_CPU_scope_binding=future,readable_result_binding=c.snapshot(p.NS+'/preparation_summary_zh.md')['binding'],CPU_seconds=review['CPU_seconds'],existing_endpoint_evaluations=2,new_solver_calls=0,new_coefficients=0,new_proxy_points=0,new_parameter_points=0,new_Gram_constructions=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,original_quality='147/173',real_quality_reevaluated=False,training_authorized=False,paper_files_edited=False))
    notice='> **2026-10-19 E441可行性优先CPU执行器准备完成**：单次L-BFGS-B及显式梯度已固定，全部11977原约束进入平方违反量目标，距离仅作记录；沿用原二进制单位/缩放，未来从既有返回23系数启动。两存档点23954余量/550942 Jacobian组件、46梯度归约及返回点完整精确拒绝重现通过，仍27侧失败；本轮未调用优化器、未生成新系数。下一仅一次CPU Phase-I实验及精确复核，不自动代理/参数点/GPU/训练，真实质量147/173未重测。见[执行器与真实预检](logs/e441_feasibility_first_preparation_20261019/preparation_summary_zh.md)。'
    changed=[]
    for name in ['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md']:
        path=ROOT/name;body=path.read_text('utf8');c.require('E441可行性优先CPU执行器准备完成' not in body,'Unique delivery');pos=0 if name=='PROGRESS.md' else body.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        path.write_text(body[:pos]+'\n'+local+'\n\n'+body[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';body=path.read_text('utf8');c.require('| E-441 |' not in body,'Unique ledger');pos=body.index('| E-440 |')
    row='| E-441 | 可行性优先Phase-I执行器准备 | 全11977负余量平方目标/显式梯度/原缩放/两存档点 | 550942 Jacobian组件及46梯度归约一致；返回点仍精确27侧失败 | [协议与预检](../logs/e441_feasibility_first_preparation_20261019/preparation_summary_zh.md) | 无实际优化或新系数；不是已修复或无解证明；真实147/173未重测 | 下一仅单次冻结CPU Phase-I及精确复核，无自动后续点/GPU/训练 |\n'
    path.write_text(body[:pos]+row+body[pos:],'utf8');changed.append('paper-workbench/experiments.md');commands=[]
    for action in ['update','check']:
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        c.require(result.returncode==0,'Workbench update/check');commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken workbench links')
    diff=subprocess.run(['git','diff','--check','--']+changed+['paper-workbench/DASHBOARD.md'],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(diff.returncode==0,'Scoped whitespace check')
    for path in [p.SOURCE,p.HELPER,SOURCE]:ast.parse((ROOT/path).read_bytes())
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row)
    c.require(not any(f.name.startswith('actual_') for f in p.OUT.iterdir()),'Preparation did not launch optimizer')
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E441_PREPARATION_AND_WORKBENCH_DELIVERED',summary_binding=summary,finalizer_binding=c.snapshot(SOURCE)['binding'],workbench_commands=commands,scoped_git_diff_check=dict(returncode=diff.returncode,stdout=diff.stdout,stderr=diff.stderr),new_sources_AST_valid=True,operational_bindings=[c.snapshot(n)['binding'] for n in changed+['paper-workbench/DASHBOARD.md']],frozen_original_models_vectors_failed_SLSQP_and_manuscripts_unchanged=True,new_solver_calls=0))
    c.framework_free();print(json.dumps(dict(status='PASS_E441_PREPARATION_DELIVERED_NO_SOLVE',receipt=receipt,CPU_seconds=review['CPU_seconds'])),flush=True)

if __name__=='__main__':main()
