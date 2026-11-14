# coding: utf-8
"""Independently inspect genuine starting state and journal; do not run a solver."""
from pathlib import Path
import ast,json,math,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e447_phase83_feasibility_v1 as p
from assets.finalize_e400_composite_output_v1 import arrays
from assets.finalize_e431_screen23_v1 import closed
c=p.c;SOURCE='assets/finalize_e447_phase83_preparation_v1.py'

def main():
    c.framework_free();began=time.monotonic();plan=p.load('CPU_plan_v1.json');r=p.load('preflight_CPU_review_v1.json');out=p.load('preflight_CPU_outcome_v1.json');scope=p.read(p.SCOPE)
    c.require(r['status']=='PASS_E447_REAL83_START_PREFLIGHT_NO_OPTIMIZER' and out['status']=='PASS_E447_CPU_AND_RESOURCES_CLOSED' and out['errors']==[],'Actual83 preparation completed')
    c.require(r['CPU_seconds']<180 and out['parent_seconds']<210 and r['CPU_peak_RSS_bytes']<2<<30,'Preparation resource limits respected')
    for key in ['solver_calls','new_coefficients','new_proxy_points','new_parameter_points','new_Gram_constructions','new_GPU_calls','new_AD_calls','new_updates']:c.require(r[key]==0,'No optimizer/new coefficient or physical experiment during preparation')
    c.require(r['parameter_map_open_attempts']==[] and r['starting_existing_point_evaluations']==r['model_callback_evaluations']==1,'Exactly one genuine existing-point callback')
    exited=closed(out['owned_cleanup']);c.require(exited,'Original worker gone, Job/process handles physically closed')
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row)
    for key in ['durable_checkpoint_binding','durable_trace_binding','callbacks_reference_binding','exact_review_binding']:
        b=r[key];c.require(c.snapshot(b['path'])['binding']==b,'Actual preflight/reference artifact digest')
    point=p.read(scope['stored_coefficients_binding']['path']);checkpoint=p.read(r['durable_checkpoint_binding']['path']);trace_bytes=(ROOT/r['durable_trace_binding']['path']).read_bytes();lines=trace_bytes.splitlines();entry=checkpoint['record']
    c.require(len(lines)==1 and json.loads(lines[0])==entry and checkpoint['trace_end']==len(trace_bytes) and checkpoint['trace_file']=='preflight_solver_trace_v1.jsonl','Checkpoint matches exactly one durable initial-state trace line')
    c.require(entry['kind']=='initial' and entry['sequence']==1 and entry['evaluations']==entry['accepted_iterations']==0 and entry['z']==point['z'],'Genuine original seed only; no fictitious iteration or trial records')
    c.require(r['real_expired_timer_gate_exercised'] and not r['optimizer_interruption_runtime_exercised'] and r['preflight_exact_review_reused'],'Expired entry gate/recovery tested; no actual optimization/interruption claimed')
    raw=arrays(r['callbacks_reference_binding']['path']);slack=raw['constraint_slacks'][1];jac=raw['constraint_Jacobian'][1];gradient=raw['feasibility_gradient'][1];neg=[min(float(v),0.) for v in slack];phi=.5*math.fsum(v*v for v in neg);u=2.**-53;k=2*11977+8;gamma=2*k*u/(1-k*u)
    c.require(len(slack)==11977 and len(jac)==11977*23 and abs(phi-r['starting_Phi'])<=gamma*phi+8*math.ulp(phi),'Independent full11977-slack Phase-I objective reduction, numerical consistency only')
    components=[]
    for j in range(23):
        products=[v*float(jac[i*23+j]) for i,v in enumerate(neg) if v];want=math.fsum(products);limit=gamma*math.fsum(abs(v) for v in products)+8*math.ulp(want)
        c.require(abs(want-r['starting_gradient'][j])<=limit and float(gradient[j])==r['starting_gradient'][j]==entry['gradient'][j],'All23 actual Phase-I gradients independently reduced')
        components.append(dict(direction_index=j,independent_gradient=want,callback_gradient=r['starting_gradient'][j],numeric_reduction_bound=limit))
    c.require(entry['Phi']==r['starting_Phi'] and entry['scaled_Linf']==r['starting_scaled_Linf'] and entry['numeric_failed_slacks']==7 and len(entry['OR_records'])==7 and sum(v['candidate_count'] for v in entry['OR_records'])==13680,'True initial state and all original OR alternatives journaled')
    exact=p.read(r['exact_review_binding']['path']);c.require(exact['coefficients']==point['coefficients'] and exact['modeled_squared_rows']==83 and exact['unknown_squared_curvature_rows']==2842 and exact['raw_face_affine_rows']==3060 and exact['scientific_tolerance']==0 and len(exact['violations'])==7 and not exact['exact_mixed_surrogate_passed'],'Existing independently verified exact rejection reused without relaxing gates')
    c.require(any(v['original_side_index']==302 for v in exact['violations']) and any(v['original_side_index']==8627 for v in exact['violations']),'Retained velocity local target and raw-face lower failure both preserved')
    independent_prior=p.read(scope['independent83_review_binding']['path']);c.require(independent_prior['status']=='PASS_E446_ONE_STORED_POINT83_INDEPENDENT_EXACT_REVIEW' and independent_prior['exact_side_checks']==11970 and independent_prior['native_surrogate_checks']==173 and independent_prior['canonical_checks']==42 and independent_prior['floor_checks']==1440 and independent_prior['OR_alternatives']==13680,'Cached exact review remains bound to prior complete independent acceptance check')
    helper=ast.parse((ROOT/p.HELPER).read_bytes());driver=ast.parse((ROOT/p.SOURCE).read_bytes());solve=next(n for n in helper.body if isinstance(n,ast.FunctionDef) and n.name=='solve_once')
    calls=[n for n in ast.walk(helper) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='minimize'];c.require(len(calls)==1,'Exactly one installed future optimizer call site')
    kw={v.arg:v.value for v in calls[0].keywords};c.require(kw['jac'].value is True and kw['method'].value=='L-BFGS-B' and kw['bounds'].value is None,'One explicit-gradient method and no radius/box')
    handlers=[n for n in ast.walk(solve) if isinstance(n,ast.ExceptHandler)];c.require(len(handlers)==1 and isinstance(handlers[0].type,ast.Name) and handlers[0].type.id=='SoftDeadline','Only dedicated deadline becomes retained-point outcome; other failures remain STOP')
    worker=next(n for n in driver.body if isinstance(n,ast.FunctionDef) and n.name=='worker')
    def solve_calls(node):return [n for n in ast.walk(node) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='solve_once']
    actual_guards=[n for n in ast.walk(worker) if isinstance(n,ast.If) and isinstance(n.test,ast.Name) and n.test.id=='actual']
    c.require(len(solve_calls(worker))==sum(len(solve_calls(n)) for n in actual_guards)==1 and not any(f.name.startswith('actual_') for f in p.OUT.iterdir()),'Optimizer exclusively in actual branch; this phase did not enter it')
    journal=next(n for n in helper.body if isinstance(n,ast.ClassDef) and n.name=='AcceptedJournal');record=next(n for n in journal.body if isinstance(n,ast.FunctionDef) and n.name=='record');replacements=[n for n in ast.walk(record) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='replace'];c.require(len(replacements)==1,'One atomic accepted-checkpoint update path')
    c.require(plan['solver_seconds']==600 and plan['future_worker_seconds']==780 and plan['future_parent_seconds']==840 and plan['review_reserve_seconds']==120 and plan['future_worker_seconds']>plan['solver_seconds']+plan['review_reserve_seconds'],'Realistic frozen solver and reserved-review budgets')
    c.require(plan['maximum_solver_calls']==1 and plan['preflight_solver_calls']==0 and plan['automatic_retries']==0 and not plan['automatic_future_solve'] and plan['scientific_tolerance']==0,'Single future run, no automatic retry/batch or scientific tolerance')
    independent=p.save('independent_preparation_review_v1.json',dict(status='PASS_E44783_START_STATE_JOURNAL_AND_DEADLINE_ENTRY_GATE',source_binding=c.snapshot(SOURCE)['binding'],independent_Phi=phi,all23_gradient_checks=components,original_stored_z_exactly_preserved=True,real_initial_checkpoint_durable_trace_match=True,expired_timer_entry_gate_tested=True,actual_optimizer_call_count=0,optimizer_interruption_runtime_exercised=False,accepted_iteration_callback_not_runtime_exercised=True,zero_second_gate_is_not600sec_end_to_end_test=True,exact_review_reused_by_verified_binding=True,original_worker_exit=exited,CPU_seconds=time.monotonic()-began,new_coefficients=0,new_proxy_points=0,new_parameter_points=0,new_Gram_constructions=0,new_GPU_calls=0,new_AD_calls=0))
    ready=p.save('startup_acceptance_v1.json',dict(status='PASS_E447_ONE83_PHASE_I_EXECUTOR_PREPARED_NO_SOLVE',plan_binding=c.snapshot(p.NS+'/CPU_plan_v1.json')['binding'],preflight_review_binding=c.snapshot(p.NS+'/preflight_CPU_review_v1.json')['binding'],preflight_outcome_binding=c.snapshot(p.NS+'/preflight_CPU_outcome_v1.json')['binding'],independent_review_binding=independent,solver_calls=0,actual_optimizer_and_interruption_not_exercised=True,exact_rejection_preserved=True))
    future=p.save('next_one_CPU83_phase_I_execution_scope_v1.json',dict(status='PREPARED_ONE83_PHASE_I_CPU_EXPERIMENT_NOT_STARTED',startup_acceptance_binding=ready,CPU_plan_binding=c.snapshot(p.NS+'/CPU_plan_v1.json')['binding'],scope='Run exactly ONE frozen CPU83-factor L-BFGS-B Phase-I experiment from existing E442 iterate352, original E431 binary coefficient unit and original primitive/OR scales. Minimize squared negative part of ALL11977 original slacks with analytic gradient; original coefficient distance diagnostic only. No seven-row-only objective or changed scientific bound. Preserve all11970 bounds/native173/42/floor1440/7OR13680, retained local velocity target distinct from native cap,83/2842/3060 accounting, zero scientific tolerance and SO3/nonconvex/unknown-curvature limits. One installed method/options, no restart/fallback/initializer/weight/radius/margin/witness search. Trace all real evaluations and accepted iterations; seed initial checkpoint before call; fsync trace and atomic checkpoint accepted iterations only. On cooperative600sec soft deadline select latest accepted/initial checkpoint, never last trial or best point, and complete full exact83 mixed-surrogate review inside780sec worker with120sec reserved review budget;840sec parent hard watchdog. No normal optimizer return or convergence claim on deadline. Preparation tested only genuine existing start state, durable initial checkpoint/recovery and expired entry gate; actual optimizer interruption remains to be observed, not pre-claimed. Preserve all earlier STOP/source/error records. Positive minimum is not infeasibility; zero float Phi or numerical success is not exact/physical admission. No physical output proxy/parameter tensor or real parameter point/Gram/Hessian/network gradient/parameter-map/GPU/AD/update/training/holdout, automatic retry or next batch. Independently verify selected checkpoint/trace/result and original cleanup before any next preparation.',solver_seconds=600,worker_seconds=780,parent_seconds=840,review_reserve_seconds=120,CPU_RSS_bytes=2<<30,output_bytes=64<<20,maximum_solver_calls=1,maximum_selected_coefficient_vectors=1,new_proxy_points=0,new_parameter_points=0,new_Gram_constructions=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,automatic_retries=0,training_authorized=False))
    lines=['# E447 83因子CPU可行性执行器准备','',
        '**执行器已准备完成；本轮仅使用同一个已存系数点预检，没有启动优化。**','',
        '- 保留全部11977条原约束的负余量平方和及23维显式梯度，原系数距离只作记录。全部83项因子、2842项未知曲率平方量及3060项原始面部仿射量计数保持；不只优化7个失败项。',
        '- 固定本机SciPy1.13.1单次L-BFGS-B，maxiter500、maxfun3000、maxcor10、maxls30、ftol1e-15、gtol1e-12；这些是数值停止设置，不是科学容差。原11970界、173指标、42区域、1440下限、7OR/13680候选及速度局部改善目标都保留。',
        '- 单次求解软预算600秒；worker硬预算780秒、父监督840秒、内存2GiB。启动前必须剩余至少“600秒求解+120秒精确复核”预算。软截止属于停止结果，不代表收敛，外层硬截止和资源停止机制仍在。',
        '- 每条求值/接受迭代记录flush+fsync；只有初始点和优化器报告的已接受迭代更新检查点，写临时文件并fsync后原子替换。截止时核对检查点与已落盘日志前缀，取最后已接受点，不取最后试探点或按最好结果挑点。',
        '- 新函数在原存档点的全部原语值、梯度、11977余量、Jacobian及可行性梯度与E445/E446核验文件逐值一致；独立再次归约目标和23个可行性梯度分量。未生成新系数。',
        '- 使用真实时钟的已到期入口检查验证专用截止异常，并从落盘日志和初始检查点恢复同一存档点。没有伪造优化器、回调、接受迭代或替代真实模型。',
        '- 本轮未调用优化器，因此不能声称“运行中的L-BFGS-B中断”或“600秒端到端截止”已经实测。该分支只完成源码/安装版本核对，未来单次执行才观察其行为。',
        '- 复用已核验摘要固定的E445精确结果与E446完整独立复核：仍7侧失败，面部下限和速度局部目标均保留；没有重复计算已有有理验收，更没有取得新准入候选。',
        f'- 当前起点Phi={r["starting_Phi"]:.12g}，梯度范数{r["starting_gradient_norm"]:.12g}。本轮CPU{r["CPU_seconds"]:.3f}秒、父监督{out["parent_seconds"]:.3f}秒、资源闭。无GPU、求解、新系数/代理输出/真实参数点或训练；真实质量147/173未重测，论文正文未修改。','',
        '下一步仅执行这一次冻结的CPU可行性实验与完整精确复核，不自动运行代理、真实网络或后续批次。','']
    with (p.OUT/'preparation_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    summary=p.save('execution_summary_20261019_v1.json',dict(status='PASS_E44783_PHASE_I_EXECUTOR_PREPARATION_DELIVERED_NO_SOLVE',startup_acceptance_binding=ready,independent_preparation_binding=independent,next_CPU_scope_binding=future,readable_result_binding=c.snapshot(p.NS+'/preparation_summary_zh.md')['binding'],actual_optimizer_calls=0,actual_optimizer_interruption_exercised=False,existing_point_evaluations=1,exact_review_reused=True,exact_failed_sides_preserved=7,new_coefficients=0,new_proxy_points=0,new_parameter_points=0,new_Gram_constructions=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,original_quality='147/173',real_quality_reevaluated=False,training_authorized=False,paper_files_edited=False))
    notice='> **2026-10-19 E447八十三因子CPU可行性执行器准备完成**：全部11977负余量平方目标/显式梯度及原界值、单位/缩放保持；单次L-BFGS-B600秒软预算，worker780秒、父监督840秒并预留120秒精确复核。日志fsync、初始/已接受点原子检查点和截止恢复入口已用真实存档点核对；优化器运行中断分支未实测，不作预先通过声明。原回调逐值一致，23梯度独立归约；精确旧7侧失败复用已核验记录。本轮无优化/新系数/点/GPU/训练，资源闭，真实147/173未重测。下一仅单次CPU执行与精确复核，无自动后续。见[执行器与边界](logs/e447_phase83_feasibility_preparation_20261019/preparation_summary_zh.md)。'
    changed=[]
    for name in ['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md']:
        path=ROOT/name;body=path.read_text('utf8');c.require('E447八十三因子CPU可行性执行器准备完成' not in body,'Unique delivery');pos=0 if name=='PROGRESS.md' else body.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        path.write_text(body[:pos]+'\n'+local+'\n\n'+body[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';body=path.read_text('utf8');c.require('| E-447 |' not in body,'Unique ledger');pos=body.index('| E-446 |')
    row='| E-447 | 83因子CPU可行性执行器准备 | 全11977目标/原尺度/初始落盘检查点/真实过期时钟入口 | 真存档点回调一致、23梯度归约通过；实际优化/运行中断未执行 | [准备与验收边界](../logs/e447_phase83_feasibility_preparation_20261019/preparation_summary_zh.md) | 旧7侧失败保留，无新系数/点/GPU/训练；真实147/173未重测 | 下一单次CPU求解600秒软预算/780worker/840parent，完整精确复核 |\n'
    path.write_text(body[:pos]+row+body[pos:],'utf8');changed.append('paper-workbench/experiments.md');commands=[]
    for action in ['update','check']:
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(result.returncode==0,'Workbench update/check');commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken links')
    diff=subprocess.run(['git','diff','--check','--']+changed+['paper-workbench/DASHBOARD.md'],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(diff.returncode==0,'Scoped whitespace check')
    for source in [p.SOURCE,p.HELPER,SOURCE]:compile((ROOT/source).read_bytes(),source,'exec')
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row)
    c.require(not any(f.name.startswith('actual_') for f in p.OUT.iterdir()),'No automatic actual solve')
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E447_PREPARATION_AND_WORKBENCH_RECORDED',summary_binding=summary,finalizer_binding=c.snapshot(SOURCE)['binding'],workbench_commands=commands,scoped_git_diff_check=dict(returncode=diff.returncode,stdout=diff.stdout,stderr=diff.stderr),operational_bindings=[c.snapshot(n)['binding'] for n in changed+['paper-workbench/DASHBOARD.md']],frozen_models_factors_coefficients_old_STOP_records_and_manuscripts_unchanged=True,no_optimizer_called=True))
    c.framework_free();print(json.dumps(dict(status='PASS_E447_PREPARATION_DELIVERED_NO_SOLVE',receipt=receipt,CPU_seconds=r['CPU_seconds'])),flush=True)

if __name__=='__main__':main()
