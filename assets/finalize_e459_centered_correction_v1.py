# coding: utf-8
"""Record one numerical return and its actual exact acceptance, including failures."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D
import json,math,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e459_centered_correction_v1 as p
from assets.finalize_e400_composite_output_v1 import arrays
from assets.finalize_e431_screen23_v1 import closed
c=p.c;SOURCE='assets/finalize_e459_centered_correction_v1.py'
def pack(v):return dict(numerator=str(v.numerator),denominator=str(v.denominator),float_diagnostic=float(v))

def main():
    c.framework_free();plan=p.load('CPU_plan_v1.json');r=p.load('CPU_review_v1.json');out=p.load('CPU_outcome_v1.json');scope=p.read(p.SCOPE)
    c.require(r['status']=='PASS_E459_ONE_CENTERED_CORRECTION_AND_FULL_EXACT_REVIEW_COMPLETED' and out['status']=='PASS_E459_CPU_AND_RESOURCES_CLOSED' and not out['errors'] and closed(out['owned_cleanup']),'Actual one correction and full exact review with resources closed')
    c.require(r['CPU_seconds']<300 and out['parent_seconds']<330 and r['CPU_peak_RSS_bytes']<2<<30 and r['solver_calls']==r['selected_correction_vectors']==1,'Frozen single-call and resource budgets')
    c.require(r['parameter_map_open_attempts']==[],'No parameter-map opens')
    for key in ['new_proxy_points','new_parameter_points','new_Gram_constructions','new_GPU_calls','new_AD_calls','new_updates']:c.require(r[key]==0,'No physical output/parameter point/GPU or training')
    obs=out['parent_resource_observations'];c.require(obs['peak_member_count']==1 and obs['peak_RSS_bytes']<2<<30 and obs['violated_predicate'] is None,'Observed single-process/RSS limits')
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap)
    for key in ['preflight_binding','solver_outcome_binding','selected_coefficients_binding','selected_exact_review_binding']:
        b=r[key];c.require(c.snapshot(b['path'])['binding']==b,'Actual archived result digest')
    pre=p.read(r['preflight_binding']['path']);solver=p.read(r['solver_outcome_binding']['path']);candidate=p.read(r['selected_coefficients_binding']['path']);exact=p.read(r['selected_exact_review_binding']['path']);initial=p.read(pre['exact_review_binding']['path'])
    c.require(pre['status']=='PASS_REAL_CENTERED83_PREFLIGHT_BEFORE_OPTIMIZER' and pre['solver_calls']==0 and pre['original_scales_unchanged'] and pre['numeric_readback']['inequality_rows']==11977 and pre['numeric_readback']['Jacobian_coordinates']==275471,'Actual full-center preflight before solver')
    c.require([g['original_side_index'] for g in initial['violations']]==[88] and initial['passed_surrogate_native173']==172 and initial['passed_surrogate_canonical42']==41 and initial['passed_exact_floor1440']==1440,'Original known one-failure center reproduced')
    for b in [pre['exact_review_binding'],pre['callback_binding']]:c.require(c.snapshot(b['path'])['binding']==b,'Frozen actual center preflight files')
    c.require(plan['solver_options']==scope['solver_options']==dict(maxiter=200,ftol=1e-14,disp=False) and solver['solver_calls']==1,'Exactly frozen one SLSQP recipe')
    center=p.read(scope['coefficient_binding']['path'])['coefficients'];x=candidate['coefficients'];z=solver['selected_z'];c.require(x==solver['selected_coefficients']==exact['coefficients'] and len(x)==23 and x==[v*.015625 for v in z],'One returned vector with original exact coefficient unit')
    counts=dict(objective=0,objective_jacobian=0,inequality=0,inequality_jacobian=0,accepted_callback=0);records=[];offset=0;checkpoint=p.load('accepted_checkpoint_v1.json');seen_checkpoint=False;last_time=0.
    with (p.OUT/'solver_trace_v1.jsonl').open('rb') as f:
        for line in f:
            offset+=len(line);record=json.loads(line);c.require(record['sequence']==len(records)+1 and record['seconds']>=last_time,'Contiguous durable actual solver trace');last_time=record['seconds'];kind=record['kind']
            if kind in counts:counts[kind]+=1
            else:c.require(kind in ('initial','normal_return'),'Declared real solver journal events only')
            c.require(record['actual_callback_counts']==counts and len(record['OR_records'])==7 and sum(g['candidate_count'] for g in record['OR_records'])==13680 and all(not g['witness_selected_or_persisted'] for g in record['OR_records']),'Actual callback counters and complete OR alternatives')
            delta=[a-b/.015625 for a,b in zip(record['z'],center)];objective=.5*math.fsum(v*v for v in delta)
            c.require(record['objective_gradient']==delta and abs(record['objective']-objective)<=32*math.ulp(objective),'Actual squared coefficient-distance objective/gradient')
            if offset==checkpoint['trace_end']:c.require(record==checkpoint['record'],'Accepted checkpoint binds actual trace prefix');seen_checkpoint=True
            records.append(record)
    c.require(seen_checkpoint and counts==solver['actual_callback_counts'] and records[0]['kind']=='initial' and records[0]['z']==[v/.015625 for v in center],'Initial point, accepted checkpoint and all callback counts')
    selected=records[solver['selection_trace_sequence']-1];c.require(selected['z']==z and selected['kind']==solver['selection_kind'],'Selected real event, never best/trial search')
    if solver['termination']=='NORMAL_NUMERICAL_RETURN':
        c.require(selected['kind']=='normal_return' and selected==records[-1] and solver['normal_result']['nfev']==counts['objective'],'Normal final return selected with actual library objective count')
    else:c.require(solver['termination']=='SOFT_DEADLINE' and solver['normal_result'] is None and selected==checkpoint['record'],'Only dedicated expiry recovers accepted/initial checkpoint')
    history=p.save('actual_solver_trace_and_selection_review_v1.json',dict(status='PASS_ONE_GENUINE_SLSQP_RUN_AND_DURABLE_SELECTION',trace_binding=c.snapshot(p.NS+'/solver_trace_v1.jsonl')['binding'],checkpoint_binding=c.snapshot(p.NS+'/accepted_checkpoint_v1.json')['binding'],records=len(records),actual_callback_counts=counts,selected_sequence=selected['sequence'],selection_kind=selected['kind'],numeric_failed_slacks_at_return=selected['numeric_failed_slacks'],minimum_numeric_scaled_slack_at_return=selected['minimum_scaled_slack'],normal_result=solver['normal_result'],termination=solver['termination'],solver_seconds=solver['solver_seconds'],last_accepted_equals_selected=checkpoint['record']['z']==z,no_path_or_global_optimality_claim=True))
    c.require(exact['scientific_tolerance']==0 and exact['full11970_sides_checked'] and exact['modeled_squared_rows']==83 and exact['unknown_squared_curvature_rows']==2842 and exact['raw_face_affine_rows']==3060,'Full centered83 exact scientific gates')
    c.require(len(exact['all173_surrogate_native_guards'])==173 and len(exact['canonical42_surrogate'])==42 and len(exact['all_OR_groups'])==7 and exact['OR_alternatives_checked']==13680,'All original native/canonical/OR coverage')
    model=p.read(scope['original_full_model_binding']['path']);partial=p.read(scope['actual83_model_binding']['path']);lookup={g['primitive_index']:g for g in partial['rows']};bank={}
    for key in ['existing69_factor_binding','new14_factor_binding']:
        data=arrays(scope[key]['path']);c.require(not set(bank)&set(data),'Disjoint original factors');bank.update(data)
    centered=arrays(scope['centered_factor_binding']['path']);xs=[F(v) for v in x];dx=[a-F(b) for a,b in zip(xs,center)];rechecks=[]
    for i in sorted({44}|{v['original_side_index']//2 for v in exact['violations']}):
        c.require(i in lookup,'Named independent residual check requires modeled row')
        a=centered['center_residual'][1] if i==44 else bank[f'anchor_residual_{i}'][1];J=centered['current_residual_jacobian'][1] if i==44 else bank[f'residual_jacobian_{i}'][1];coordinates=dx if i==44 else xs;energy=F(0)
        for k,base in enumerate(a):
            value=F(float(base))+sum((F(float(J[k*23+j]))*v for j,v in enumerate(coordinates) if v),F(0));energy+=value*value
        energy/=lookup[i]['normalization_denominator'];row=model['primitive_rows'][i];lo=F(D(row['lower_exact']));hi=F(D(row['upper_exact']));failures=[]
        for side,excess,bound in [(2*i,energy-hi,hi),(2*i+1,lo-energy,lo)]:
            original=next((v for v in exact['violations'] if v['original_side_index']==side),None)
            c.require((excess>0)==(original is not None),'Independent exact energy and reported side decision')
            if excess>0:
                c.require(excess==F(int(original['excess_numerator']),int(original['excess_denominator'])),'Independent exact excess numerator/denominator')
                failures.append(dict(original_side_index=side,key=row['key'],excess_exact=pack(excess),bound_float_ulp=math.ulp(float(bound)),excess_in_bound_ulps=float(excess)/math.ulp(float(bound))))
        rechecks.append(dict(primitive_index=i,key=row['key'],energy_exact=pack(energy),lower_slack_exact=pack(energy-lo),upper_slack_exact=pack(hi-energy),violations=failures))
    independent=p.save('independent_remaining_debts_and_centered_left_arm_readback_v1.json',dict(status='PASS_NAMED_EXACT_DEBTS_AND_CENTERED_ROW_READBACK',rows=rechecks,scientific_tolerance=0,no_new_coefficients_or_repair=True,not_independent_full_selected83_review=True))
    passed=exact['exact_mixed_surrogate_passed'];bad=exact['violations'];c.require(passed==r['exact_passed'] and len(bad)==r['exact_failed_sides'],'Scientific acceptance matches actual exact result')
    comparison=p.save('center_to_selected_exact_guard_comparison_v1.json',dict(status='SELECTED_CENTERED83_LOCAL_PASSED_ONLY' if passed else 'NUMERICAL_RETURN_STILL_REJECTED_BY_EXACT_GATES',center_failed_sides=[88],selected_failed_sides=bad,centered_left_arm50_60_passed=all(v['original_side_index'] not in (88,89) for v in bad),center_native173=172,selected_native173=exact['passed_surrogate_native173'],center_canonical42=41,selected_canonical42=exact['passed_surrogate_canonical42'],selected_floor1440=exact['passed_exact_floor1440'],selected_OR_groups_passed=sum(g['passed'] for g in exact['all_OR_groups']),numeric_failed_slacks=selected['numeric_failed_slacks'],minimum_numeric_scaled_slack=selected['minimum_scaled_slack'],original_existing_physical_proxy_passed_native173=172,new_physical_output_proxy_generated=False,real_quality='147/173',real_quality_reevaluated=False))
    common={key:scope[key] for key in ['coefficient_binding','saved_proxy_binding','actual83_model_binding','existing69_factor_binding','new14_factor_binding','centered_factor_binding','centered_model_binding','original_full_model_binding','original_full_arrays_binding','original_scale_plan_binding','original_scale_arrays_binding','original_physical_plan_binding','physical_details_binding']}
    common.update(selected_coefficient_binding=r['selected_coefficients_binding'],selected_exact_review_binding=r['selected_exact_review_binding'],selected_solver_outcome_binding=r['solver_outcome_binding'],selected_CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],selected_CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],comparison_binding=comparison,independent_named_row_binding=independent,actual_trace_review_binding=history)
    next_name='next_CPU_independent_selected_review_scope_v1.json' if passed else 'next_CPU_exact_boundary_arithmetic_preparation_scope_v1.json'
    next_text=('Read-only independent exact full83/11970/native173/canonical42/floors1440/7OR review of the one E459 selected coefficient vector. Preserve centered row44 as exact b+G*(c-c_center) without rounded intercept. Verify actual normal-return/accepted selection and all original source/bound/scale bindings. If independently all pass, prepare exactly one later saved-output proxy/native evaluation with unchanged original23 output JVPs, but do not generate it here.' if passed else 'Read-only exact boundary arithmetic audit and correction preparation at exactly the one existing E459 selected vector and original center. SLSQP returned numerically feasible scaled slacks, but original exact guards reject the listed amplitude bounds. Independently inspect all exact margins and analytic responses, especially sides19,25,33,98 and resolved side88; quantify exact-versus-Float64 callback/bound-conversion differences and ulp-level deficits without dismissing or tolerating them. Determine a deterministic strictly feasible or certified arithmetic callback preparation using all original constraints, not an arbitrary scientific tolerance, deleted guard, posthoc empirical margin, witness/weight/radius scan or blind solver retry. Keep current candidate rejected. No new correction vector or solve in this preparation; do not manufacture or refit factors to hide deficits.')
    next_text+=' Preserve original centered factor,82 old factors,11970 sides/173/42/1440/7OR, scales and source/STOP/run journals. No new coefficients/directions, output or parameter point, optimizer/LP/QP/solve/retry, Gram/Hessian, parameter-map, network/GPU/AD/update/training/holdout or automatic later execution. Local gates do not establish physical output or real network quality; real147/173 remains not reevaluated.'
    future=p.save(next_name,dict(status='PREPARED_READ_ONLY_INDEPENDENT_SELECTED83_REVIEW' if passed else 'PREPARED_READ_ONLY_EXACT_BOUNDARY_ARITHMETIC_AND_FEASIBILITY_PREPARATION',**common,scope=next_text,worker_seconds=180,parent_seconds=210,CPU_RSS_bytes=2<<30,new_coefficients=0,new_proxy_points=0,new_parameter_points=0,new_solver_calls=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,automatic_retries=0,training_authorized=False))
    gate='局部中心模型全部精确约束通过，尚非物理或真实网络准入' if passed else f'候选仍拒绝：{len(bad)}侧精确失败，数值成功不替代原界'
    text=['# E459 单次中心模型硬约束修正与全部精确复核','', '**'+gate+'。**','',
        '- 实际先完成原中心11977约束、275471个解析Jacobian坐标及完整精确83/173/42/1440/7OR预检，重现唯一侧88失败。只替换第44量的中心展开，其他82因子、2842仿射平方量、3060表情仿射量及原sigma/二进制尺度不变。',
        f'- 只调用一次SLSQP，maxiter200、ftol1e-14、无新增系数界或界值余量。求解{solver["solver_seconds"]:.3f}秒，{solver["termination"]}，数值返回{solver["normal_result"]}；真实callback计数{counts}，没有模拟回调、最好点扫描或重试。',
        f'- 所选点数值失败余量{selected["numeric_failed_slacks"]}，最小缩放余量{selected["minimum_scaled_slack"]:.12g}；精确复核失败{len(initial["violations"])}→{len(bad)}侧，局部代理指标172/173→{exact["passed_surrogate_native173"]}/173，区域41/42→{exact["passed_surrogate_canonical42"]}/42，下限{exact["passed_exact_floor1440"]}/1440，OR{r["OR_groups_passed"]}/7通过。上述是中心模型结果，既有物理代理仍172/173，新候选没有生成物理输出。',
        '- 原左臂50:60侧88在新中心模型中通过。其他残余失败已用独立分数计算重核；不能因其数值小、数值callback显示0或求解器status0而放宽原始科学界值。',
        f'- CPU含两次完整精确复核{r["CPU_seconds"]:.3f}秒、父监督{out["parent_seconds"]:.3f}秒，峰值RSS{r["CPU_peak_RSS_bytes"]}字节；单worker，原进程、Job和物理句柄均关闭。',
        '- 没有新增物理输出代理、真实参数点、Gram/Hessian、GPU、AD或训练；论文正文未修改。真实质量147/173未重测。','']
    if bad:
        text+=['| 原失败侧 | 原始量 | 精确超额 | 占该界Float64间隔 |','|---:|---|---:|---:|']
        for row in rechecks:
            for v in row['violations']:text.append(f'| {v["original_side_index"]} | {v["key"]} | {v["excess_exact"]["float_diagnostic"]:.12g} | {v["excess_in_bound_ulps"]:.6g} |')
        text+=['','下一在CPU核对严格原界与浮点callback之间的算术差异，为可核验的严格可行修正做准备；不自动重跑求解。']
    else:text+=['下一在CPU独立核对所选中心模型点，随后仅准备一次物理输出复核，不自动生成物理代理。']
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(text)+'\n')
    summary=p.save('execution_summary_20261019_v1.json',dict(status='E459_ONE_CENTERED_CORRECTION_LOCAL_PASSED_ONLY' if passed else 'E459_NUMERICAL_RETURN_REJECTED_BY_EXACT_GATES',CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],selected_coefficients_binding=r['selected_coefficients_binding'],selected_exact_review_binding=r['selected_exact_review_binding'],trace_review_binding=history,independent_named_row_binding=independent,comparison_binding=comparison,next_CPU_scope_binding=future,readable_result_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],solver_calls=1,exact_passed=passed,selected_exact_failed_sides=len(bad),selected_native173=exact['passed_surrogate_native173'],selected_canonical42=exact['passed_surrogate_canonical42'],new_physical_output_proxies=0,new_GPU_calls=0,new_updates=0,real_parameter_admitted=False,real_quality_reevaluated=False,real_quality='147/173',paper_files_edited=False))
    notice=f'> **2026-10-19 E459单次CPU硬约束修正及精确复核完成**：原中心全11977/275471坐标及完整精确预检通过；一次SLSQP、{solver["solver_seconds"]:.3f}秒、{counts["accepted_callback"]}次callback，数值失败{selected["numeric_failed_slacks"]}。精确失败1→{len(bad)}侧，局部代理{exact["passed_surrogate_native173"]}/173、{exact["passed_surrogate_canonical42"]}/42；原左臂50:60中心约束已通过，{gate}。完整日志/原界保留，资源闭，无自动重试或物理代理/GPU/训练，真实147/173未重测。下一CPU核对数值callback与精确边界算术，准备严格可行修正。见[一次修正与严格精确结果](logs/e459_centered_constraint_correction_20261019/result_summary_zh.md)。'
    changed=[]
    for name in ['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md']:
        file=ROOT/name;body=file.read_text('utf8');c.require('E459单次CPU硬约束修正及精确复核完成' not in body,'Unique delivery');pos=0 if name=='PROGRESS.md' else body.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        file.write_text(body[:pos]+'\n'+local+'\n\n'+body[pos:],'utf8');changed.append(name)
    file=ROOT/'paper-workbench/experiments.md';body=file.read_text('utf8');c.require('| E-459 |' not in body,'Unique ledger');pos=body.index('| E-458 |')
    row=f'| E-459 | 单次中心模型SLSQP硬约束修正及完整精确复核 | 原11977约束/275471 Jacobian坐标及两次完整精确83检查 | 一次求解{solver["solver_seconds"]:.3f}秒；精确1→{len(bad)}失败，局部{exact["passed_surrogate_native173"]}/173，仍准入={passed}；资源闭 | [数值返回与精确拒绝证据](../logs/e459_centered_constraint_correction_20261019/result_summary_zh.md) | 数值成功非严格可行；无新物理代理，真实147/173未重测 | CPU只读边界算术与严格可行回调准备，不重试 |\n'
    file.write_text(body[:pos]+row+body[pos:],'utf8');changed.append('paper-workbench/experiments.md');commands=[]
    for action in ['update','check']:
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(result.returncode==0,'Workbench update/check');commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken links')
    diff=subprocess.run(['git','diff','--check','--']+changed+['paper-workbench/DASHBOARD.md'],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(diff.returncode==0,'Scoped whitespace check')
    for source in [p.SOURCE,p.HELPER,SOURCE]:compile((ROOT/source).read_bytes(),source,'exec')
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E459_GENUINE_ONE_SOLVE_AND_EXACT_OUTCOME_RECORDED',summary_binding=summary,finalizer_binding=c.snapshot(SOURCE)['binding'],workbench_commands=commands,scoped_git_diff_check=dict(returncode=diff.returncode,stdout=diff.stdout,stderr=diff.stderr),operational_bindings=[c.snapshot(n)['binding'] for n in changed+['paper-workbench/DASHBOARD.md']],original_bounds_centered_factors_other82_factors_outputs_old_coefficients_sources_STOP_records_and_manuscripts_unchanged=True,no_retry_or_posthoc_point_repair=True))
    c.framework_free();print(json.dumps(dict(status='E459_DELIVERED',exact_passed=passed,failed_sides=len(bad),receipt=receipt)),flush=True)

if __name__=='__main__':main()
