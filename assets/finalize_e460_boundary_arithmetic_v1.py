# coding: utf-8
"""Publish conservative callbacks and a bounded common-slack feasibility recipe."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D
import json,math,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import audit_e460_boundary_arithmetic_v1 as p
from assets.finalize_e431_screen23_v1 import closed
c=p.c;SOURCE='assets/finalize_e460_boundary_arithmetic_v1.py'
def unpack(v):return F(int(v['numerator']),int(v['denominator']))

def main():
    c.framework_free();plan=p.load('CPU_plan_v1.json');r=p.load('CPU_review_v1.json');out=p.load('CPU_outcome_v1.json');scope=p.read(p.SCOPE)
    c.require(r['status']=='PASS_E460_EXISTING_POINT_BOUNDARY_ARITHMETIC_AUDIT' and out['status']=='PASS_E460_CPU_AND_RESOURCES_CLOSED' and not out['errors'] and closed(out['owned_cleanup']),'Actual read-only arithmetic audit and native cleanup passed')
    c.require(r['CPU_seconds']<180 and out['parent_seconds']<210 and r['CPU_peak_RSS_bytes']<2<<30,'Original arithmetic budgets')
    for key in ['new_coefficients','new_directions','new_proxy_points','new_parameter_points','new_solver_calls','new_Gram_constructions','new_GPU_calls','new_AD_calls','new_updates']:c.require(r[key]==0,'No candidate or optimizer in read-only preparation')
    c.require(r['parameter_map_open_attempts']==[] and r['factor_gradient_coordinates']==1909 and r['original_sides']==11970,'Complete same-point exact and analytic coverage')
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap)
    for key in ['full_margin_binding','certified_callback_binding','error_diagnosis_binding','common_slack_preparation_binding']:
        b=r[key];c.require(c.snapshot(b['path'])['binding']==b,'Actual arithmetic artifact digest')
    full=p.read(r['full_margin_binding']['path']);cert=p.read(r['certified_callback_binding']['path']);diagnosis=p.read(r['error_diagnosis_binding']['path']);proposal=p.read(r['common_slack_preparation_binding']['path']);model=p.read(scope['original_full_model_binding']['path']);expected=p.read(scope['selected_exact_review_binding']['path'])
    c.require(full['coefficients']==expected['coefficients']==p.read(scope['selected_coefficient_binding']['path'])['coefficients'] and len(full['primitive_rows'])==5985,'Exactly one old selected vector')
    rows=cert['rows'];c.require(len(rows)==11977 and [v['original_constraint_index'] for v in rows]==list(range(11977)),'All original callback positions')
    for row in rows:
        exact=unpack(row['exact_scaled_slack']);v=row['conservative_float_slack'];c.require(F(v)<=exact<F(math.nextafter(v,math.inf)) and (v<0)==(exact<0),'Every callback is the greatest binary64 <= exact slack and preserves negative signs')
    c.require(cert['exact_negative_rows']==cert['conservative_negative_rows']==[19,25,33,98] and diagnosis['old_numeric_failed']==0 and diagnosis['exact_failed']==diagnosis['certified_failed']==4,'All four exact failures exposed with zero scientific tolerance')
    values=[unpack(g['value_exact']) for g in full['primitive_rows']];keyed={g['key']:g['index'] for g in model['primitive_rows']};raw=[g for g in model['primitive_rows'] if g['family']=='raw_face'];native=[];decisions={}
    for g in model['native173_original_direct_guards']:
        key=g['metric'];cap=F(g['original_native_cap']);kind=g['kind'];numeric=None
        if kind=='native_component_MSE':v=values[keyed[key]];ok=0<=v<=cap;numeric=float(v)
        elif kind=='native_absolute_amplitude_error':
            start,stop=g['span'];v=values[keyed[f'{g["amplitude_kind"]}/{g["group"]}/{start}:{stop}']];target=F(g['target_amplitude']);lo=max(F(0),target-cap);hi=target+cap;ok=v>=0 and lo*lo<=v<=hi*hi
            if v>=0:numeric=abs(math.sqrt(float(v))-g['target_amplitude'])
        elif kind=='native_maximum_adjacent_angle':
            vs=[values[q['index']] for q in model['primitive_rows'] if q['family']=='transition_energy' and key in q['lineage']['native_parent_metrics']];ok=bool(vs) and all(0<=v<=cap*cap for v in vs)
            if vs and all(v>=0 for v in vs):numeric=math.sqrt(float(max(vs)))
        else:
            c.require(kind=='native_absolute_face_extreme_error','Original native guard kind');vs=[values[q['index']] for q in raw if q['lineage']['channel_index'] in g['group_indices']];extreme=(min if g['extreme']=='min' else max)(vs);v=abs(extreme-F(g['target_extreme']));ok=v<=cap;numeric=float(v)
        decisions[key]=ok;native.append(dict(metric=key,exact_real_mixed_surrogate_passed=ok,numeric_surrogate_value_diagnostic_only=numeric,original_cap=g['original_native_cap'],not_original_Float64_native_output_evaluation=True))
    canonical=[dict(region=g['region'],metric=g['metric'],mixed_surrogate_passed=decisions[g['metric']]) for g in model['canonical42_original_direct_guards']];floors=sum(values[g['primitive_index']]>=F(g['original_floor']['required_raw_floor']) for g in model['original1440_floor_links'])
    c.require(native==expected['all173_surrogate_native_guards'] and canonical==expected['canonical42_surrogate'] and floors==expected['passed_exact_floor1440']==1440 and sum(decisions.values())==169 and sum(g['mixed_surrogate_passed'] for g in canonical)==39,'Independent original native173/canonical42/floor1440 decisions unchanged')
    guard=p.save('independent_all_native_and_directed_slack_readback_v1.json',dict(status='PASS_EXACT_NATIVE_GATES_AND_ALL11977_DOWNWARD_SLACKS',all173_native=native,canonical42=canonical,passed_native173=169,passed_canonical42=39,passed_floor1440=floors,all11977_downward_conversions_maximal_and_sign_correct=True,original_candidate_still_rejected=True,scientific_tolerance=0))
    upper=unpack(proposal['exact_objective_upper_bound']);widths=[]
    for i,row in enumerate(model['primitive_rows']):
        scale=F(full['primitive_rows'][i]['original_binary_scale']);width=(F(D(row['upper_exact']))-F(D(row['lower_exact'])))*scale
        c.require(unpack(rows[2*i]['exact_scaled_slack'])+unpack(rows[2*i+1]['exact_scaled_slack'])==width,'All5985 opposite-side exact sum identities')
        widths.append(width/2)
    c.require(min(widths)==upper and upper>0,'Common-slack objective finite upper bound from original opposite-side constraints alone')
    proof=p.save('bounded_common_slack_objective_proof_v1.json',dict(status='PASS_ORIGINAL_CONSTRAINTS_BOUND_COMMON_SLACK_WITHOUT_ADDED_MARGIN_CAP',primitive_pair_identities=5985,exact_upper_bound=proposal['exact_objective_upper_bound'],derivation='s_upper+s_lower=scale*(upper-lower); both>=t imply t<=scale*(upper-lower)/2; take the minimum over5985 original pairs',no_added_coefficient_radius_or_t_bound=True,no_feasibility_interior_existence_or_global_optimum_claim=True,new_auxiliary_variable_not_executed=True,original_zero_tolerance_acceptance_unchanged=True))
    common={key:scope[key] for key in ['coefficient_binding','saved_proxy_binding','actual83_model_binding','existing69_factor_binding','new14_factor_binding','centered_factor_binding','centered_model_binding','original_full_model_binding','original_full_arrays_binding','original_scale_plan_binding','original_scale_arrays_binding','original_physical_plan_binding','physical_details_binding','selected_coefficient_binding','selected_exact_review_binding','selected_solver_outcome_binding']}
    future=p.save('next_one_CPU_certified_common_slack_execution_scope_v1.json',dict(status='PREPARED_NEW_ONE_CALL_COMMON_SLACK_EXECUTOR_IMPLEMENTATION_AND_EXECUTION_SCOPE',**common,arithmetic_CPU_plan_binding=c.snapshot(p.NS+'/CPU_plan_v1.json')['binding'],arithmetic_CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],arithmetic_CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],all_margin_binding=r['full_margin_binding'],certified_callback_binding=r['certified_callback_binding'],certified_callback_source_binding=c.snapshot(p.HELPER)['binding'],error_diagnosis_binding=r['error_diagnosis_binding'],independent_native_readback_binding=guard,common_slack_proof_binding=proof,common_slack_preparation_binding=r['common_slack_preparation_binding'],worker_seconds=1200,parent_seconds=1260,solver_seconds=900,CPU_RSS_bytes=2<<30,output_bytes=32<<20,solver='scipy.optimize.minimize/SLSQP',solver_options=dict(maxiter=100,ftol=1e-12,disp=False),optimization_variables=24,original_coefficient_variables=23,auxiliary_common_slack_variables=1,maximum_solver_calls=1,maximum_selected_coefficient_vectors=1,new_proxy_points=0,new_parameter_points=0,new_Gram_constructions=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,automatic_retries=0,training_authorized=False,executor_ready=False,scope='Implement/preflight and then execute one separately named CPU common-slack feasibility experiment, not a blind retry of E459 distance objective. Optimize original23 z=c/sigma plus one scalar t in original positive-binary-scaled slack units; maximize t (minimize -t), subject to every original11977 exact scaled slack s_i(c)>=t. Preserve original sigma1/64, centered row44 b+G*(c-c_center),82 old factors,2842 affine squared rows,3060 raw-face rows, ALL original bounds/native173/canonical42/floor1440/7OR alternatives. No added empirical margin, t cap, coefficient/radius bounds, weights or scan: paired original upper/lower constraints already bound t by the E460 exact identity. Evaluate h_i=down(s_exact_i-Float64(t)) directly with exact rational centered/affine/factor energies, not old rounded-energy-minus-rounded-bound callbacks and not double-rounded down(s)-t. Cache exact values/slacks by the23 coefficient bits so t-only changes reuse genuine values; use explicit analytic23 coefficient derivatives in unchanged units and derivative -1 for t. OR max/min and ties follow all exact candidates, no selected witness. Initialize coefficient part at exactly the archived E459 vector and t at the minimum conservative original slack, with no new coefficient point in preflight. Genuine preflight must reproduce all E46011977 exact/slack signs, original four deficits and selected native169/173,39/42,floor1440,7OR. Implement dimension24 journals/checkpoints; retain last accepted/initial on dedicated900sec soft solver deadline within1200sec owned worker/1260sec parent and2GiB, separate resource predicates, no subprocess/framework/model/parameter access. One SLSQP call maxiter100/ftol1e-12; no alternate solver, automatic retry or posthoc point repair. Preserve exact coefficient/no-rounded-intercept arithmetic even when converting24-vector to23 selected coefficients. Fully review one final normal returned or last accepted/initial coefficient vector against original exact83/11970/native173/42/1440/7OR in same budget. Numerical success or positive t cannot replace exact original acceptance; do not relax original guards when t<=0. Claim a strict local interior witness only if t>0 and every unrounded original slack is >=that t plus full original native checks; no global feasibility/optimality or parameter-distance claim. No new physical-output proxy/parameter point, Gram/Hessian, parameter maps, network/GPU/AD/update/training/holdout or automatic later stage. A local pass still needs a later original physical/native saved-output screen; real147/173 remains not reevaluated. Exact callback cost includes full rational energy evaluation (E460 entire audit32.672sec); budget accordingly, do not misreport0.094sec slack conversion as total callback cost. E460 only freezes this next implementation-and-execution scope and must not launch it.'))
    named=[g for g in diagnosis['rows'] if g['original_side_index'] in (19,25,33,98)]
    text=['# E460 严格边界算术核对与保守回调原型','',
        '**四条旧浮点回调的假零已复现并标出；原候选仍拒绝。本轮没有重跑求解或生成新点。**','',
        '- 在E459唯一存档向量，独立重算5985个精确量、11970侧、1909个因子标量导数与全部7OR/13680候选。旧Float64回调0失败，原精确验收4失败，新的保守回调准确显示同4条失败。原生局部169/173、39/42、1440/1440结果独立复现；既有物理代理仍172/173，新候选未生成物理输出。',
        '- 对全部11970侧验证精确差值恒等式，分离能量数值误差、精确界值转Float64的误差、减法/二进制缩放误差。原数值回调的0不能代表精确守卫通过；原界、单位、全部保护项及科学容差0均保留。',
        '- 新回调原型返回“原始精确缩放余量向下取整的最大Float64”。独立验证全部11977返回值不大于原始精确余量，且下一个更大Float64已越过原始精确值；任何负精确余量都不会被假零隐藏。该证书只覆盖原谓词，不替代完整native/物理/真实网络验收。',
        '- 单纯让回调显示非零，不保证求解器停止时严格可行。下一改用最大化最小原约束余量t的可行性目标，原23个系数加1个算法辅助变量，保持s_i(c)>=t。t由求解产生，不手选经验容差；不加任意半径、权重或t上界。原5985对上下界的和恒等式已经给出有限上界'+f'{float(upper):.12g}，这不证明内部点存在或全局最优。',
        '- 下一次将先实现并在原点真实预检保守回调和24维日志，再一次SLSQP。显式解析Jacobian、OR按所有精确候选处理；精确量按23个系数字节缓存，t变化不重算能量。最多900秒求解、1200秒worker/1260秒parent、2GiB，无备用方法或重试；当前尚未实现/启动这个求解器。',
        f'- 实际只读审查CPU{r["CPU_seconds"]:.3f}秒、父监督{out["parent_seconds"]:.3f}秒、峰值RSS{r["CPU_peak_RSS_bytes"]}字节，资源全部关闭。仅余量转换约{cert["conversion_seconds"]:.3f}秒不含完整分数能量计算，不能拿它估计真实回调总成本。',
        '- 没有新系数、输出/参数点、Gram/Hessian、GPU、AD或训练；论文正文未修改，真实网络147/173未重测。','',
        '| 原侧 | 旧Float64余量 | 新保守缩放余量 |','|---:|---:|---:|']
    for g in named:text.append(f'| {g["original_side_index"]} | {g["old_numeric_scaled_slack"]:.12g} | {g["certified_scaled_slack_down"]:.12g} |')
    text+=['','下一阶段：按固定范围实现并执行一次CPU保守回调下的共同余量可行性求解，完整精确复核；无需GPU。']
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(text)+'\n')
    summary=p.save('execution_summary_20261019_v1.json',dict(status='E460_FOUR_FALSE_ZERO_CALLBACKS_IDENTIFIED_CONSERVATIVE_PROTO_VERIFIED',CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],full_margin_binding=r['full_margin_binding'],certified_callback_binding=r['certified_callback_binding'],error_diagnosis_binding=r['error_diagnosis_binding'],independent_native_readback_binding=guard,common_slack_proof_binding=proof,next_CPU_scope_binding=future,readable_result_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],old_numeric_failed=0,exact_failed=4,conservative_failed=4,selected_candidate_still_rejected=True,new_coefficients=0,new_solver_calls=0,new_proxy_points=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,real_quality_reevaluated=False,real_quality='147/173',paper_files_edited=False))
    notice='> **2026-10-19 E460四条边界假零核对及保守回调原型完成**：全部11970误差分解恒等式成立，11977向下取整证书独立核验；旧数值0失败→保守回调准确显示原4失败，原界和科学容差0不变，候选仍拒绝。已准备最大化最小原约束余量的下一CPU方案，目标上界由原上下界恒等式给出，不选经验容差/半径/权重；尚未启动求解。资源闭，无新点/GPU/训练，真实147/173未重测。见[算术证据与共同余量方案](logs/e460_exact_boundary_arithmetic_20261019/result_summary_zh.md)。'
    changed=[]
    for name in ['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md']:
        file=ROOT/name;body=file.read_text('utf8');c.require('E460四条边界假零核对及保守回调原型完成' not in body,'Unique delivery');pos=0 if name=='PROGRESS.md' else body.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        file.write_text(body[:pos]+'\n'+local+'\n\n'+body[pos:],'utf8');changed.append(name)
    file=ROOT/'paper-workbench/experiments.md';body=file.read_text('utf8');c.require('| E-460 |' not in body,'Unique experiment');pos=body.index('| E-459 |')
    row='| E-460 | 边界假零精确核对与保守回调原型 | 全11970误差恒等式、11977向下取整、169/173与39/42复现 | 旧浮点0失败但精确/保守均4失败；候选仍拒绝，资源闭 | [证书与有界共同余量方案](../logs/e460_exact_boundary_arithmetic_20261019/result_summary_zh.md) | 没有求解或新点；真实147/173未重测 | 一次CPU共同余量可行性新目标及保守回调，原界不变 |\n'
    file.write_text(body[:pos]+row+body[pos:],'utf8');changed.append('paper-workbench/experiments.md');commands=[]
    for action in ['update','check']:
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(result.returncode==0,'Workbench update/check');commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken links')
    diff=subprocess.run(['git','diff','--check','--']+changed+['paper-workbench/DASHBOARD.md'],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(diff.returncode==0,'Scoped whitespace check')
    for source in [p.SOURCE,p.HELPER,SOURCE]:compile((ROOT/source).read_bytes(),source,'exec')
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E460_EXACT_CALLBACK_EVIDENCE_AND_NEXT_NONEMPIRICAL_FEASIBILITY_SCOPE_RECORDED',summary_binding=summary,finalizer_binding=c.snapshot(SOURCE)['binding'],workbench_commands=commands,scoped_git_diff_check=dict(returncode=diff.returncode,stdout=diff.stdout,stderr=diff.stderr),operational_bindings=[c.snapshot(n)['binding'] for n in changed+['paper-workbench/DASHBOARD.md']],original_bounds_factors_outputs_coefficients_sources_STOP_records_and_manuscripts_unchanged=True,no_optimizer_retry_or_new_point=True))
    c.framework_free();print(json.dumps(dict(status='E460_DELIVERED',original_candidate_still_rejected=True,certified_failed=4,receipt=receipt)),flush=True)

if __name__=='__main__':main()
