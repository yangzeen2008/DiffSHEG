"""Deliver signed-response feasibility and the boundary of CPU-only evidence."""
from pathlib import Path
import json,math,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import assess_e345_signed_response_v1 as p
SOURCE='assets/finalize_e345_signed_response_v1.py'

def dot(x,y):return math.fsum(a*b for a,b in zip(x,y))
def product(G,x):return [dot(row,x) for row in G]

def main():
    p.c.framework_free();plan=p.load('CPU_plan_v1.json');a=p.load('author_review_v1.json');outcome=p.load('actual_outcome_v1.json')
    p.c.require(outcome['status']=='PASS_CPU_SIGNED_RESPONSE_AND_ORIGINAL_HANDLE_CLOSED' and outcome['original_process_closed'] and not outcome['errors'],'Actual fixed CPU scenario and original handle closed')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):p.c.verify(row)
    for key in ('solution_binding','contract_binding','certificate_binding'):p.c.require(p.c.snapshot(a[key]['path'])['binding']==a[key],'All actual CPU artifacts unchanged')
    solution=p.read(a['solution_binding']['path']);contract=p.read(a['contract_binding']['path']);old=p.read(plan['inputs']['solution']['binding']['path']);native=p.read(plan['inputs']['contract']['binding']['path']);G=old['parameter_Gram48'];F=old['constraint_mapping'];alpha=solution['small_matrix_witness_coefficients'];alpha0=old['small_matrix_coefficients'];ga=product(G,alpha);g0=product(G,alpha0);n0=dot(alpha0,g0);q=dot(alpha0,ga)/n0;norm=math.sqrt(dot(alpha,ga));r=[row['native_remainder'] for row in contract['rows']];linear=[dot(row,ga) for row in F];model=[x+y*q*q for x,y in zip(linear,r)];slacks=[]
    for i,(lo,hi) in enumerate(zip(old['lower_changes'],old['upper_changes'])):
        if i<52 and native['rows'][i]['representation']=='native_squared_error':lo=max(-native['rows'][i]['anchor_scalar'],-math.inf if lo is None else lo)
        padding=plan['innovation_fraction']*abs(r[i])
        if lo is not None:slacks.append(model[i]-lo-padding)
        if hi is not None:slacks.append(hi-model[i]-padding)
    p.c.require(abs(q-1)<1e-10 and min(slacks)>=-1e-10 and math.isclose(norm,a['witness_norm'],abs_tol=1e-12) and norm<=old['original_radius'],'Solver-free original projection, padded55 responses and radius check')
    # A smooth family invisible to the available zero-step gradient and old endpoint.
    # This is an identifiability demonstration, not a simulated model evaluation.
    orth=[x-q*y for x,y in zip(alpha,alpha0)];go=product(G,orth);on2=dot(orth,go);cross=dot(alpha0,go);onto=dot(alpha,go)
    p.c.require(on2>1e-12 and abs(cross)<1e-12 and math.isclose(onto,on2,abs_tol=1e-12),'New direction has a nonzero unmeasured orthogonal component')
    blocker='amplitude_absolute_error/block/0:10/gesture_pairwise_rms_radians/left_fingers';index=old['constraint_order'].index(blocker);upper=old['upper_changes'][index];upper_slack=upper-model[index];delta=2*upper_slack
    p.c.require(upper_slack>0,'Strict positive surrogate slack at fixed bottleneck')
    kappa=delta/on2;new_addition=kappa*onto**2/on2;old_addition=kappa*cross**2/on2
    p.c.require(old_addition<1e-20 and model[index]+new_addition>upper,'Same saved calibration can coexist with a violated new-point scalar gate')
    proof=p.save('solver_free_witness_and_response_nonidentifiability_v1.json',dict(status='PASS_RAW55_WITNESS_AND_UNIDENTIFIED_ORTHOGONAL_RESPONSE',witness_norm=norm,original_radius=old['original_radius'],old_direction_projection=q,minimum_padded_model_slack=min(slacks),orthogonal_displacement_norm=math.sqrt(on2),orthogonal_old_inner_product=cross,
        scalar=blocker,surrogate_upper_slack=upper_slack,example_extra_quadratic_coefficient=kappa,example_extra_scalar_at_old_point=old_addition,example_extra_scalar_at_new_witness=new_addition,example_new_scalar_excess=model[index]+new_addition-upper,
        construction='Let w be the unit parameter direction of delta_new-q*delta_old. Adding kappa*<w,delta>^2 to the bottleneck scalar leaves its zero-step value, zero-step gradient and saved old endpoint unchanged, but changes the new point. A positive kappa can cross the original upper band. This is an abstract smooth-response identifiability example; it is not a measured network Hessian or a claim of network realizability.',
        conclusion='One saved endpoint plus anchor gradients cannot validate the assumed response in the new orthogonal direction. Exact calibration and solver KKT certificates do not resolve that missing information. Repeating CPU optimizations of these same inputs cannot constitute independent finite-output evidence.',
        new_model_calls=0,new_optimizer_calls=0,finite_quality_certified=False))
    data_need=p.save('next_real_data_requirements_v1.json',dict(status='CPU_METHOD_ASSESSMENT_COMPLETE_REAL_RESPONSE_STILL_REQUIRED',fixed_CPU_witness_binding=a['solution_binding'],signed_model_review_binding=a['certificate_binding'],identifiability_review_binding=proof,
        objective='Falsify or validate the fixed signed-response scenario on one new real point, comparing actual55 scalar changes with the saved predictions and the predeclared0.5*abs(old residual) innovation bands. No CPU predicted pass is counted as an actual quality pass.',
        prerequisites=['Separately approve a bounded export/execution scope before materializing or evaluating this48-coefficient witness. No new scope is authorized by this record.','Bind the exact theta1 anchor, gradient48 order, saved witness coefficients and full parameter materialization with independent byte/inner-product review before any new model point.','Use an owned deadline/stop mechanism with restored model/RNG state and original process handles closed. Freeze the budget and acceptance source before execution.','Evaluate only the fixed witness without refitting or selecting alternatives based on its output. Use a verified identical cached anchor if its full execution contract matches; otherwise explicitly budget an anchor replay.','Review all173 original native metrics, all1440 physical floors and the existential upper guard in the same budget. The40 unmodeled failures and switched minimum branch cannot be waived.','Compare against both57 current failures and44 earlier failures under identical thresholds. Model agreement and full quality acceptance are separate outcomes; neither authorizes training.'],
        CPU_search_complete_for_this_scope=True,independent_real_validation_points_so_far=0,model_hessian_identified=False,new_GPU_authorized=False,new_full_parameter_export_authorized=False,training_authorized=False,original_actual_failed_metrics=57,previous_real_failed_metrics=44))
    summary=dict(a,status='PASS_CPU_SIGNED_MODEL_FEASIBLE_REAL_RESPONSE_UNVALIDATED',original_CPU_handle_closed=True,parent_seconds=outcome['whole_seconds'],solver_free_review_binding=proof,next_real_data_requirements_binding=data_need,orthogonal_displacement_norm=math.sqrt(on2),original_quality_gates_unchanged=True,
        interpretation='One fixed50%-innovation signed-response scenario is globally feasible inside the original radius, preserving the original gradient and both calibration endpoints through an empirical rank-one quadratic model with q=1. The model is not independently validated. A smooth orthogonal quadratic perturbation can preserve all available calibration information yet cross the new-point gate; further CPU solves cannot supply the missing real response. Actual57/44 failed-metric counts are unchanged.',
        next_step='The CPU assessment is complete. Prepare a separately bounded, fixed-point real-response validation only after its export/execution scope is authorized; do not keep refitting CPU scenarios or launch GPU/training automatically.')
    binding=p.save('execution_summary_20261018_v1.json',summary);target=binding['path']
    notice=f'> **2026-10-18 E345带符号局部响应CPU方案完成，进入真实响应证据边界**：固定一次QP，以旧端点55项带符号偏差构造零步值/原梯度/旧端点均匹配的二阶经验模型，在旧方向投影=1的切片内保留预固定50%残差创新余量；52原指标表达+3物理坐标全部模型条件及独立KKT通过，范数{norm:.8f}<原半径{old["original_radius"]:.8f}，转角{a["angle_degrees_from_old"]:.3f}度。50%为敏感性情景，非实测误差界；55项端点精确拟合是校准而非独立验证。新正交分量范数{math.sqrt(on2):.8f}未测，其二阶响应可在保持旧校准不变时使新点越门，独立构造已证明；同输入继续解CPU不能补此证据。全部173严格指标、1440下界及存在性上界保留，40未建模失败和最小值分支未解除；真实失败仍57项、旧点44项。CPU{a["CPU_seconds"]:.3f}秒、原句柄关闭，无GPU/新输出/完整参数导出/训练/论文修改。下一步需要另行固定预算的唯一真实点验证，不自动启动。见[CPU方案、证书与真实数据要求]({target})。'
    changed=[]
    for path in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        f=ROOT/path;text=f.read_text('utf8');p.c.require('E345带符号局部响应CPU方案完成' not in text,'Unique operational result');pos=0 if path=='PROGRESS.md' else text.index('\n')+1;local=notice.replace('](logs/','](../logs/') if path.startswith('paper-workbench/') else notice;add='\n'+local+'\n\n'
        if path.endswith('tasks.md'):add+='- [x] P1 完成E345带符号经验响应的一次有界CPU求解和独立校准/KKT/不可辨识性复核，固定真实验证需求；无GPU、新输出、完整参数导出、训练或论文修改。\n\n'
        f.write_text(text[:pos]+add+text[pos:],'utf8');changed.append(path)
    f=ROOT/'paper-workbench/experiments.md';lines=f.read_text('utf8').splitlines();p.c.require(not any(x.startswith('| E-345 |') for x in lines),'Unique experiment');i=next(i for i,x in enumerate(lines) if x.startswith('|---'));lines.insert(i+1,f'| E-345 | 起点一致的带符号二阶响应CPU情景 | 一次QP，旧方向投影1、50%预固定经验创新余量 | 55模型行/KKT通过，范数{norm:.8f}<原半径，转角{a["angle_degrees_from_old"]:.3f}度；55旧端点拟合差0 | [CPU方案及证据边界](../{target}) | 校准不等于验证，正交二阶反例证实新方向真实响应未辨识 | 实际失败仍57/旧44，全部173及1440+上界保留；CPU范围完成，需另行有界真实点验证，无自动GPU/导出/训练，论文未改 |');f.write_text('\n'.join(lines)+'\n','utf8');changed.append('paper-workbench/experiments.md')
    for row in plan['protected']:p.c.verify(row)
    final=p.save('final_delivery_verification_v1.json',dict(status='PASS_CPU_SIGNED_SCENARIO_DELIVERED_WITH_REAL_EVIDENCE_BOUNDARY',summary_binding=binding,solver_free_review_binding=proof,next_real_data_requirements_binding=data_need,finalizer_binding=p.c.snapshot(SOURCE)['binding'],operational_bindings=[p.c.snapshot(x)['binding'] for x in changed],protected_bindings=[x['binding'] for x in plan['protected']],original_CPU_handle_closed=True,new_GPU_calls=0,new_model_outputs=0,new_full_parameter_files=0,new_updates=0,paper_files_edited=False,quality='LOCAL_REGRESSION_STOP'))
    print(json.dumps(dict(status=summary['status'],binding=final,norm=norm,orthogonal_norm=math.sqrt(on2))),flush=True)

if __name__=='__main__':main()
