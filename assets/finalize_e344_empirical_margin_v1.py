"""Deliver the CPU sensitivity bracket with an independent scalar upper proof."""
import json,math,sys
from pathlib import Path
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import assess_e344_empirical_margin_v1 as p
SOURCE='assets/finalize_e344_empirical_margin_v1.py'

def main():
    p.c.framework_free();plan=p.load('CPU_plan_v1.json');a=p.load('author_review_v1.json');outcome=p.load('actual_outcome_v1.json')
    p.c.require(outcome['status']=='PASS_CPU_MARGIN_AND_ORIGINAL_HANDLE_CLOSED' and outcome['original_process_closed'] and not outcome['errors'],'Actual CPU assessment and original handle closed')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):p.c.verify(row)
    for key in ('solution_binding','certificate_binding'):p.c.require(p.c.snapshot(a[key]['path'])['binding']==a[key],'Fixed actual assessment artifacts')
    solution=p.read(a['solution_binding']['path']);old=p.read(plan['inputs']['solution']['binding']['path']);env=p.load('independent_native_contract_and_empirical_envelope_v1.json');G=old['parameter_Gram48'];F=old['constraint_mapping'];alpha=solution['small_matrix_witness_coefficients'];tau=solution['witness_tau'];m=[r['absolute_envelope'] for r in env['rows']]
    # Pure Python independent calculations, without importing NumPy or a solver.
    ga=[math.fsum(x*y for x,y in zip(row,alpha)) for row in G];responses=[math.fsum(x*y for x,y in zip(row,ga)) for row in F];norm=math.sqrt(math.fsum(x*y for x,y in zip(alpha,ga)));slacks=[];ceilings=[]
    for i,(lo,hi) in enumerate(zip(old['lower_changes'],old['upper_changes'])):
        if lo is not None:slacks.append(responses[i]-lo-tau*m[i])
        if hi is not None:slacks.append(hi-responses[i]-tau*m[i])
        if lo is not None and hi is not None and m[i]>0:ceilings.append(((hi-lo)/(2*m[i]),i))
    ceiling,index=min(ceilings);label=old['constraint_order'][index];radius=old['original_radius'];width=old['upper_changes'][index]-old['lower_changes'][index];remaining_halfwidth=width/2
    p.c.require(min(slacks)>=-1e-10 and math.isclose(norm,solution['witness_norm'],abs_tol=1e-12) and norm<=radius,'Independent raw55 padded witness inside original radius')
    p.c.require(math.isclose(ceiling,a['LP_tau_dual_upper'],abs_tol=1e-12) and tau<=ceiling<1,'Independent single-interval upper ceiling matches global LP dual')
    proof=p.save('independent_interval_width_upper_and_witness_review_v1.json',dict(status='PASS_SOLVER_FREE_INTERVAL_UPPER_AND_RAW55_WITNESS',blocking_metric=label,original_interval_width=width,observed_absolute_energy_remainder=m[index],maximum_symmetric_padding=remaining_halfwidth,upper_tau=ceiling,feasible_within_radius_tau=tau,within_radius_maximum_tau_bracket=[tau,ceiling],minimum_padded_slack=min(slacks),witness_norm=norm,original_radius=radius,minimum_empirical_remainder_reduction_fraction_for_full_symmetric_coverage=1-ceiling,
        proof='Any scalar prediction in an interval of width w has two-sided slack at most w/2. Requiring tau*abs(saved remainder) on both sides implies tau<=w/(2*abs(saved remainder)), independent of the gradient basis, direction and norm radius. The separately recomputed55-row witness attains the lower bracket within the original radius.',
        energy_units_not_native_amplitude_error=True,scientific_thresholds_unchanged=True,new_optimizer_calls=0,not_a_new_direction_remainder_bound=True,does_not_rule_out_signed_compensation_or_an_actual_passing_point=True))
    next_=p.save('next_method_decision_v1.json',dict(status='NO_AUTOMATIC_GPU_OR_POINT_PROMOTION',CPU_conclusion='An alternative direction has nonzero empirical interior slack inside the original radius, but a full symmetric envelope of the old observed residual is impossible already in one left-finger interval. Additional basis directions or a larger radius cannot fix this scalar interval-width obstruction under the same residual assumption.',blocking_metric=label,original_caps_retained=True,full173_and1440_plus_existential_upper_retained=True,
        next_scope='Before another model point, define how a revised local response model or a smaller relinearized step would reduce or sign-control the residual at the blocking interval. Signed residual replay may be assessed on CPU only as an empirical scenario; it is not a guarantee or a reason to promote a point. Account for40 failures among119 unavailable expressions and the switched physical-min branch. Any new GPU point requires a separately bounded execution decision.',
        unchanged_actual_results=dict(current_E342_failed=57,previous_E326_failed=44),new_GPU_authorized=False,new_full_parameter_export_authorized=False,training_authorized=False))
    summary=dict(a,status='PASS_CPU_EMPIRICAL_MARGIN_BRACKET_FINITE_QUALITY_UNRESOLVED',original_CPU_handle_closed=True,parent_seconds=outcome['whole_seconds'],independent_scalar_proof_binding=proof,next_method_decision_binding=next_,blocking_metric=label,independent_interval_upper_tau=ceiling,independent_radius_feasible_tau=tau,minimum_bottleneck_residual_reduction_fraction=1-ceiling,
        interpretation='CPU-only sensitivity result: alternative direction supports82.0437% of the old absolute scalar residual envelope inside the original radius; no direction can support more than82.8724% because of one original left-finger interval width. This is not a bound on new-direction model error or a measured quality improvement. Current actual57 failed metrics and previous44 remain unchanged; no finite point was evaluated.')
    binding=p.save('execution_summary_20261018_v1.json',summary);target=binding['path']
    notice=f'> **2026-10-18 E344换方向与内点余量CPU评估完成**：固定一次LP上限及一次最小范数QP，替代方向转角{a["angle_degrees_from_old"]:.3f}度、范数{norm:.8f}<原半径{radius:.8f}，可容纳旧真实点逐行绝对残差的{100*tau:.4f}%；独立区间宽度证明上限{100*ceiling:.4f}%，瓶颈为左手指0:10幅度能量带，完整100%对称包络在任何方向/半径下均不可行。此结论只针对固定实测残差包络；新方向残差未知，至少需将该瓶颈残差降低{100*(1-ceiling):.4f}%才消除该必要条件障碍，仍不充分。55行原约束、173严格门、1440下界及存在性上界保持；其余119表达中的40项真实失败和最小值分支待解决。当前真实点仍失败57项、早前点44项，无质量提升声明。CPU{a["CPU_seconds"]:.3f}秒、原句柄关闭，无GPU/新输出/参数导出/训练/论文修改。见[余量区间、替代方向与独立证明]({target})。'
    changed=[]
    for path in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        f=ROOT/path;text=f.read_text('utf8');p.c.require('E344换方向与内点余量CPU评估完成' not in text,'Unique completed result');pos=0 if path=='PROGRESS.md' else text.index('\n')+1;local=notice.replace('](logs/','](../logs/') if path.startswith('paper-workbench/') else notice;add='\n'+local+'\n\n'
        if path.endswith('tasks.md'):add+='- [x] P1 完成E344固定CPU余量上限/替代方向，独立证实82.0437%可行与82.8724%区间上限，保留原全部质量门；未启动GPU、新点、参数导出或训练。\n\n'
        f.write_text(text[:pos]+add+text[pos:],'utf8');changed.append(path)
    f=ROOT/'paper-workbench/experiments.md';lines=f.read_text('utf8').splitlines();p.c.require(not any(x.startswith('| E-344 |') for x in lines),'Unique experiment');i=next(i for i,x in enumerate(lines) if x.startswith('|---'));lines.insert(i+1,f'| E-344 | 换方向与实测残差余量CPU评估 | 固定48实测方向，一次LP+一次QP，无模型 | 半径内82.0437%包络可行，区间宽度独立上限82.8724%；范数{norm:.8f}、转角{a["angle_degrees_from_old"]:.3f}度 | [CPU结果和独立证书](../{target}) | 全100%对称包络受左手指0:10能量带宽阻挡；扩方向/半径不能消除此障碍 | 单端点经验情景，真实质量仍57失败、旧点44；40未建模失败及最小值分支仍在，不导出参数、不自动GPU/训练，论文未改 |');f.write_text('\n'.join(lines)+'\n','utf8');changed.append('paper-workbench/experiments.md')
    for row in plan['protected']:p.c.verify(row)
    final=p.save('final_delivery_verification_v1.json',dict(status='PASS_CPU_MARGIN_BRACKET_AND_ORIGINAL_GATES_RETAINED',summary_binding=binding,independent_scalar_proof_binding=proof,next_method_decision_binding=next_,finalizer_binding=p.c.snapshot(SOURCE)['binding'],operational_bindings=[p.c.snapshot(x)['binding'] for x in changed],protected_bindings=[r['binding'] for r in plan['protected']],original_CPU_handle_closed=True,new_GPU_calls=0,new_model_outputs=0,new_full_parameter_files=0,new_updates=0,paper_files_edited=False,quality='LOCAL_REGRESSION_STOP'))
    print(json.dumps(dict(status=summary['status'],binding=final,tau_bracket=[tau,ceiling],norm=norm)),flush=True)

if __name__=='__main__':main()
