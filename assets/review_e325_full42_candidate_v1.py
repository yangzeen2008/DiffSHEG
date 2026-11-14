"""Independent saved-certificate review and operational delivery; no model."""
from pathlib import Path
import json,math,os,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import solve_e325_full42_bounded_correction_v1 as p

def main():
    start=time.monotonic();plan=p.load('CPU_plan_v1.json');a=p.load('author_review_v1.json');o=p.load('actual_outcome_v1.json');s=p.load('coefficient_solution_v1.json')
    p.c.require(a['status']=='PASS_ONE_FULL42_BOUNDED_CPU_CANDIDATE_ONLY' and o['status']=='PASS_CPU_CASE_AND_ORIGINAL_PROCESS_CLOSED' and o['original_process_handle_closed'] and not o['errors'],'Actual worker success and original CPU process closure')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):p.c.verify(row)
    p.c.require(p.c.snapshot(a['candidate_binding']['path'])['binding']==a['candidate_binding'],'Independent complete saved candidate SHA')
    p.c.require(a['solution_binding']==p.c.snapshot(p.NS+'/coefficient_solution_v1.json')['binding'],'Exact frozen single-solution bytes')
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np
    from assets.individual_region_basis_e313_v1 import coefficient_matrices
    get=lambda k:p.read(plan['inputs'][k]['binding']['path'])
    G=np.asarray(get('checkpoint')['parameter_Gram']);rows=get('intervals')['interval_rows'];bounds=get('bounds')['intervals'];spec=get('design')['spec'];norms=np.sqrt(np.diag(G));R=G/np.outer(norms,norms)
    alpha=np.asarray(s['coefficients']);scale=s['normalized_response_scale'];z=G@alpha/norms/scale;l=np.array([r['lower_rhs'] for r in rows])/norms/scale;u=np.array([r['upper_rhs'] for r in rows])/norms/scale
    ml=np.asarray(s['lower_dual']);mu=np.asarray(s['upper_dual']);q=alpha*norms/scale
    primal=max(0.,float((l-z).max()),float((z-u).max()));dual=max(0.,float(-ml.min()),float(-mu.min()));station=float(np.abs(q-ml+mu).max());comp=float(max(np.abs(ml*(z-l)).max(),np.abs(mu*(u-z)).max()))
    primal_obj=.5*float(alpha@G@alpha)/scale**2;dual_obj=float(ml@l-mu@u-.5*(ml-mu)@R@(ml-mu));gap=primal_obj-dual_obj
    checks=dict(primal=primal,dual=dual,stationarity=station,complementarity=comp,scaled_objective_gap=gap)
    p.c.require(all(abs(v)<=plan['KKT_tolerance'] for v in checks.values()),'Independent unsolved primal-dual certificate')
    B,C=coefficient_matrices(spec,np);p.c.require(np.allclose(C.T@alpha,a['native_raw_basis_coefficients'],atol=1e-12,rtol=1e-8),'Original individual-to-basis coefficient equation')
    actual=np.asarray(a['all42_streamed_products']);p.c.require(np.allclose(actual,G@alpha,atol=plan['scalar_abs'],rtol=plan['scalar_rel']),'Actual full-coordinate products vs original Gram')
    p.c.require(math.isclose(float(alpha@G@alpha),a['saved_correction_squared_norm'],abs_tol=1e-12,rel_tol=1e-7),'Saved correction norm agrees with unique mathematical solution')
    norm=math.sqrt(a['saved_correction_squared_norm']);p.c.require(norm<=s['maximum_correction_norm'] and a['saved_CFM_backward_product']<=.5*s['original_CFM_product'] and a['saved_joint_backward_product']<=.5*s['original_joint_product'],'Saved parameter file bounded and original backward checks passed')
    regions=[]
    for r,v in zip(rows,actual):
        b=bounds[r['key']];violation=max(0.,r['lower_rhs']-v,v-r['upper_rhs']);p.c.require(violation<=plan['scalar_abs'],'Every original interval, including19 already legal rows')
        regions.append(dict(region=r['key'],anchor_energy=r['energy'],anchor_legal=r['currently_admissible'],original_lower=b['lower_energy'],original_upper=b['upper_energy'],linearized_energy=r['energy']+float(v),linearized_change=float(v),linearized_violation=float(violation),finite_output_evaluated=False))
    verification=p.save('independent_certificate_review_v1.json',dict(status='PASS_SAVED_CANDIDATE_AND_INDEPENDENT_KKT_CPU_REVIEW',source_binding=p.c.snapshot('assets/review_e325_full42_candidate_v1.py')['binding'],
        candidate_binding=a['candidate_binding'],solution_binding=a['solution_binding'],certificate=checks,complete_saved_SHA_independently_rechecked=True,extra_QP_solutions=0,new_GPU_calls=0,new_updates=0,seconds=time.monotonic()-start))
    summary=dict(status='PASS_CPU_FULL42_BOUNDED_CANDIDATE_DELIVERY',candidate_binding=a['candidate_binding'],source_review=p.c.snapshot(p.NS+'/author_review_v1.json')['binding'],independent_review_binding=verification,
        outcome_binding=p.c.snapshot(p.NS+'/actual_outcome_v1.json')['binding'],correction_norm=norm,maximum_correction_norm=s['maximum_correction_norm'],
        correction_fraction_of_original_displacement=norm/s['original_displacement_norm'],ratio_to_old_six_merit_correction=norm/s['old_six_merit_correction_norm'],
        original_violating_activity_regions=sum(not r['currently_admissible'] for r in rows),already_legal_regions=sum(r['currently_admissible'] for r in rows),
        all42_linearized_intervals_verified=True,max_physical_linearized_violation=a['all42_linearized_physical_bound_max_violation'],active_lower=len(s['active_lower']),active_upper=len(s['active_upper']),independent_KKT=checks,regions=regions,
        saved_CFM_backward_product=a['saved_CFM_backward_product'],saved_joint_backward_product=a['saved_joint_backward_product'],CFM_backward_retained_fraction=a['saved_CFM_backward_product']/s['original_CFM_product'],joint_backward_retained_fraction=a['saved_joint_backward_product']/s['original_joint_product'],
        backward_reference='Original theta0 covectors; not a fresh theta1 gradient or finite loss measurement',
        full_coordinates=a['full_coordinates'],fully_SHA_verified_original_inputs=a['fully_SHA_verified_original_inputs'],worker_seconds=a['CPU_seconds'],parent_seconds=o['whole_seconds'],CPU_peak_RSS_bytes=a['CPU_peak_RSS_bytes'],original_process_closed=True,
        new_parameter_solutions=1,new_materialized_displacements=1,new_model_evaluations=0,new_GPU_calls=0,new_parameter_VJPs=0,new_updates=0,
        quality='NOT_EVALUATED',original_173_quality_metrics_certified=False,finite_step_feasibility_certified=False,training_authorized=False,paper_files_edited=False,
        next_step='Prepare a single existing-candidate finite output check, reusing verified anchor outputs, original42 activity intervals and all173 original quality metrics; no gradient rerun, solve, training or automatic extra candidate.')
    binding=p.save('execution_summary_20261018_v1.json',summary);target=binding['path']
    notice=f'> **2026-10-18 E325完整42约束CPU候选完成**：唯一最小范数修正及完整156042224坐标位移文件已保存、回读SHA通过；修正范数{norm:.8f}，低于保留原回传下降量一半的上限{s["maximum_correction_norm"]:.8f}（原步长的{100*summary["correction_fraction_of_original_displacement"]:.2f}%）。42活动区间的一阶模型复核通过，独立KKT证书通过；实际保存向量的原CFM/联合回传内积{a["saved_CFM_backward_product"]:.6f}/{a["saved_joint_backward_product"]:.6f}。原45文件SHA通过，CPU{a["CPU_seconds"]:.2f}秒，所属进程关闭。仅候选：真实42活动与173质量未评估；无GPU/新推理/学习更新/论文修改。见[CPU候选结果]({target})。'
    changed=[]
    for path in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        f=ROOT/path;text=f.read_text(encoding='utf8');p.c.require('E325完整42约束CPU候选完成' not in text,'One current operational record');pos=0 if path=='PROGRESS.md' else text.index('\n')+1
        local=notice.replace(']('+p.NS,'](../'+p.NS) if path.startswith('paper-workbench/') else notice
        add='\n'+local+'\n\n'
        if path.endswith('tasks.md'):add+='- [x] P1 用全部42参数行求唯一有界最小范数修正，保存完整位移并复核KKT、原始文件、原回传目标；未做新模型推理或训练。\n\n'
        f.write_text(text[:pos]+add+text[pos:],encoding='utf8');changed.append(path)
    f=ROOT/'paper-workbench/experiments.md';lines=f.read_text(encoding='utf8').splitlines();p.c.require(not any(x.startswith('| E-325 |') for x in lines),'Unique experiment ID');i=next(i for i,x in enumerate(lines) if x.startswith('|---'))
    lines.insert(i+1,f'| E-325 | 完整42原区间有界最小范数CPU候选 | 固定theta1/B1，单解，完整156042224坐标文件，无模型运行 | 范数{norm:.8f}，上限{s["maximum_correction_norm"]:.8f}；一阶42/42，独立KKT及45原文件SHA通过；CPU{a["CPU_seconds"]:.2f}秒 | [候选与实际复核](../{target}) | 保存文件回读、原CFM/联合回传下降与原进程关闭通过 | 仅局部线性候选，有限步及173质量未评估；未调用GPU/训练/写论文 |')
    f.write_text('\n'.join(lines)+'\n',encoding='utf8');changed.append('paper-workbench/experiments.md')
    for row in plan['protected']:p.c.verify(row)
    final=p.save('final_delivery_verification_v1.json',dict(status='PASS_ONE_BOUNDED_CPU_CANDIDATE_NO_PAPER_EDITS',summary_binding=binding,independent_review_binding=verification,
        operational_bindings=[p.c.snapshot(x)['binding'] for x in changed],protected_bindings=[r['binding'] for r in plan['protected']],paper_files_edited=False,new_model_evaluations=0,new_GPU_calls=0,new_updates=0,original_process_closed=True))
    print(json.dumps(dict(status='PASS_ONE_BOUNDED_CPU_CANDIDATE_NO_PAPER_EDITS',binding=final,correction_norm=norm,maximum_norm=s['maximum_correction_norm'],actual_CFM_product=a['saved_CFM_backward_product'],actual_joint_product=a['saved_joint_backward_product'])),flush=True)

if __name__=='__main__':main()
