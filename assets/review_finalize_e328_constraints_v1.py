# -*- coding: utf-8 -*-
"""Independently review partial feasibility and reduce missing scalar expressions."""
from pathlib import Path
import json,math,os,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import check_e328_dual_reference_feasibility_v1 as p
from assets.experimental_rollout_pair_quality_v1 import profile

def main():
    start=time.monotonic();plan=p.load('CPU_plan_v1.json');a=p.load('author_review_v1.json');o=p.load('actual_outcome_v1.json');w=p.load('local_activity_feasibility_witness_v1.json');system=p.load('compiled_parameter_constraints_v1.json')
    p.c.require(o['status']=='PASS_CPU_PARTIAL_FEASIBILITY_AND_ORIGINAL_HANDLE_CLOSED' and o['original_process_closed'] and not o['errors'],'Actual CPU result and original process closure')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):p.c.verify(row)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np
    get=lambda k:p.read(plan['inputs'][k]['binding']['path'])
    G=np.asarray(get('Gram')['parameter_Gram']);norms=np.sqrt(np.diag(G));R=G/np.outer(norms,norms);alpha=np.asarray(w['small_matrix_coefficients']);F=np.asarray(w['constraint_mapping']);S=np.asarray(w['active_signed_normals']);b=np.asarray(w['active_signed_bounds']);mu=np.asarray(w['dual_multipliers']);scale=w['response_scale'];z=G@alpha/norms/scale
    rows=system['known_energy_constraints'];row_norm=np.sqrt(np.diag(F@G@F.T));A=F*norms[None,:]/row_norm[:,None];l=np.array([r['lower_change'] for r in rows])/row_norm/scale;u=np.array([r['upper_change'] for r in rows])/row_norm/scale
    q=alpha*norms/scale;primal=max(0.,float((l-A@z).max()),float((A@z-u).max()));station=float(np.abs(q+S.T@mu).max());comp=float(np.abs(mu*(S@z-b)).max());obj=.5*float(alpha@G@alpha)/scale**2;dual=float(-b@mu-.5*mu@(S@R@S.T)@mu);gap=obj-dual
    p.c.require(min(mu)>=-1e-10 and max(primal,station,comp,abs(gap))<plan['KKT_tolerance'],'Independent raw-Gram primal/dual certificate, no second solve')
    p.c.require(np.allclose(F@G@alpha,w['physical_response_products'],atol=1e-12,rtol=1e-9),'All49 stored energy responses independently recovered')
    old=get('old_solution');norm=math.sqrt(float(alpha@G@alpha));original_G=np.asarray(get('old_proposal')['full_Gram_matrix']);joint=np.zeros(9);joint[6]=1.;joint[7]=.125
    original_bound=min(math.sqrt(original_G[8,8]),-.5*original_G[6,8]/math.sqrt(original_G[6,6]),-.5*float(joint@original_G[:,8])/math.sqrt(float(joint@original_G@joint)))
    p.c.require(math.isclose(original_bound,old['maximum_correction_norm'],abs_tol=1e-12),'Independent original Cauchy backward-preserving radius')
    p.c.require(math.isclose(norm,w['correction_norm'],abs_tol=1e-12) and norm<=original_bound,'Same partial witness within prior bound')
    # Every pending criterion stays in the gate. The following DAG only removes
    # duplicate gradient-expression work, using exact original reductions.
    previous_plan=p.read('logs/e327_finite_failure_attribution_20261018/CPU_plan_v1.json');source_row=next(x for x in previous_plan['sources'] if x['binding']['path']=='utils/rollout_objectives.py');p.c.verify(source_row)
    refs=get('references')['metrics'];anchor=get('anchor_metrics')['metrics']['six_full_group_proposed_point'];candidate=get('candidate_metrics')['metrics']['restored_proposed_point'];profiles={k:profile(m) for k,m in [('B1',refs['baseline_B1']),('CFM',refs['CFM_proposed_point']),('anchor',anchor),('candidate',candidate)]}
    quality=get('quality');caps={r['metric']:r['required_maximum'] for r in quality['requirements']};unknown={r['metric']:r for r in system['unrepresented_quality_constraints']};face_terms=get('activity')['derived_composite_face_gradient']['terms'];face_weights={k.split('/')[0]:v for k,v in face_terms.items()}
    orders={'gesture_pose':0,'gesture_velocity':1,'gesture_acceleration':2,'gesture_jerk':3,'face_reconstruction':0,'face_velocity':1,'face_acceleration':2,'face_jerk':3};derived={};primitive={}
    for key,row in unknown.items():
        bits=key.split('/')
        if bits[0]=='component_mse' and bits[2]=='full':
            order=orders[bits[1]];total=60-order;seam=3 if order==0 else 3*order
            derived[key]=dict(kind='nonnegative_weighted_sum',terms={f'{bits[0]}/{bits[1]}/seam/{bits[3]}':seam/total,f'{bits[0]}/{bits[1]}/interior/{bits[3]}':(total-seam)/total},definition='Original cold-start support; full is disjoint seam union interior')
        elif bits[0]=='component_mse' and bits[1].startswith('face_') and bits[3]=='face':
            derived[key]=dict(kind='nonnegative_weighted_sum',terms={f'{bits[0]}/{bits[1]}/{bits[2]}/{g}':v for g,v in face_weights.items()},definition='Exact coefficient-wise squared-error partition into mouth/jaw and other face')
        elif bits[0]=='max_adjacent_angle_radians' and bits[1]=='full':
            derived[key]=dict(kind='maximum',terms={f'{bits[0]}/seam/{bits[2]}':1.,f'{bits[0]}/interior/{bits[2]}':1.},definition='Full angular maximum equals max of disjoint seam/interior maxima; no frozen active branch assumed')
        else:primitive[key]=row
    def evaluate(key,values,stack=()):
        p.c.require(key not in stack,'Acyclic quality dependency graph')
        if key not in derived:return values[key]
        d=derived[key];terms=[(v,evaluate(k,values,stack+(key,))) for k,v in d['terms'].items()]
        return sum(v*x for v,x in terms) if d['kind']=='nonnegative_weighted_sum' else max(x for v,x in terms)
    checks=[]
    for key in derived:
        for label,values in profiles.items():
            value=evaluate(key,values);expected=values[key];p.c.require(math.isclose(value,expected,abs_tol=1e-9,rel_tol=1e-10),'Exact source reduction matches each real cached endpoint');checks.append(dict(metric=key,point=label,absolute_error=abs(value-expected)))
        # Positivity/max monotonicity makes the original dual-reference cap safe.
        implied=evaluate(key,caps);p.c.require(implied<=caps[key]+1e-9*max(1.,caps[key]),'Protecting primitive caps implies the derived original criterion, without relaxing its threshold');derived[key]['implied_upper_from_primitive_caps']=implied;derived[key]['original_required_maximum']=caps[key]
    p.c.require(len(primitive)==79 and len(derived)==45 and len(checks)==180 and set(primitive)|set(derived)==set(unknown),'All124 pending criteria accounted for; 79 expressions plus45 exact reductions')
    primitive_categories={k:sum(x.startswith(k+'/') for x in primitive) for k in ('amplitude_absolute_error','component_mse','max_adjacent_angle_radians','face_range_absolute_error')}
    inventory=p.save('remaining_expression_dependency_inventory_v1.json',dict(status='UNVERIFIED_PARAMETER_EXPRESSIONS_79_PRIMITIVE_PLUS45_EXACT_DERIVED',primitives=list(primitive.values()),derived=derived,primitive_count=79,derived_count=45,primitive_categories=primitive_categories,
        real_endpoint_reduction_checks=checks,original_objective_source=source_row['binding'],original173_gate_retained=True,requires_no_new_GPU_for_this_inventory=True,
        caveat='79 is a count of pending primitive scalar expressions, not a required number of parameter VJPs. Output-cotangent rank/span analysis may reduce it further. The max reduction is an exact function identity and does not assume a differentiable fixed active endpoint.',
        next_CPU_step='Construct the real output cotangents for these primitive expressions at the frozen anchor; verify against saved native metrics, check span/rank against earned42 energy output covectors, and only then plan any missing parameter VJP.',new_GPU_calls=0,new_model_evaluations=0))
    verified=p.save('independent_partial_feasibility_review_v1.json',dict(status='PASS_PARTIAL49_CERTIFICATE_AND_MISSING_EXPRESSION_DAG',source_binding=p.c.snapshot('assets/review_finalize_e328_constraints_v1.py')['binding'],independent_certificate=dict(primal=primal,stationarity=station,complementarity=comp,scaled_objective_gap=gap),extra_QP_solves=0,
        inventory_binding=inventory,known49_feasible=True,full173_feasibility_certified=False,known_partial_solution_not_materialized=True,new_GPU_calls=0,seconds=time.monotonic()-start))
    summary=dict(status='PASS_CPU_PARTIAL49_FEASIBILITY_FULL173_STILL_INCOMPLETE',compiled_system_binding=a['compiled_system_binding'],partial_witness_binding=a['local_feasibility_witness_binding'],independent_review_binding=verified,remaining_inventory_binding=inventory,
        original_criteria=173,known_activity_conditions=49,existing_individual_conditions=42,derived_face_conditions=7,known_gradient_rank=42,unknown_criteria=124,unknown_primitive_expressions=79,unknown_exactly_derived_expressions=45,unknown_primitive_categories=primitive_categories,
        partial_minimum_correction_norm=norm,existing_backward_preserving_norm_bound=w['maximum_existing_backward_preserving_norm'],partial_within_existing_bound=True,independent_KKT=dict(primal=primal,stationarity=station,complementarity=comp,scaled_objective_gap=gap),
        saved_endpoint_energy_equivalence_checks=196,saved_endpoint_dependency_checks=180,full173_optimization_blocked=True,missing_expressions_are_not_zero_filled=True,
        current_old_candidate_known_criterion_failures=a['current_known_condition_failures'],current_old_candidate_unknown_criterion_failures=a['current_unrepresented_condition_failures'],
        CPU_seconds=a['CPU_seconds'],parent_seconds=o['whole_seconds'],CPU_peak_RSS_bytes=a['CPU_peak_RSS_bytes'],original_process_closed=True,new_small_matrix_parameter_solutions=1,new_full_parameter_files=0,new_model_evaluations=0,new_GPU_calls=0,new_parameter_VJPs=0,new_updates=0,training_authorized=False,paper_files_edited=False,quality='LOCAL_REGRESSION_STOP',
        next_step='CPU-only real output-cotangent construction and span/rank reuse audit for the79 primitive expressions. No new GPU task or complete parameter-vector export is admitted by this partial feasibility result.')
    binding=p.save('execution_summary_20261018_v1.json',summary);target=binding['path']
    notice=f'> **2026-10-18 E328双参照CPU约束检查完成**：173项逐项编译；已有42能量梯度+7面部加权恢复可表达49项，秩42。唯一小矩阵最小范数见证{norm:.8f}<既定上限{w["maximum_existing_backward_preserving_norm"]:.8f}，独立KKT通过；仅局部49幅度条件可行，未导出新完整参数文件。其余124条件保持未核验，可由79基础表达+45精确归约组织（不是79次GPU回传承诺）；196端点等价与180真实指标归约核对通过，完整173求解入口拒绝缺失表达。CPU{a["CPU_seconds"]:.3f}秒；GPU/模型运行/更新0，质量STOP及论文保持。见[CPU可行性与剩余表达清单]({target})。'
    changed=[]
    for path in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        f=ROOT/path;text=f.read_text(encoding='utf8');p.c.require('E328双参照CPU约束检查完成' not in text,'One current operational record');pos=0 if path=='PROGRESS.md' else text.index('\n')+1;local=notice.replace(']('+p.NS,'](../'+p.NS) if path.startswith('paper-workbench/') else notice;add='\n'+local+'\n\n'
        if path.endswith('tasks.md'):add+='- [x] P1 接入完整173双参照要求，核验49已知幅度条件的小矩阵可行性，逐项登记124缺失条件及79基础表达/45归约；无新模型点、完整参数文件、GPU、训练或论文修改。\n\n'
        f.write_text(text[:pos]+add+text[pos:],encoding='utf8');changed.append(path)
    f=ROOT/'paper-workbench/experiments.md';lines=f.read_text(encoding='utf8').splitlines();p.c.require(not any(x.startswith('| E-328 |') for x in lines),'Unique experiment ID');i=next(i for i,x in enumerate(lines) if x.startswith('|---'))
    lines.insert(i+1,f'| E-328 | 双参照约束编译与局部可行性 | CPU复用42 Gram，7面部恢复，无模型或完整参数导出 | 已知49条件局部见证范数{norm:.8f}<上限{w["maximum_existing_backward_preserving_norm"]:.8f}；未知124条件整理为79基础+45归约 | [CPU结果与缺口清单](../{target}) | 独立KKT、196端点等价、180真实归约通过，原CPU句柄关闭 | 不是完整173可行或质量通过；未核验条件阻止完整求解，无GPU/更新/论文修改 |')
    f.write_text('\n'.join(lines)+'\n',encoding='utf8');changed.append('paper-workbench/experiments.md')
    for row in plan['protected']:p.c.verify(row)
    final=p.save('final_delivery_verification_v1.json',dict(status='PASS_PARTIAL_CONSTRAINT_FEASIBILITY_AND_SCOPE_PRESERVATION',summary_binding=binding,independent_review_binding=verified,inventory_binding=inventory,operational_bindings=[p.c.snapshot(x)['binding'] for x in changed],protected_bindings=[x['binding'] for x in plan['protected']],full173_admitted=False,new_GPU_calls=0,new_full_parameter_files=0,new_updates=0,paper_files_edited=False))
    print(json.dumps(dict(status=summary['status'],binding=final,known=49,pending_primitive=79,pending_derived=45,norm=norm)),flush=True)

if __name__=='__main__':main()
