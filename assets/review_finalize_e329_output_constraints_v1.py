# -*- coding: utf-8 -*-
"""Independent cotangent reuse review and full173 output-constraint manifest."""
from pathlib import Path
import json,math,os,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import audit_e329_real_output_cotangents_v1 as p
from assets.experimental_rollout_pair_quality_v1 import profile

def main():
    start=time.monotonic();plan=p.load('CPU_plan_v1.json');a=p.load('author_review_v1.json');o=p.load('actual_outcome_v1.json');reuse=p.load('prospective_parameter_pullback_reuse_v1.json')
    p.c.require(o['status']=='PASS_CPU_OUTPUT_COTANGENTS_AND_ORIGINAL_HANDLE_CLOSED' and o['original_process_closed'] and not o['errors'],'Actual CPU completion and original process closure')
    p.c.require(a['passed_derivative_checks']==a['expected_derivative_checks']==316 and len(a['derived_gradient_checks'])==45 and a['old42_max_coordinate_error']==0,'Every frozen real-output derivative check passed')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):p.c.verify(row)
    p.c.require(p.c.snapshot(a['cotangent_bank_binding']['path'])['binding']==a['cotangent_bank_binding'],'Complete saved real cotangent bytes')
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np
    with np.load(ROOT/a['cotangent_bank_binding']['path'],allow_pickle=False) as z:known=z['known42'].copy();primitive=z['primitive79'].copy();recovery=z['raw_recovery_coefficients'].copy()
    keys=reuse['known_region_order'];metrics=reuse['primitive_metric_order'];indices=reuse['selected_new_primitive_indices'];basis=np.vstack([known,primitive[indices]]);norms=np.linalg.norm(basis,axis=1);normalized=basis/norms[:,None]
    sv=np.linalg.svd(normalized,compute_uv=False);rank=int(np.count_nonzero(sv>1e-10*sv[0]));p.c.require(rank==42+a['extra_output_rank']==117,'Independent rank of the original plus selected output covectors')
    err=np.linalg.norm(primitive-recovery@basis,axis=1)/np.linalg.norm(primitive,axis=1);p.c.require(float(err.max())<1e-8 and np.allclose(recovery,reuse['raw_recovery_coefficients'],atol=1e-12,rtol=1e-10),'Independent full-coordinate recovery of every79 real primitive cotangent')
    system_path='logs/e328_dual_reference_feasibility_20261018/compiled_parameter_constraints_v1.json';system=p.read(system_path);previous=p.read('logs/e328_dual_reference_feasibility_20261018/execution_summary_20261018_v1.json')
    p.c.require(p.c.snapshot(system_path)['binding']==previous['compiled_system_binding'],'Same frozen original173 requirements')
    inventory=p.read(plan['inputs']['inventory']['binding']['path']);anchor=p.read(plan['inputs']['native_metrics']['binding']['path'])['metrics']['six_full_group_proposed_point'];anchor_profile=profile(anchor)
    coef={key:recovery[i] for i,key in enumerate(metrics)};known_idx={key:i for i,key in enumerate(keys)};known_conditions={row['metric']:row for row in system['known_energy_constraints']}
    def coefficient(metric,stack=()):
        p.c.require(metric not in stack,'Acyclic original quality-expression graph')
        if metric in coef:return coef[metric]
        row=inventory['derived'][metric]
        if row['kind']=='nonnegative_weighted_sum':value=sum(weight*coefficient(key,stack+(metric,)) for key,weight in row['terms'].items())
        else:
            terms=list(row['terms']);values=[anchor_profile[key] for key in terms];p.c.require(values[0]!=values[1],'Unique same-anchor full maximum branch');value=coefficient(terms[int(np.argmax(values))],stack+(metric,))
        coef[metric]=value;return value
    constraints=[];coefficient_rows=[]
    for row in system['quality_records']:
        metric=row['metric'];parts=metric.split('/');out=dict(metric=metric,original_required_maximum=row['required_maximum'],scientific_tolerance=0)
        if metric in known_conditions:
            r=known_conditions[metric];value=np.zeros(117)
            for key,weight in r['terms'].items():value[known_idx[key]]=weight
            out.update(representation='physical_energy_interval',anchor_value=r['anchor_energy'],lower_change=r['lower_change'],upper_change=r['upper_change'])
        elif parts[0]=='amplitude_absolute_error':
            value=coefficient(metric);begin,end=map(int,parts[2].split(':'));pred=anchor['full_unit_amplitude']['prediction'] if parts[1]=='full' else anchor['amplitude']['prediction'][begin//10];target=anchor['full_unit_amplitude']['target'] if parts[1]=='full' else anchor['amplitude']['target'][begin//10]
            energy=pred[parts[3]][parts[4]]**2;truth=target[parts[3]][parts[4]];error=row['required_maximum'];out.update(representation='physical_energy_interval',anchor_value=energy,lower_change=max(0.,truth-error)**2-energy,upper_change=(truth+error)**2-energy)
        else:
            value=coefficient(metric);out.update(representation='original_metric_linearization',anchor_value=anchor_profile[metric],lower_change=None,upper_change=row['required_maximum']-anchor_profile[metric])
        p.c.require(value.shape==(117,) and np.isfinite(value).all(),'Every173 output-gradient row has a finite expression');coefficient_rows.append(value);constraints.append(out)
    matrix=np.stack(coefficient_rows);p.c.require(matrix.shape==(173,117) and sum(r['representation']=='physical_energy_interval' for r in constraints)==56,'173 original conditions,56 energy bands and117 other metrics')
    # Selected new rows have not been pulled through the model; never count them
    # as verified parameter constraints merely because their output gradients exist.
    with (p.OUT/'full173_output_constraint_coefficients_v1.npz').open('xb') as f:np.savez_compressed(f,coefficients=matrix)
    coefficient_binding=p.c.snapshot(p.NS+'/full173_output_constraint_coefficients_v1.npz')['binding']
    aliases=[]
    basis_labels=['existing_energy:'+k for k in keys]+['new_primitive:'+metrics[i] for i in indices]
    for i,key in enumerate(metrics):
        if i in indices:continue
        significant=[dict(source=basis_labels[j],coefficient=float(v)) for j,v in enumerate(recovery[i]) if abs(v)>1e-8];aliases.append(dict(metric=key,local_terms=significant,raw_reconstruction_relative_L2=float(err[i]),scope='Same frozen output and uniquely active branch only'))
    full=p.save('full173_output_constraint_manifest_v1.json',dict(status='ALL173_OUTPUT_CONSTRAINT_EXPRESSIONS_ONLY_PARAMETER_PULLBACK_INCOMPLETE',anchor_hash=reuse['anchor_hash'],B1_hash=reuse['B1_hash'],output_sha256=reuse['committed_output_sha256'],
        output_basis_labels=basis_labels,cotangent_bank_binding=a['cotangent_bank_binding'],coefficient_binding=coefficient_binding,requirements_source_binding=p.c.snapshot(system_path)['binding'],constraints=constraints,
        output_constraint_count=173,output_basis_rank=117,existing_parameter_basis_rows=42,pending_output_basis_rows=75,
        actual_new_parameter_VJPs=0,full173_parameter_coverage_verified=False,finite_quality_certified=False,training_authorized=False,
        scope='At the fixed theta1/B1 output only.56 amplitude-error conditions use equivalent energy bands. Other rows use actual metric cotangents; max/range active branches are bound and checked. A change of anchor requires re-evaluation.'))
    independent=p.save('independent_output_reuse_review_v1.json',dict(status='PASS_ALL79_RECOVERY_AND_FULL173_OUTPUT_MANIFEST',source_binding=p.c.snapshot('assets/review_finalize_e329_output_constraints_v1.py')['binding'],independently_reconstructed_coordinates=79*11520,max_relative_L2=float(err.max()),output_basis_rank=rank,aliases=aliases,full_manifest_binding=full,parameter_equivalence_verified=False,extra_autograd_calls=0,new_GPU_calls=0,seconds=time.monotonic()-start))
    summary=dict(status='PASS_ALL173_OUTPUT_GRADIENT_EXPRESSIONS_PARAMETER_GRADIENTS_PENDING',review_binding=p.c.snapshot(p.NS+'/author_review_v1.json')['binding'],independent_review_binding=independent,full173_output_manifest_binding=full,reuse_plan_binding=a['reuse_plan_binding'],cotangent_bank_binding=a['cotangent_bank_binding'],
        primitive_real_output_gradients=79,known42_gradients_reproduced_coordinates=42*11520,known42_max_coordinate_error=0.,independent_numeric_checks=316,passed_numeric_checks=316,exact_derived_gradient_checks=45,
        all173_output_expressions_available=True,output_basis_rank=117,existing_basis_rank=42,extra_output_basis_rank=75,extra_rank_sensitivity=a['extra_rank_sensitivity'],four_local_aliases=aliases,
        all79_recovery_max_relative_L2=float(err.max()),additional_output_basis_directions_not_necessary_parameter_VJP_count=True,
        complete_parameter_pullback_graph_and_cost_not_evaluated=True,full173_parameter_constraints_not_admitted=True,new_GPU_execution_authorized=False,
        CPU_seconds=a['CPU_seconds'],parent_seconds=o['whole_seconds'],CPU_peak_RSS_bytes=a['CPU_peak_RSS_bytes'],original_process_closed=True,new_GPU_calls=0,actual_model_calls=0,new_parameter_VJPs=0,new_parameter_points=0,new_parameter_solutions=0,new_updates=0,CUDA_initialized=False,quality='LOCAL_REGRESSION_STOP',training_authorized=False,paper_files_edited=False,
        next_step='Prepare one representative real parameter-pullback cost/equivalence probe using the saved cotangent bank and the original complete-reference graph. Do not automatically run75 directions, solve a parameter update, train or promote the old finite candidate.')
    binding=p.save('execution_summary_20261018_v1.json',summary);target=binding['path']
    notice=f'> **2026-10-18 E329真实输出梯度CPU复用核验完成**：79基础输出梯度、316/316独立数值差分、45派生梯度复核通过；原42梯度483840坐标逐一复现，最大差0。完整173条件的输出梯度表达已保存；输出张成空间秩117=既有42+新增75，79基础项可由该基恢复（最大相对L2 {float(err.max()):.2e}），4项局部别名已登记。75仅为同一锚点足够的新增输出方向，未证明参数空间必须75次VJP；尚无新增参数回传或成本结论。CPU{a["CPU_seconds"]:.3f}秒、进程关闭；GPU/模型调用/更新0，质量STOP、论文保持。见[输出表达与参数缺口](logs/e329_real_output_cotangents_20261018/execution_summary_20261018_v1.json)。'
    changed=[]
    for path in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        f=ROOT/path;text=f.read_text(encoding='utf8');p.c.require('E329真实输出梯度CPU复用核验完成' not in text,'One actual operational record');pos=0 if path=='PROGRESS.md' else text.index('\n')+1;local=notice.replace('](logs/','](../logs/') if path.startswith('paper-workbench/') else notice;add='\n'+local+'\n\n'
        if path.endswith('tasks.md'):add+='- [x] P1 纯CPU构造79真实输出梯度并完成316数值检查，复现42旧梯度、验证45派生梯度与全173输出表达，固定117秩/75新增方向的参数复用草案；无GPU、参数回传、更新或论文修改。\n\n'
        f.write_text(text[:pos]+add+text[pos:],encoding='utf8');changed.append(path)
    f=ROOT/'paper-workbench/experiments.md';lines=f.read_text(encoding='utf8').splitlines();p.c.require(not any(x.startswith('| E-329 |') for x in lines),'Unique experiment ID');i=next(i for i,x in enumerate(lines) if x.startswith('|---'))
    lines.insert(i+1,f'| E-329 | 全173质量条件真实输出梯度与复用 | CPU原评估函数/同公式表达，固定真实theta1输出；无模型运行 | 316/316数值差分，42旧梯度零差，45梯度归约通过；输出秩117，新增方向75，79项恢复相对L2≤{float(err.max()):.2e} | [输出结果与未完成参数条件](../{target}) | 全11520坐标与独立恢复通过，原CPU句柄关闭 | 输出梯度不代表已完成参数VJP或质量准入；未启动GPU、训练或修改论文 |')
    f.write_text('\n'.join(lines)+'\n',encoding='utf8');changed.append('paper-workbench/experiments.md')
    for row in plan['protected']:p.c.verify(row)
    final=p.save('final_delivery_verification_v1.json',dict(status='PASS_ALL173_OUTPUT_EXPRESSIONS_WITH_PARAMETER_AND_QUALITY_GATES_HELD',summary_binding=binding,independent_review_binding=independent,full_manifest_binding=full,operational_bindings=[p.c.snapshot(x)['binding'] for x in changed],protected_bindings=[x['binding'] for x in plan['protected']],original_process_closed=True,new_GPU_calls=0,new_parameter_VJPs=0,new_updates=0,paper_files_edited=False))
    print(json.dumps(dict(status=summary['status'],binding=final,extra_output_rank=75,numeric_checks=316,parameter_pullbacks=0)),flush=True)

if __name__=='__main__':main()
