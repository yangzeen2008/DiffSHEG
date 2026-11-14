# coding: utf-8
"""Record deadline-limited progress and exact rejection, without a solver retry."""
from pathlib import Path
from decimal import Decimal as D
import ast,json,math,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import review_e442_phase_I_result_v1 as p
from assets.finalize_e431_screen23_v1 import closed
from assets.finalize_e400_composite_output_v1 import arrays
c=p.c;SOURCE='assets/finalize_e442_phase_I_result_v1.py'

def main():
    c.framework_free();plan=p.load('CPU_plan_v1.json');r=p.load('CPU_review_v1.json');out=p.load('CPU_outcome_v1.json');original=p.proposal.load('actual_CPU_outcome_v1.json');scope=p.read(p.proposal.SCOPE)
    c.require(out['status']=='PASS_E442_REVIEW_AND_RESOURCES_CLOSED' and out['errors']==[] and r['status']=='PASS_E442_LAST_STORED_ACCEPTED_ITERATE_EXACTLY_REVIEWED','Complete offline last-accepted-point review')
    c.require(original['status']=='STOP_E441_NO_RETRY' and original['errors'] and original['parent_seconds']<210 and r['CPU_seconds']<180 and out['parent_seconds']<210 and r['CPU_peak_RSS_bytes']<2<<30,'Frozen original stop and bounded offline review')
    c.require(not (p.proposal.OUT/'actual_solver_result_v1.json').exists() and not (p.proposal.OUT/'actual_CPU_review_v1.json').exists(),'Do not invent a normal solver return or convergence')
    exits=[closed(original['owned_cleanup']),closed(out['owned_cleanup'])];c.require(all(exits),'Original and offline worker gone; Jobs and physical handles closed')
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row)
    for key in ['stored_coefficients_binding','exact_review_binding','old_vs_returned_profile_binding','returned_gradient_binding','solver_path_review_binding']:
        b=r[key];c.require(c.snapshot(b['path'])['binding']==b,'Durable reviewed artifact digest')
    point=p.read(r['stored_coefficients_binding']['path']);exact=p.read(r['exact_review_binding']['path']);trace=p.read(r['solver_path_review_binding']['path']);profile=p.read(r['old_vs_returned_profile_binding']['path']);model=p.read(scope['original_full_model_binding']['path']);partial=p.read(scope['actual69_model_binding']['path']);modeled={v['primitive_index'] for v in partial['rows']}
    records=[json.loads(line) for line in (p.proposal.OUT/'actual_solver_trace_v1.jsonl').read_text('utf8').splitlines()];accepted=[v for v in records if v['kind']=='iterations'];evaluated=[v for v in records if v['kind']=='evaluations'];last=accepted[-1]
    c.require(len(accepted)==trace['counts']['iterations']==352 and len(evaluated)==trace['counts']['evaluations']==515 and point['record_kind']=='iterations' and point['record_index']==last['index']==352 and point['z']==last['z'] and point['seconds']==last['seconds']<120,'Review last accepted iterate before deadline, never minimum/best or last trial')
    c.require(exact['coefficients']==point['coefficients']==[v*point['sigma'] for v in last['z']] and not point['convergence_established'],'Existing coefficient representation only; not a normal optimizer return')
    c.require(exact['scientific_tolerance']==0 and exact['full11970_sides_checked'] and len(exact['all173_surrogate_native_guards'])==173 and len(exact['canonical42_surrogate'])==42 and exact['OR_alternatives_checked']==13680,'All original exact gates retained')
    c.require(not exact['exact_mixed_surrogate_passed'] and len(exact['violations'])==r['exact_failed_sides']==20 and sum(v['passed'] for v in exact['all_OR_groups'])==7 and r['negative_unmodeled_affine_energies']==11,'Known saved iterate still fails full acceptance')
    c.require(trace['all_OR_strict_at_recorded_points'] and trace['maximum_OR_tied_active_count_at_recorded_points']==1 and trace['accepted_iteration_Phi_increases']==0 and trace['returned_gradient_norm']>0,'Recorded path only: no observed OR ties/failures, no stationarity claim')
    scales=arrays('logs/e438_curvature_correction_preparation_20261019/preflight_real_constraint_values_and_jacobian_v1.npz')['primitive_binary_scales'][1];groups={};remaining=[]
    for violation in exact['violations']:
        side=violation['original_side_index'];i=side//2;row=model['primitive_rows'][i];upper=side%2==0
        if row['family']=='raw_face':kind='raw_face_upper' if upper else 'raw_face_lower'
        elif i in modeled:kind='modeled_upper' if upper else 'modeled_lower'
        elif upper:kind='unmodeled_affine_upper'
        else:kind='unmodeled_affine_zero_lower' if D(row['lower_exact'])==0 else 'unmodeled_affine_positive_lower'
        contribution=.5*(violation['excess_float']*scales[i])**2;group=groups.setdefault(kind,dict(failed_sides=0,squared_violation=0.));group['failed_sides']+=1;group['squared_violation']+=contribution
        if row['family']!='raw_face' and i not in modeled:remaining.append(i)
    phi_exact_sides=math.fsum(g['squared_violation'] for g in groups.values());c.require(abs(phi_exact_sides-trace['returned_Phi'])<1e-12,'Exact-side debts agree numerically with stored Phase-I Phi; not an acceptance tolerance')
    remaining=sorted(set(remaining));c.require(len(remaining)==14 and sum(model['primitive_rows'][i]['family']=='transition_energy' for i in remaining)==11 and sum(model['primitive_rows'][i]['family']=='amplitude_energy' for i in remaining)==2 and sum(model['primitive_rows'][i]['family']=='MSE' for i in remaining)==1,'Remaining14 currently unmodeled squared primitives identified without search')
    affine_share=groups['unmodeled_affine_zero_lower']['squared_violation']/phi_exact_sides;factor_share=math.fsum(g['squared_violation'] for k,g in groups.items() if k.startswith('modeled_'))/phi_exact_sides
    profile_binding=p.save('remaining_constraint_groups_v1.json',dict(status='LAST_ACCEPTED_POINT_EXACT_DEBT_PROFILE_NOT_PHYSICAL_INFEASIBILITY',groups=groups,exact_side_squared_violation=phi_exact_sides,negative_affine_zero_lower_share=affine_share,modeled_share=factor_share,remaining_unmodeled_squared_primitive_indices=remaining,remaining_raw_face_floor_must_not_be_dropped=True,old_failed=profile['initial_failed_sides'],new_failed=profile['returned_failed_sides'],resolved_old_sides=profile['resolved_old_sides'],new_failed_sides=profile['new_failed_sides'],legacy_returned_keys_mean_stored_last_accepted_iterate_not_solver_return=True))
    next_scope=p.save('next_CPU_residual_extension_preparation_scope_v1.json',dict(status='PREPARED_CPU_ONLY14_RESIDUAL_EXTENSION_PREPARATION_NOT_EXECUTION',original_model_binding=scope['original_full_model_binding'],original_arrays_binding=scope['original_full_arrays_binding'],existing69_model_binding=scope['actual69_model_binding'],existing69_factors_binding=scope['actual69_factors_binding'],stored_iterate_binding=r['stored_coefficients_binding'],exact_review_binding=r['exact_review_binding'],remaining_profile_binding=profile_binding,primitive_indices=remaining,scope='CPU preparation only: inspect and prepare residual-factor extension for exactly14 currently violated and still unmodeled squared primitives (11 transition energies,2 amplitude energies,1 velocity MSE), using existing saved anchor and23 observed output JVP columns. Reuse original physical residual definitions, verify anchor energy and all14x23 analytic slopes against archived primitive columns; no network derivatives. SO3 factors remain local Gauss-Newton residual models, not exact physical curvature or a feasibility guarantee. Preserve existing69 factors and all original11970 bounds/native173/42/floor1440/7OR13680, original binary scales and zero scientific tolerance. The raw-face floor failure remains mandatory and cannot be fixed by dropping it or claimed repaired by positive energy factors. This stage prepares code and slope/readback preflight only: no new Gram/Hessian or actual extended model export, solver/restart/continuation, changed coefficient vector, proxy or parameter point, radius/margin/witness scan, parameter-map read, GPU/network/AD/update/training/holdout. Preserve original deadline stop and full trace. Do not attribute lack of feasibility solely to affine negativity or the time limit; no stationarity or global/physical infeasibility certificate. No automatic build or later batch.',worker_seconds=180,parent_seconds=210,CPU_RSS_bytes=2<<30,new_solver_calls=0,new_coefficients=0,new_Gram_constructions=0,new_proxy_points=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,automatic_retries=0,training_authorized=False))
    dominant=sorted([v for v in profile['rows'] if v['returned_failed']],key=lambda v:v['returned_fixed_scale_excess'],reverse=True)
    lines=['# E442 单次可行性求解：期限停止后复核已有迭代点','',
        '**违反量显著下降，但没有通过全部约束的候选。本次求解已停止，没有重试。**','',
        '执行了冻结的单次L-BFGS-B。120秒软检查在120.156秒记录后的检查处触发，原父监督121.390秒完成清理。未取得正常求解器返回或收敛状态；不把停止当作收敛、无解或新执行错误。保留原STOP结果和stderr，不改写为PASS。',
        '已保存515条求值记录和352条已接受迭代记录。离线复核选择最后一条已接受迭代（第352次，118.515秒），而非最后试探点或按最好指标选点；只把已存二进制坐标换算为原系数表示，没有启动新求解或新点采样。','',
        f'- 平方违反量Phi：{trace["initial_Phi"]:.12g} → {trace["returned_Phi"]:.12g}，下降{100*trace["relative_squared_violation_reduction"]:.3f}%。这是同一局部模型的可行性诊断，不是模型质量分数。',
        f'- 最大固定缩放违反量：{trace["initial_scaled_Linf"]:.12g} → {trace["returned_scaled_Linf"]:.12g}。精确失败27侧→20侧：11个旧失败消失，4个新失败出现；16侧持续失败。',
        '- 全11970上下界、173混合代理守卫、42区域、1440下限和7OR/13680候选经无NumPy/SciPy/网络的有理计算离线复核。最后点为159/173、37/42、1439/1440；7OR全部通过。这些属于混合代理，不是真实输出或真实网络质量。',
        '- 所有已记录点的7OR严格通过、活动分支唯一；352个接受迭代的Phi没有增加。只对已记录点作此结论，不推断连续路径；末点梯度范数仍为1.54599e-5，未证明驻点或无解。',
        f'- 剩余平方违反量约{affine_share*100:.3f}%来自未建模过渡能量的负仿射预测，已建模上下界贡献约{factor_share*100:.3f}%。主导残差已从前轮的已建模上界转移，不能只用前轮97.24%的分类描述当前点。',
        '- 仍有一个真实约束体系中的原始面部下限失败，以及已建模能量界和其他仿射限制；不能删除负能量下界、放宽容差或裁零来宣布成功。',
        '- 原69因子在该存档系数处的1587个解析导数与已有二次系数诊断一致；未构造新Gram。',
        f'- 离线复核CPU{r["CPU_seconds"]:.3f}秒、父监督{out["parent_seconds"]:.3f}秒；原求解和本轮复核的进程/Job/句柄均关闭。没有GPU、代理输出或真实参数点、AD、训练。真实质量仍147/173，未重测；论文正文未修改。','',
        '下一步只准备剩余14个未建模平方量的CPU残差曲率补充，并先复核原锚点与23方向斜率。已有输出方向可复用，当前不需要新增GPU采集。该准备不自动导出新模型、不续算或重跑优化；SO3近似和原始面部下限问题仍须保留。','',
        '| 末点主要约束 | 方向 | 固定缩放违反量 | 已建因子模型 |','|---|---|---:|---|']
    for v in dominant[:10]:lines.append(f'| {v["key"]} | {v["side"]} | {v["returned_fixed_scale_excess"]:.10g} | {v["modeled_factor_row"]} |')
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines)+'\n')
    summary=p.save('execution_summary_20261019_v1.json',dict(status='E442_ONE_PHASE_I_STOPPED_AT_DEADLINE_LAST_ACCEPTED_POINT_REJECTED',original_outcome_binding=c.snapshot(p.proposal.NS+'/actual_CPU_outcome_v1.json')['binding'],original_trace_binding=c.snapshot(p.proposal.NS+'/actual_solver_trace_v1.jsonl')['binding'],offline_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],offline_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],stored_iterate_binding=r['stored_coefficients_binding'],exact_review_binding=r['exact_review_binding'],debt_profile_binding=profile_binding,next_CPU_scope_binding=next_scope,readable_result_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],optimizer_calls=1,normal_optimizer_returns=0,observed_evaluations=515,observed_accepted_iterations=352,convergence_established=False,exact_passed=False,exact_failed_sides=20,squared_violation_reduction=trace['relative_squared_violation_reduction'],solver_retry_calls=0,new_admitted_candidates=0,original_process_exits=exits,original_quality='147/173',real_quality_reevaluated=False,new_proxy_points=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,training_authorized=False,paper_files_edited=False))
    notice=f'> **2026-10-19 E442单次Phase-I执行及截止后存档点复核完成**：冻结L-BFGS-B触及120秒上限，原STOP保留，无正常返回或重试；515求值/352已接受迭代可追溯。末个已接受点Phi下降98.75%，精确失败27→20侧（11旧失败消失、4新失败），7OR全过，仍不准入。末点混合代理159/173、37/42、1439/1440不是真实质量；负仿射过渡能量贡献约{affine_share*100:.2f}%平方违反量，原面部下限也失败。下一只CPU准备14未建模平方量的残差补充/斜率核对，无自动求解/代理/参数点/GPU/训练；真实147/173未重测。见[执行与卡点](logs/e442_phase_I_execution_review_20261019/result_summary_zh.md)。'
    changed=[]
    for name in ['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md']:
        path=ROOT/name;body=path.read_text('utf8');c.require('E442单次Phase-I执行及截止后存档点复核完成' not in body,'Unique delivery');pos=0 if name=='PROGRESS.md' else body.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        path.write_text(body[:pos]+'\n'+local+'\n\n'+body[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';body=path.read_text('utf8');c.require('| E-442 |' not in body,'Unique ledger');pos=body.index('| E-441 |')
    row='| E-442 | 单次Phase-I执行与已有末迭代精确复核 | 120秒截止/515求值/352接受迭代/无重试 | Phi降98.75%；27→20侧失败、7OR过，仍不准入；完整存档与资源闭 | [执行与残差转移](../logs/e442_phase_I_execution_review_20261019/result_summary_zh.md) | 未正常返回或收敛；159/173仅混合代理，真实147/173未重测 | 下一只CPU准备14未建模平方量残差/斜率复核，无自动求解或GPU |\n'
    path.write_text(body[:pos]+row+body[pos:],'utf8');changed.append('paper-workbench/experiments.md');commands=[]
    for action in ['update','check']:
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(result.returncode==0,'Workbench update/check');commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken workbench links')
    diff=subprocess.run(['git','diff','--check','--']+changed+['paper-workbench/DASHBOARD.md'],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(diff.returncode==0,'Scoped whitespace check')
    for path in [p.SOURCE,SOURCE]:ast.parse((ROOT/path).read_bytes())
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E442_DEADLINE_STOP_AND_PARTIAL_PROGRESS_HONESTLY_RECORDED',summary_binding=summary,finalizer_binding=c.snapshot(SOURCE)['binding'],workbench_commands=commands,scoped_git_diff_check=dict(returncode=diff.returncode,stdout=diff.stdout,stderr=diff.stderr),operational_bindings=[c.snapshot(n)['binding'] for n in changed+['paper-workbench/DASHBOARD.md']],original_failed_run_preparation_models_vectors_manuscripts_unchanged=True,no_solver_retry=True))
    c.framework_free();print(json.dumps(dict(status='E442_DEADLINE_STOP_AND_LAST_STORED_POINT_REVIEW_DELIVERED',receipt=receipt,negative_affine_share=affine_share,exact_failed_sides=20)),flush=True)

if __name__=='__main__':main()
