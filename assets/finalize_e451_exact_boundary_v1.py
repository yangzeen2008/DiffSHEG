# coding: utf-8
"""Record exact boundary evidence and freeze one later deterministic CPU repair."""
from pathlib import Path
import ast,json,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import audit_e451_exact_boundary_v1 as p
from assets.finalize_e431_screen23_v1 import closed
c=p.c;SOURCE='assets/finalize_e451_exact_boundary_v1.py'
EXECUTOR='assets/execute_e452_one_coordinate_floor_v1.py'

def main():
    c.framework_free();plan=p.load('CPU_plan_v1.json');review=p.load('CPU_review_v1.json');out=p.load('CPU_outcome_v1.json');scope=p.read(p.SCOPE)
    c.require(review['status']=='PASS_E451_READ_ONLY_EXACT_BOUNDARY_AUDIT' and out['status']=='PASS_E451_CPU_AND_RESOURCES_CLOSED' and not out['errors'] and closed(out['owned_cleanup']),'Actual audit and native cleanup passed')
    c.require(review['CPU_seconds']<180 and out['parent_seconds']<210 and review['CPU_peak_RSS_bytes']<2<<30,'Frozen resource budgets')
    for key in ['new_solver_calls','new_coefficients','new_directions','new_proxy_points','new_parameter_points','new_Gram_constructions','new_GPU_calls','new_AD_calls','new_updates']:c.require(review[key]==0,'Read-only preparation boundary')
    c.require(review['parameter_map_open_attempts']==[] and not (ROOT/'logs/e452_one_coordinate_floor_20261019').exists(),'No parameter-map opens or future repair execution')
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap)
    for key in ['all_guard_binding','diagnosis_binding','margin_inventory_binding','derivative_binding']:
        binding=review[key];c.require(c.snapshot(binding['path'])['binding']==binding,'Exact audit artifact digest')
    diagnosis=p.read(review['diagnosis_binding']['path']);margins=p.read(review['margin_inventory_binding']['path'])
    c.require(review['exact_side_checks']==11970 and review['native_checks']==173 and review['floor_checks']==1440 and review['OR_alternatives']==13680 and review['factor_coordinates']==321198,'Full original guard coverage')
    c.require(margins['all_other_sides_strictly_positive'] and margins['exact_zero_sides']==0 and review['exact_failed_sides']==1 and diagnosis['largest_gradient_reconstruction_error']==0.,'One exact failure with fully reconstructed objective gradient')
    # Choose an existing response coordinate; never form a direction/step/vector.
    response=diagnosis['original_response_row'];coordinate=max(range(23),key=lambda j:(abs(response[j]),-j))
    c.require(coordinate==1,'Frozen largest absolute original affine response; deterministic tie rule')
    sources=[p.SOURCE,SOURCE,EXECUTOR]
    for source in sources:compile((ROOT/source).read_bytes(),source,'exec')
    tree=ast.parse((ROOT/EXECUTOR).read_text('utf8'));functions={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
    c.require({'construct_once','worker','run'}<=set(functions),'Concrete later executor with owned budget and full review')
    calls=[n for n in ast.walk(functions['worker']) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)]
    c.require(sum(n.func.id=='construct_once' for n in calls)==1 and sum(n.func.id=='exact83' for n in calls)==1,'One construction and one full exact83 review, no retry loop')
    imported={a.name.split('.')[0] for n in ast.walk(tree) if isinstance(n,ast.Import) for a in n.names}
    c.require(not imported&{'numpy','scipy','torch'},'Prepared executor needs no optimization or ML framework')
    static=p.save('boundary_repair_executor_static_preflight_v1.json',dict(status='PASS_PREPARATION_ONLY_COMPILED_AND_STATICALLY_INSPECTED',executor_binding=c.snapshot(EXECUTOR)['binding'],coordinate_index=coordinate,selection='largest absolute original4313 affine coefficient response; smallest index on tie',construction_calls_in_worker=1,exact83_calls_in_worker=1,recipe='Solve only the named affine lower bound in one original z coordinate using exact fractions. Round threshold to nearest binary64; if on the failing side use one nextafter toward feasibility. Prove its adjacent float toward original point fails. Change exactly one coefficient; evaluate all11970 sides,173 native,42 canonical,1440 floors,7OR/13680 alternatives with original83 factors. Reject on any failure; no other coordinate, objective solve, margin or retry.',runtime_construction_exercised=False,new_coefficients=0,new_solver_calls=0,tests_of_new_candidate_not_run=True))
    common={key:value for key,value in scope.items() if key.endswith('_binding')}
    common.update(audit_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],audit_diagnosis_binding=review['diagnosis_binding'],all_guard_margins_binding=review['all_guard_binding'],executor_binding=c.snapshot(EXECUTOR)['binding'],static_preflight_binding=static)
    next_scope=p.save('next_one_CPU_boundary_repair_execution_scope_v1.json',dict(status='PREPARED_ONE_CPU_DETERMINISTIC_COORDINATE_REPAIR_NOT_EXECUTED',**common,coordinate_index=coordinate,primitive_index=4313,original_side_index=8627,worker_seconds=180,parent_seconds=210,CPU_RSS_bytes=2<<30,new_coefficients=1,changed_coefficient_count=1,new_solver_calls=0,new_proxy_points=0,new_parameter_points=0,new_Gram_constructions=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,automatic_retries=0,training_authorized=False,scope='One future CPU-only deterministic repair of the E449 existing coefficient vector, changing only original coordinate1 to the nearest feasible binary64 value for exact raw_face/27/11 lower bound. Original sigma1/64 and all original bounds are immutable. Use exact rational threshold, at most one directed nextafter, and certify adjacent float toward old infeasible point fails. No added safety margin, search, LP/QP/optimizer, alternative coordinate or retries. Full exact83/11970/173/42/1440/7OR review in same owned budget; any scientific failure means rejected candidate, never fallback. Archive original and new point distinctly. No physical proxy, parameter tensors/maps, GPU/AD, training, holdout or automatic later stage. Even full local passage requires independent review and later physical-output/native evaluation; real quality147/173 is unchanged. This scope is prepared only; E451 must not execute it.'))
    nearest=margins['smallest_positive_scaled_sides'][0]
    text='\n'.join(['# E451 最后一条眼部下限的精确边界审查','',
        '**审查完成，当前旧点仍被拒绝；没有生成修正系数或运行GPU。**','',
        f'- 在同一个E449存档点，重新以精确分数计算5985个原始量及11970侧：11969侧严格通过、0侧恰落边界，仍仅raw_face/27/11下限失败。重查173原生代理守卫、1440下限及全部7OR/13680候选；83残差因子321198个坐标完整读取，1909个因子导数使用E450独立归约档案并验证摘要。',
        f'- 眼部eyeLookDownRight第27帧的精确欠额{diagnosis["exact_debt"]["float_diagnostic"]:.12g}。原1440物理下限和other_face/min界值完全相同，没有换单位、放宽界值或删约束。',
        f'- 欠额约为该raw值的{diagnosis["exact_debt_in_raw_value_ulps"]:.6g}个浮点间隔，约为保守47运算前向舍入估计的{diagnosis["exact_debt_over_forward_roundoff_diagnostic"]:.6g}倍；不能把它当作可忽略舍入误差。该估计只解释算术尺度，不是科学容差。',
        f'- 该唯一负余量单独重构完整Phi和23维梯度，与实际日志的梯度最大差为0。梯度无穷范数{diagnosis["journal_gradient_Linf"]:.12g}<gtol=1e-12，所以数值停止与精确不可行可以同时出现；没有零梯度、全局驻点或不可行性证明。',
        f'- 最紧的其他通过约束为{nearest["key"]}，原单位精确余量{nearest["slack_exact"]["float_diagnostic"]:.12g}，原二进制缩放后为{nearest["scaled_slack_exact"]["float_diagnostic"]:.12g}。这说明不能在补眼部后跳过其他守卫。',
        '- 已准备一个具体的无优化器修补执行器：只改原坐标1，精确计算眼部下限的坐标阈值，采用定向浮点取整，再完整精确复核所有原约束；任何新失败都停止，没有备用坐标、增大余量或重试。此轮只编译和静态检查源码，没有形成修正向量，也没有运行该执行器；可行性尚未验证。',
        f'- 实际审查CPU{review["CPU_seconds"]:.3f}秒，父监督{out["parent_seconds"]:.3f}秒，峰值RSS{review["CPU_peak_RSS_bytes"]}字节；原进程、Job及物理句柄均关闭。',
        '- 当前局部混合代理仍172/173、42/42、1439/1440、7/7 OR；真实网络质量147/173未重测，无训练，论文正文未修改。','',
        '下一阶段：执行一次上述CPU单坐标修补及全约束精确复核，不需要GPU。',''])
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write(text)
    summary=p.save('execution_summary_20261019_v1.json',dict(status='E451_EXACT_BOUNDARY_AUDIT_AND_REPAIR_PREPARATION_COMPLETE_OLD_POINT_REJECTED',CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],diagnosis_binding=review['diagnosis_binding'],all_guards_binding=review['all_guard_binding'],static_preflight_binding=static,next_execution_scope_binding=next_scope,readable_result_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],exact_failed_sides=1,exact_positive_sides=11969,exact_zero_sides=0,original_worker_exited=True,new_coefficients=0,new_solver_calls=0,new_GPU_calls=0,new_updates=0,real_quality_reevaluated=False,real_quality='147/173',real_parameter_admitted=False,paper_files_edited=False))
    notice='> **2026-10-19 E451眼部精确边界审查与修补准备完成**：同一E449点11969侧严格通过、1侧失败、0侧零余量；唯一眼部欠额精确重构全部组合梯度，说明gtol停止不等于可行。最紧通过幅度界余量约2.449e-12，修补必须全量复核。仅准备一次无优化器CPU单坐标定向取整执行器，尚未产生新系数；无GPU/训练，旧点仍拒绝，真实147/173未重测。下一执行一次CPU修补及全约束复核。见[精确边界与执行准备](logs/e451_exact_boundary_audit_20261019/result_summary_zh.md)。'
    changed=[]
    for name in ['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md']:
        file=ROOT/name;body=file.read_text('utf8');c.require('E451眼部精确边界审查与修补准备完成' not in body,'Unique delivery');pos=0 if name=='PROGRESS.md' else body.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        file.write_text(body[:pos]+'\n'+local+'\n\n'+body[pos:],'utf8');changed.append(name)
    file=ROOT/'paper-workbench/experiments.md';body=file.read_text('utf8');c.require('| E-451 |' not in body,'Unique ledger');pos=body.index('| E-450 |')
    row='| E-451 | 眼部精确边界审查与单坐标修补准备 | 同一存档点11970侧/173/1440/7OR；1909导数档案 | 11969严格通过、1失败、0零余量；CPU28.796秒、资源闭；执行器仅编译及静态检查 | [边界与准备](../logs/e451_exact_boundary_audit_20261019/result_summary_zh.md) | 原点拒绝；没有新系数/GPU，真实147/173未重测 | 一次CPU单坐标定向取整及全量精确复核 |\n'
    file.write_text(body[:pos]+row+body[pos:],'utf8');changed.append('paper-workbench/experiments.md');commands=[]
    for action in ['update','check']:
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(result.returncode==0,'Workbench update/check');commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken workbench links')
    diff=subprocess.run(['git','diff','--check','--']+changed+['paper-workbench/DASHBOARD.md'],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(diff.returncode==0,'Scoped whitespace check')
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap)
    c.require(c.snapshot(EXECUTOR)['binding']==common['executor_binding'],'Prepared executor source unchanged')
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E451_READ_ONLY_AUDIT_AND_CONCRETE_NEXT_EXECUTOR_DELIVERED',summary_binding=summary,finalizer_binding=c.snapshot(SOURCE)['binding'],workbench_commands=commands,scoped_git_diff_check=dict(returncode=diff.returncode,stdout=diff.stdout,stderr=diff.stderr),operational_bindings=[c.snapshot(n)['binding'] for n in changed+['paper-workbench/DASHBOARD.md']],original_runs_models_factors_coefficients_STOP_records_manuscripts_unchanged=True,actual_repair_not_executed=True))
    c.framework_free();print(json.dumps(dict(status='E451_DELIVERED',receipt=receipt,remaining_exact_failed_sides=1)),flush=True)

if __name__=='__main__':main()
