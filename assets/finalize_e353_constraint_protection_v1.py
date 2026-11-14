# -*- coding: utf-8 -*-
"""Publish the CPU strategy and actual-output guard replay with exact limits."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import plan_e353_constraint_protection_v1 as p
SOURCE='assets/finalize_e353_constraint_protection_v1.py'

def main():
    p.c.framework_free();plan=p.load('CPU_plan_v1.json');strategy=p.load('remaining_derivative_and_finite_acceptance_strategy_v1.json');replay=p.load('actual_CPU_replay_review_v1.json');outcome=p.load('actual_CPU_outcome_v1.json');get=lambda key:p.read(plan['inputs'][key]['binding']['path'])
    p.c.require(outcome['status']=='PASS_E353_CPU_REPLAY_AND_ORIGINAL_HANDLE_CLOSED' and not outcome['errors'] and outcome['original_CPU_handle_close']['physical_handle_closed'] and outcome['original_CPU_handle_close']['primary_failure'] is None,'Actual original CPU process completed and handle physically closed')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):p.c.verify(row)
    p.c.require(p.c.snapshot(p.NS+'/remaining_derivative_and_finite_acceptance_strategy_v1.json')['binding']==plan['strategy_binding'],'Frozen strategy unchanged')
    quality=get('quality');caps={r['metric']:r for r in quality['requirements']};coverage=get('coverage');current={r['metric']:r for r in coverage['rows']};support=get('support');available={r['metric'] for r in coverage['rows'] if r['parameter_gradient_at_E346_available']};requests=coverage['remaining_prepared_direct_scalar_requests']
    # Independent graph propagation using unresolved terms, rather than the
    # planner's set-comprehension closure. These are real recorded identities.
    known=set(available)|{r['metric'] for r in requests};pending=list(support['recovery_expressions'])
    while True:
        progress=False;remaining=[]
        for expression in pending:
            if all(term['metric'] in known for term in expression['terms']):
                if expression['metric'] not in known:known.add(expression['metric']);progress=True
            else:remaining.append(expression)
        pending=remaining
        if not progress:break
    failed={k for k,r in current.items() if not r['current_passed']};passing=set(current)-failed;direct={r['metric'] for r in requests};recovered=known-available-direct
    p.c.require(len(current)==173 and len(available)==7 and len(direct)==15 and len(direct&failed)==14 and len(direct&passing)==1 and len(recovered)==6 and len(known)==28 and failed<=known and len(known&passing)==2,'Independent dependency review:15 direct plus6 recovered cover remaining20 failures,145 passing rows still have no derivative')
    priority=strategy['next_CPU_executor_preparation'];p.c.require(priority['direct_scalar_metrics']==['component_mse/gesture_pose/seam/right_fingers','component_mse/gesture_pose/interior/right_fingers'] and priority['additional_failed_metric_count']==3 and not priority['GPU_execution_authorized'],'Next CPU preparation is exactly the two highest-relative-excess right pose supports, not a GPU execution')
    expected={'E346':(147,41,1440),'E342':(116,36,1438),'E326':(129,33,1437)};checks=[]
    for case in replay['cases']:
        name=case['point'];d=case['decision'];e=expected[name];p.c.require(case['actual_saved_output_binding']==plan['inputs']['raw_'+name]['binding'] and case['all173_native_values_reproduced_exactly'],'Fixed real saved point identities and full native parity')
        historical=get('gate_'+name);profile=historical['profiles']['fixed_candidate'] if name!='E326' else None
        if profile is None:
            from assets.experimental_rollout_pair_quality_v1 import profile as flatten
            profile=flatten(historical['metrics']['restored_proposed_point'])
        actual_failed=sorted(k for k,v in profile.items() if v>caps[k]['required_maximum'])
        p.c.require(set(profile)==set(caps) and d['failed_original_metrics']==actual_failed and d['passed_original173']==e[0] and d['passed_original42']==e[1] and d['passed_physical_floors']==e[2] and d['evidence_complete'] and not d['full_local_gate_accepted'],'Rejection of each real historical point matches original strict quality predicates')
        p.c.require(set(d['previously_passing_metrics_protected_by_actual_evaluation'])==passing and len(passing)==147 and d['newly_failed_previous_passes']==sorted(set(actual_failed)&passing),'All147 previous passes actually checked, including146 unmeasured derivatives')
        checks.append(dict(point=name,passed173=d['passed_original173'],passed42=d['passed_original42'],passed1440=d['passed_physical_floors'],newly_failed_previous_passes=len(d['newly_failed_previous_passes']),full_quality_accepted=False))
    p.c.require(len(checks)==3 and replay['total_native_metric_evaluations']==519 and replay['total_physical_floor_evaluations']==4320 and replay['total_activity_interval_evaluations']==126 and replay['total_independent_amplitude_checks']==378,'Three complete actual physical replays, not simulated module callbacks')
    review=p.save('dependency_and_actual_guard_review_v1.json',dict(status='PASS_E353_REAL_GUARD_REPLAY_AND_DERIVATIVE_DEPENDENCIES',actual_cases=checks,conditional_current_failures_covered=26,conditional_direct_new_scalars=15,conditional_recovered_new_derivatives=6,conditional_total_derivative_coverage=28,conditional_unmeasured_passing=145,actual_current_derivative_coverage=7,all147_previous_passes_kept_in_actual_gate=True,no_derivative_claim_for_unmeasured_metrics=True,not_proven_minimum_VJP_count=True,finite_acceptance_not_pre_evaluation_guarantee=True,successful_admission_real_case_not_available_or_claimed=True,original_CPU_handle_closed=True,source_inputs_unchanged=True))
    next_=p.save('next_two_right_pose_CPU_preparation_requirements_v1.json',dict(status='CPU_EXECUTOR_PREPARATION_ONLY_FOR_TWO_RIGHT_FINGER_POSE_SUPPORTS',current_anchor_hash=strategy['current_anchor_hash'],metric_order=priority['direct_scalar_metrics'],current_actual_derivative_coverage=7,conditional_derivative_coverage_after_two=10,conditional_failed_derivative_coverage_after_two=9,conditional_passing_derivative_coverage_after_two=1,full_support_recovery='component_mse/gesture_pose/full/right_fingers from its seam and interior at the exact same E346 point',max_current_native_cap_relative_excess=priority['max_current_cap_relative_excess'],next_scope='Prepare exactly these two real scalar VJPs and complete current-anchor named-map review using the prior real executor, plus owned CPU/GPU stopping and all original acceptance gates. Freeze a concrete shared wall budget from measured costs before any GPU case. Do not execute it, solve a correction, create a parameter point or train during preparation.',all173_native_caps_42_intervals_1440_floors_and_upper_mandatory=True,new_GPU_authorized=False,new_parameter_VJP_authorized=False,new_correction_solve_authorized=False,new_parameter_point_authorized=False,automatic_later_batches=False,training_authorized=False))
    summary=dict(status='PASS_E353_CPU_CONSTRAINT_PROTECTION_STRATEGY_AND_REAL_OUTPUT_REPLAY',strategy_binding=plan['strategy_binding'],actual_CPU_review_binding=p.c.snapshot(p.NS+'/actual_CPU_replay_review_v1.json')['binding'],actual_CPU_outcome_binding=p.c.snapshot(p.NS+'/actual_CPU_outcome_v1.json')['binding'],independent_dependency_and_guard_review_binding=review,next_CPU_preparation_requirements_binding=next_,actual_cases=checks,actual_CPU_seconds=replay['CPU_seconds'],current_quality_passed=147,current_quality_total=173,actual_current_derivative_coverage=7,actual_unmeasured_derivatives=166,remaining_prepared_scalar_requests=15,additional_analytic_support_recoveries=6,conditional_total_derivative_coverage_after15=28,conditional_all_current26_failed_metrics_have_derivatives=True,conditional_still_unmeasured_passed_metrics=145,all147_currently_passing_metrics_protected_by_actual_output_gates=True,protection_is_rejection_after_actual_evaluation_not_pre_execution_no_regression_guarantee=True,full_local_acceptance_still_requires_173_and42_and1440_and_upper=True,passed_local_gate_is_not_training_admission=True,no_finite_response_remainder_bound_created=True,no_fault_injections_or_mock_network_callbacks=True,no_actual_full_gate_success_case_claimed=True,original_CPU_handle_physically_closed=True,new_GPU_calls=0,new_network_calls=0,new_parameter_VJPs=0,new_parameter_points=0,new_parameter_vectors_constructed=0,new_correction_solves=0,new_updates=0,automatic_later_batches=False,quality='LOCAL_REGRESSION_STOP',paper_files_edited=False,training_authorized=False)
    binding=p.save('execution_summary_20261018_v1.json',summary);target=binding['path'];notice=f'> **2026-10-18 E353剩余约束保护策略与真实输出CPU验收完成**：区分局部导数预测与实际输出验收，不要求为146个已通过但缺导数的指标先全部补采；原173严格双参考门、42活动区间、1440物理下界及存在上界在每个实际点均完整检查，缺失/非有限/身份不一致直接STOP，147当前通过项不得新增门失败，所有数值退化另记。原生物理模块复跑E346/E342/E326三份真实旧输出，519原生指标逐值复现、4320下界/126区间/378幅度独立核验，三个点均正确拒绝（147/116/129项通过），CPU{replay["CPU_seconds"]:.2f}秒，原CPU句柄关闭。其余20失败的已知覆盖方案为15新标量+6整段恢复，条件覆盖7到28（全部26失败+2通过），不是166次采集且不声称全局最小；其余145通过项仍用真实门验收，不冒充导数或有限步长保证。下步仅准备右手指姿态接缝/内部两项执行器，优先覆盖最大16.55%超门的3项失败；本轮未启动GPU/新回传/求解/新点/更新/训练或论文修改，当前质量仍147/173。见[可执行实际验收器、依赖覆盖和保护边界]({target})。'
    changes={}
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        text=(ROOT/name).read_text('utf8');p.c.require('E353剩余约束保护策略与真实输出CPU验收完成' not in text,'Unique E353 delivery');pos=0 if name=='PROGRESS.md' else text.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;add='\n'+local+'\n\n'
        if name.endswith('tasks.md'):add+='- [x] P1 完成E353剩余166导数缺口的覆盖/真实点验收策略及可执行原门检查；3真实旧输出原生重放正确拒绝，15新标量+6恢复的依赖复核通过，无GPU或参数变更。\n\n'
        changes[name]=text[:pos]+add+text[pos:]
    name='paper-workbench/experiments.md';text=(ROOT/name).read_text('utf8');p.c.require('| E-353 |' not in text,'Unique E353 experiment');i=text.index('| E-352 |');row=f'| E-353 | 剩余约束的导数覆盖与真实点保护 | 原生3旧输出重放，519指标/4320下界/126活动门/378幅度核验 | 147/116/129通过均拒绝；15新导数+6恢复可覆盖余20失败，145通过项保留实际验收 | [可执行原门及保护策略](../{target}) | 实际拒绝不等于执行前无退化保证；当前7导数/147质量通过未变 | CPU复核及原句柄关闭；无GPU/新点/求解/更新/训练/论文修改 |\n';changes[name]=text[:i]+row+text[i:]
    for name,text in changes.items():(ROOT/name).write_text(text,'utf8')
    commands=[]
    for action in ('update','check'):
        r=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr));p.c.require(r.returncode==0,'Workbench command completes');print(json.dumps(commands[-1],ensure_ascii=False),flush=True)
    p.c.require('27 open / 329 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'One CPU strategy completed, zero broken links')
    p.c.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks'],'Only known workbench warnings')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):p.c.verify(row)
    b=p.save('post_delivery_checks_v1.json',dict(status='PASS_E353_CPU_PROTECTION_STRATEGY_DELIVERED',summary_binding=binding,finalizer_binding=p.c.snapshot(SOURCE)['binding'],workbench_commands=commands,operational_bindings=[p.c.snapshot(x)['binding'] for x in (*changes.keys(),'paper-workbench/DASHBOARD.md')],all_frozen_sources_inputs_and_protected_files_unchanged=True,original_CPU_handle_closed=True,new_GPU_calls=0,new_network_calls=0,new_parameter_VJPs=0,new_parameter_points=0,new_correction_solves=0,new_updates=0,automatic_later_batches=False,quality='LOCAL_REGRESSION_STOP',paper_files_edited=False,training_authorized=False))
    print(json.dumps(dict(status='PASS_E353_DELIVERY',binding=b)),flush=True)

if __name__=='__main__':main()
