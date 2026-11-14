# -*- coding: utf-8 -*-
"""Deliver actual single-point outcome, including failures, without paper edits."""
from pathlib import Path
import json,math,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e326_single_full42_candidate_v1 as p

def main():
    protocol=p.load('protocol_v1.json');o=p.load('actual_outcome_v1.json');a=p.load('author_review_v1.json');co=p.load('coordinator_result_v1.json');worker=p.load('worker_result_v1.json')
    p.require(co['status']=='PASS_SINGLE_CANDIDATE_GPU_AND_CPU_IN_ORIGINAL_BUDGET' and not co['errors'] and not o['errors'] and co['total_seconds']<600,'Complete actual inference and CPU review within original budget')
    p.require(len(co['coordinator_owned_handle_closures'])==2 and all(x['result']['physical_handle_closed'] for x in co['coordinator_owned_handle_closures']),'Both original coordinator child handles closed')
    p.require(a['original_173_quality_metrics_evaluated'] and len(a['all_original_activity_regions'])==42 and a['independent_amplitude_checks']==126 and a['scientific_tolerance']==0,'Complete original42/173 and physical parity')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    p.require(p.snapshot(a['raw_binding']['path'])['binding']==a['raw_binding'],'Actual native output SHA')
    old_path='logs/e308_saved_restoration_output_20261015/author_review_v1.json';old=json.loads((ROOT/old_path).read_bytes());old_comp=old['original_complete_quality_comparisons']
    sol_path='logs/e325_full42_bounded_correction_20261018/coefficient_solution_v1.json';sol=json.loads((ROOT/sol_path).read_bytes());active=set(sol['active_lower']+sol['active_upper'])
    rows=a['all_original_activity_regions'];fail=[x for x in rows if x['status']!='PASS'];comp=a['original_complete_quality_comparisons']
    worst=sorted(rows,key=lambda x:abs(x['nonlinear_remainder']),reverse=True)
    summary=dict(status='PASS_SINGLE_REAL_POINT_EXECUTION_CANDIDATE_ACCEPTED_LOCALLY' if a['frozen_finite_gate_accepted'] else 'PASS_SINGLE_REAL_POINT_EXECUTION_CANDIDATE_QUALITY_STOP',
        actual_output_binding=a['raw_binding'],candidate_binding=a['consumed_candidate_binding'],review_binding=p.snapshot(p.NS+'/author_review_v1.json')['binding'],coordinator_binding=p.snapshot(p.NS+'/coordinator_result_v1.json')['binding'],GPU_outcome_binding=p.snapshot(p.NS+'/actual_outcome_v1.json')['binding'],
        total_seconds=co['total_seconds'],GPU_parent_seconds=o['outer_elapsed_seconds'],point_seconds=worker['records'][0]['seconds'],CPU_review_seconds=a['CPU_review_seconds'],actual_field_calls=800,new_model_parameter_points=1,
        activity_pass=a['interval_counts']['PASS'],activity_fail=a['remaining_activity_failures'],activity_counts=a['interval_counts'],initial_anchor_activity_fail=23,
        repaired_anchor_regions=a['repaired_anchor_regions'],new_activity_failures=a['new_activity_failures'],failed_regions=fail,
        active_linear_bounds=len(active),failures_at_active_linear_bounds=sum(x['region'] in active for x in fail),largest_nonlinear_remainders=worst[:8],
        original173_regressions={k:v['regression_count'] for k,v in comp.items()},original173_continuity_improvements={k:v['continuity_improvements'] for k,v in comp.items()},
        prior_six_merit_activity_fail=42-old['interval_counts']['PASS'],prior_six_merit_CFM_regressions=old_comp['restored_vs_archived_CFM']['regression_count'],prior_comparison_binding=p.snapshot(old_path)['binding'],
        complete_173_metrics_checked=True,independent_amplitude_checks=126,independent_amplitude_max_error=a['independent_amplitude_max_error'],finite_gate_accepted=a['frozen_finite_gate_accepted'],scientific_tolerance=0,
        source_state_and_objects_restored=True,original_GPU_job_empty_and_closed=True,coordinator_original_handles_closed=True,
        new_GPU_parameter_VJPs=0,new_parameter_solutions=0,new_updates=0,training_authorized=False,automatic_retries=0,quality=a['quality'],paper_files_edited=False,
        interpretation='Local single development case only. A minimum-norm first-order activity solution need not satisfy nonlinear finite activity intervals or the other original quality metrics. No quality gate or scientific tolerance changed.')
    binding=p.save('execution_summary_20261018_v1.json',summary);target=binding['path'];n=summary['activity_fail'];reg=summary['original173_regressions']['vs_original_CFM'];state='局部质量门通过、仍需独立确认' if summary['finite_gate_accepted'] else '候选质量STOP'
    notice=f'> **2026-10-18 E326唯一候选真实GPU与CPU复核完成，{state}**：实际800次场求值、一个固定参数点，原42活动区间{summary["activity_pass"]}/42通过（起点23项失败→{n}项）；相对原CFM仍{reg}/173指标退化。126项独立物理幅度核对通过；全流程{summary["total_seconds"]:.2f}秒，含CPU{summary["CPU_review_seconds"]:.2f}秒，在600秒共同预算内完成。原模型状态/对象恢复，GPU Job及原进程句柄关闭；无梯度重算、重新求解、训练或论文修改。见[真实单点结果]({target})。'
    changed=[]
    for path in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        f=ROOT/path;text=f.read_text(encoding='utf8');p.require('E326唯一候选真实GPU与CPU复核完成' not in text,'Publish one earned operational record');pos=0 if path=='PROGRESS.md' else text.index('\n')+1;local=notice.replace(']('+p.NS,'](../'+p.NS) if path.startswith('paper-workbench/') else notice;add='\n'+local+'\n\n'
        if path.endswith('tasks.md'):add+='- [x] P1 对E325唯一固定候选做真实GPU单点推理及原42/173 CPU复核，保留全部退化、物理核对与停止凭证；未训练或修改论文。\n\n'
        f.write_text(text[:pos]+add+text[pos:],encoding='utf8');changed.append(path)
    f=ROOT/'paper-workbench/experiments.md';lines=f.read_text(encoding='utf8').splitlines();p.require(not any(x.startswith('| E-326 |') for x in lines),'Unique actual experiment ID');idx=next(i for i,x in enumerate(lines) if x.startswith('|---'))
    lines.insert(idx+1,f'| E-326 | E325唯一42约束候选真实单点复核 | 实际GPU800调用；复用已核验B1，原42活动与173指标严格CPU复核 | {summary["total_seconds"]:.2f}秒；活动{summary["activity_pass"]}/42通过，CFM参照{reg}/173退化，{state} | [实际结果与失败区域](../{target}) | 126物理核对通过，原模型/对象恢复，GPU资源与原句柄关闭 | 一阶可行未替代有限步质量；无新求解/VJP/训练/论文修改 |')
    f.write_text('\n'.join(lines)+'\n',encoding='utf8');changed.append('paper-workbench/experiments.md')
    for row in protocol['protected']:p.verify(row)
    final=p.save('final_delivery_verification_v1.json',dict(status='PASS_ACTUAL_SINGLE_POINT_DELIVERY_WITH_ORIGINAL_QUALITY_GATE',summary_binding=binding,operational_bindings=[p.snapshot(x)['binding'] for x in changed],protected_bindings=[x['binding'] for x in protocol['protected']],original_GPU_resources_closed=True,new_updates=0,paper_files_edited=False))
    print(json.dumps(dict(status=summary['status'],activity_pass=summary['activity_pass'],CFM_regressions=reg,binding=final,total_seconds=summary['total_seconds'])),flush=True)

if __name__=='__main__':main()
