# -*- coding: utf-8 -*-
"""Publish CPU attribution without claiming a repaired candidate or a new recipe."""
from pathlib import Path
from decimal import Decimal, localcontext
import json
import math
import subprocess
import sys

ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e377_saved_point_failures_v1 as p
SOURCE='assets/finalize_e377_saved_attribution_v1.py'


def main():
    p.c.framework_free()
    plan,review,outcome=(p.load(x) for x in ('CPU_attribution_plan_v1.json','CPU_attribution_review_v1.json','CPU_outcome_v1.json'))
    clean=outcome['owned_cleanup'];plot=p.load('plot_outcome_v2.json');pc=plot['owned_cleanup']
    p.c.require(outcome['status']=='PASS_E377_CPU_ATTRIBUTION_AND_ORIGINAL_RESOURCES_CLOSED' and not outcome['errors']
        and review['status']=='PASS_E377_REAL_SAVED_OUTPUT_CPU_ATTRIBUTION_COMPLETE' and review['CPU_seconds']<60 and outcome['parent_seconds']<80,
        'Bounded actual saved-output analysis completed')
    for item in (clean,pc):p.c.require(item['job_empty'] and item['job_close']['closed'] and item['popen_close']['physical_handle_closed'] and not item['failure_facts'],'Original CPU/plot Jobs and handles closed')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):p.c.verify(row)
    for b in review['report_bindings']:p.c.require(p.c.snapshot(b['path'])['binding']==b,'Original immutable CPU reports intact')
    gate=p.read(plan['inputs']['gate']['binding']['path']);problem=p.read(plan['inputs']['problem']['binding']['path']);solution=p.read(plan['inputs']['solution']['binding']['path'])
    by_metric={r['metric']:r for r in gate['all173_actual_changes_from_E346']}
    predictions=p.load('fixed28_finite_response_attribution_v1.json');protection=p.load('protection_gap_and_actual_outcomes_v1.json')
    physical=p.load('new_failure_physical_locations_v1.json');amplitude=p.load('new_amplitude_failures_v1.json')
    p.c.require(protection['modeled_failed']['all_improved'] and predictions['all28_actual_improved']
        and protection['modeled_passing']['both_improved'] and protection['unmodeled_passing']==dict(count=145,new_failures=21,worsened_but_still_passing=33,not_worsened=91),
        'All28 modeled metrics improved; original145 guards independently partitioned21/33/91')
    with localcontext() as ctx:
        ctx.prec=60;D=lambda x:Decimal(str(x))
        for i,row in enumerate(predictions['rows']):
            native=problem['rows'][i];expected=D(native['current_native_value'])+D(native['original_native_cap'])*sum((D(a)*D(z) for a,z in zip(problem['cap_relative_response_matrix'][i],solution['unit_direction_coefficients'])),D(0))
            p.c.require(D(row['Decimal60_linear_prediction'])==expected and row['actual_native_value']==by_metric[row['metric']]['actual_candidate_value'],'Independent Decimal60 fixed predictions and actual native rows')
    six=predictions['remaining_six'];excess=[100*r['actual_native_excess']/r['original_native_cap'] for r in six]
    p.c.require(len(six)==6 and all(r['actual_improved'] and r['actual_minus_linear']>0 for r in six)
        and sum(r['local_constraint_active'] for r in six)==4,'Six finite-response misses, four active local boundaries; no tolerance change')
    peaks=physical['four_peak_aliases'];event_keys={(r['frame_from'],r['frame_to'],r['joint_name']) for r in peaks}
    p.c.require(len(peaks)==4 and event_keys=={(49,50,'LArm1')} and len(physical['temporal_components'])==3,'Actual physical peak aliases and temporal stencil localisation')
    cell=physical['unique_new_floor_cell'];p.c.require(cell['frame']==5 and cell['channel_name']=='eyeBlinkRight'
        and physical['minimum_branches']['anchor_E346']['branch']['frame']==5
        and physical['minimum_branches']['anchor_E346']['branch']['channel_name']=='eyeBlinkRight'
        and cell['physical_floor_slack']<0,'Same active eye minimum crossed original lower floor; not a changed min branch')
    p.c.require(len(amplitude['rows'])==13 and sum(r['canonical42_region'] for r in amplitude['rows'])==11
        and sum(r['crossed_target'] for r in amplitude['rows'])==1,'13 amplitude failures,11 canonical regions, one target-side crossing')
    plot_render=p.load('plot_render_v2.json');p.c.require(p.c.snapshot(plot_render['plot_binding']['path'])['binding']==plot_render['plot_binding'],'Readable plotted artifact exact SHA')
    for row in p.load('plot_plan_v2.json')['inputs']+[p.load('plot_plan_v2.json')['source']]:p.c.verify(row)
    next_=p.save('next_CPU_proposal_protection_requirements_v1.json',dict(
        status='CPU_ONLY_PROSPECTIVE_PROPOSAL_PROTECTION_AND_COST_DESIGN_NEXT',
        anchor='Original E346 remains the derivative/quality reference; rejected E374/E376 point is diagnostic only.',
        fixed_case_binding=plan['inputs']['summary']['binding'],attribution_binding=p.c.snapshot(p.NS+'/CPU_attribution_review_v1.json')['binding'],
        next_scope='Prepare a CPU-only prospective proposal-protection contract and acquisition-cost plan. Distinguish finite-response misses on the28 modeled metrics from the145 passing metrics with no current derivatives. Keep ALL original173/42/1440/upper guards, not merely the21 newly observed failures. Define exact output-space amplitude, min-floor and peak/stencil protection expressions and their original caps before selecting any future derivative acquisition, new solve or point. Do not replay the same28-only recipe or infer a safe radius/margin from this one point.',
        no_posthoc_fit_of_observed_residuals_as_validation=True,no_automatic_all145_parameter_VJPs=True,
        new_GPU_authorized=False,new_parameter_VJP_authorized=False,new_solve_authorized=False,new_coefficients_authorized=False,new_point_authorized=False,
        no_new_loss_weights_or_thresholds_or_rescaling=True,training_authorized=False,sealed_holdout_authorized=False))
    summary=dict(status='PASS_E377_SAVED_REAL_OUTPUT_CPU_ATTRIBUTION_DELIVERED_QUALITY_STOP',
        prior_actual_case_binding=plan['inputs']['summary']['binding'],full_gate_binding=plan['inputs']['gate']['binding'],
        CPU_review_binding=p.c.snapshot(p.NS+'/CPU_attribution_review_v1.json')['binding'],CPU_outcome_binding=p.c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],
        report_bindings=review['report_bindings'],readable_plot_binding=plot_render['plot_binding'],plot_visually_checked=True,
        CPU_seconds=review['CPU_seconds'],parent_seconds=outcome['parent_seconds'],CPU_peak_RSS_bytes=review['CPU_peak_RSS_bytes'],
        no_new_actual_output_or_parameter_point=True,all173_actual_native_profiles_reproduced_exactly=True,
        modeled_failed_metrics=26,modeled_failed_repaired=20,modeled_failed_remaining=6,all28_modeled_actual_metrics_improved=True,
        modeled_passing_guards=2,both_modeled_passing_guards_improved=True,
        unmodeled145_passing_guard_partition=protection['unmodeled_passing'],new_failure_families=protection['new_failure_family_counts'],
        four_peak_metric_failures_share_one_event=peaks[0],unique_new_face_min_floor_cell=cell,active_eye_min_branch_unchanged=True,
        remaining_six_actual_excess_percent_of_cap_range=[min(excess),max(excess)],four_of_six_on_active_linear_boundary=True,
        new_amplitude_metrics=13,new_canonical_region_failures=11,new_aggregate_amplitude_failures=2,amplitude_target_crossings=1,
        amplitude_final_overactive_errors=sum(r['actual']['signed_error']>0 for r in amplitude['rows']),amplitude_final_underactive_errors=sum(r['actual']['signed_error']<0 for r in amplitude['rows']),
        conclusion='At this one development case, the28-metric local proposal improved all modeled scalars but did not enforce finite-step feasibility;21 new failures lie outside its current-gradient protection. Original finite gates correctly rejected it. Raw peak aliases share one event; finite-response residuals do not by themselves prove derivative correctness, pure curvature, infeasibility or generalization.',
        current_actual_passed_metrics=146,total_metrics=173,current_actual_passed_regions=31,total_regions=42,current_passed_floors=1439,total_floors=1440,
        quality='LOCAL_REGRESSION_STOP',original_CPU_and_plot_resources_closed=True,next_CPU_requirements_binding=next_,
        new_GPU_calls=0,new_model_calls=0,new_parameter_points=0,new_parameter_VJPs=0,new_solves=0,new_updates=0,
        new_coefficients_or_margins_or_safe_radius_selected=False,training_authorized=False,paper_files_edited=False)
    binding=p.save('execution_summary_20261018_v1.json',summary);target=binding['path']
    notice=(f'> **2026-10-18 E377真实保存输出CPU归因完成**：CPU{review["CPU_seconds"]:.3f}秒、峰值{review["CPU_peak_RSS_bytes"]}字节，原生物理评价逐项精确复现，CPU/绘图原Job与句柄关闭。'
        '28个已建模指标全部改善：原26失败修复20、剩6，两已有导数的通过门均改善；145未建模通过门中21新增失败、33恶化但仍过门、91未恶化。'
        '新增21项由13活动强度、4峰值别名、3时序项、1面部min组成；4峰值均为LArm1第49→50帧同一跳变（非四个独立事件），面部新增下界是第5帧eyeBlinkRight且min分支未换；原样例既有42区11新增失败、1修复，仍31/42。'
        f'6个旧失败均实际改善但仍超原门限{min(excess):.5f}%～{max(excess):.5f}%，4个处在局部活跃边界；Decimal60固定预测复核通过，实际有限响应残差远大于数值舍入，不改门限、不事后拟合或推断安全半径。'
        '完整验收正确拒绝该候选，不能把局部预测或28项改善当整体质量通过，也不能从单点区分纯高阶误差/导数近似/非光滑因素。'
        '下一仅CPU准备提案阶段保护表达式与成本契约，保留所有173/42/1440/上界，不能只补本次21项后重跑；本轮无GPU/模型调用/新点/求解/权重/缩放/回传/训练/holdout/论文修改。'
        f'见[归因结果]({target})及[归因图]({plot_render["plot_binding"]["path"]})。')
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        f=ROOT/name;text=f.read_text('utf8');p.c.require('E377真实保存输出CPU归因完成' not in text,'Unique CPU attribution delivery')
        pos=0 if name=='PROGRESS.md' else text.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        extra='\n'+local+'\n\n'
        if name.endswith('tasks.md'):extra+='- [x] P1 完成E377已有真实输出CPU归因：145通过门21/33/91分区、28有限响应复核、左前臂峰值别名/眼部单格/时序定位及可视化；无新模型实验。\n\n'
        f.write_text(text[:pos]+extra+text[pos:],'utf8');changed.append(name)
    f=ROOT/'paper-workbench/experiments.md';text=f.read_text('utf8');p.c.require('| E-377 |' not in text,'Unique CPU attribution experiment');pos=text.index('| E-376 |')
    row=(f'| E-377 | 已有真实输出CPU失败归因 | 原生评价精确重放、Decimal60固定28预测、物理逐帧/时序定位 | 28均改善但6未过门；145通过门21新增/33恶化仍通过/91未恶化；4峰值同一LArm1事件，单眼格越界 | [完整归因](../{target}) / [图](../{plot_render["plot_binding"]["path"]}) | {review["CPU_seconds"]:.3f}秒，无安全半径或整体质量通过；下一仅CPU保护/成本契约 | 无GPU/新点/回传/求解/系数调整/训练/论文修改 |\n')
    f.write_text(text[:pos]+row+text[pos:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        r=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr));p.c.require(r.returncode==0,'Workbench update/check passed')
    p.c.require('27 open / 364 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'One CPU analysis task delivered, no broken links')
    p.c.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks'],'Only existing workbench warnings')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):p.c.verify(row)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E377_CPU_ATTRIBUTION_REPORT_AND_VISUAL_DELIVERED',summary_binding=binding,
        finalizer_binding=p.c.snapshot(SOURCE)['binding'],workbench_commands=commands,operational_bindings=[p.c.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],
        all_frozen_inputs_sources_and_protected_files_unchanged=True,original_CPU_resources_closed=True,new_GPU_calls=0,new_model_points=0,new_solves=0,new_updates=0,training_authorized=False,paper_files_edited=False))
    print(json.dumps(dict(status=summary['status'],binding=receipt,CPU_seconds=review['CPU_seconds'])),flush=True)


if __name__=='__main__':main()
