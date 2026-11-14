"""Deliver one complete projected protection column, not a parameter update."""
from pathlib import Path
import json,math,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import review_e383_saved_direction_protection_v2 as p
SOURCE='assets/finalize_e383_saved_direction_protection_v1.py'


def main():
    p.c.framework_free();plan=p.load('CPU_plan_v1.json');review=p.load('CPU_review_v1.json');outcome=p.load('CPU_outcome_v1.json')
    clean=outcome['owned_cleanup']
    p.c.require(outcome['status']=='PASS_E383_CPU_REVIEW_AND_ORIGINAL_RESOURCES_CLOSED' and not outcome['errors']
        and clean['job_empty'] and clean['job_close']['closed'] and clean['popen_close']['physical_handle_closed'] and not clean['failure_facts']
        and review['CPU_seconds']<90 and outcome['parent_seconds']<110 and review['CPU_peak_RSS_bytes']<2<<30,
        'Bounded actual CPU physical-output transform/review and original resource closure')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):p.c.verify(row)
    b=review['report_binding'];p.c.require(p.c.snapshot(b['path'])['binding']==b,'Full frozen native/atomic result SHA')
    report=p.read(b['path']);contract=p.read(plan['inputs']['contract']['binding']['path']);rows=report['native_rows'];by={r['metric']:r for r in rows}
    p.c.require(report['status']=='PASS_SINGLE_SAVED_DIRECTION_COMPLETE_NATIVE_AND_ATOMIC_CPU_EXPRESSIONS'
        and len(by)==173 and sum(r['currently_passed'] for r in rows)==147
        and sum(r['full_parameter_covector_available'] for r in rows)==28
        and sum(r['known28_adjoint_error'] is not None for r in rows)==28,'Complete173 projected derivatives, full parameter covector coverage stays28')
    for original in contract['native_guard_rows']:
        r=by[original['metric']]
        p.c.require(r['original_native_value']==original['E346_value'] and r['original_native_cap']==original['original_native_cap']
            and r['currently_passed']==(r['original_native_value']<=r['original_native_cap']), 'Exact original values and strict native gates; no new quality outcome')
        p.c.require(all(math.isfinite(r[key]) for key in ('plus_unit_direction_derivative','minus_unit_direction_derivative',
            'independent_plus_derivative','independent_minus_derivative')),'Every metric has both formal directional expressions')
    coverage=report['coverage']
    filters=dict(all173=rows,original147_passing=[r for r in rows if r['currently_passed']],
        previous145_without_full_covector=[r for r in rows if not r['full_parameter_covector_available']],original26_failed=[r for r in rows if not r['currently_passed']])
    for key,part in filters.items():
        p.c.require(len(part)==coverage[key]['count'],'Coverage partition count')
        for orientation in ('plus','minus'):
            values=[r[orientation+'_unit_direction_derivative'] for r in part]
            p.c.require(coverage[key]['effects'][orientation]==dict(increasing_native_error=sum(v>0 for v in values),
                decreasing_native_error=sum(v<0 for v in values),zero_local_slope=sum(v==0 for v in values)), 'Independent derivative sign counts, no coefficient/orientation chosen')
    p.c.require(len(report['canonical42'])==42 and len(report['peak_transitions'])==2773
        and len(report['raw_face_coordinates'])==3060 and report['raw_face_inequality_count']==6120
        and len(report['original1440_floors'])==1440 and len(report['existential_obligations'])==7
        and len(report['MSE_support_identities'])==96 and len(report['face_energy_identities'])==14,
        'Original full native/atomic protection and support/face energy identities retained')
    p.c.require({(r['frame_to'],r['joint_index']) for r in report['peak_transitions']}=={(t,j) for t in range(1,60) for j in range(47)}
        and {(r['frame'],r['channel_index']) for r in report['raw_face_coordinates']}=={(t,ch) for t in range(60) for ch in range(51)}, 'Every physical transition and raw face coordinate covered exactly once')
    p.c.require(all(r['smooth_energy_derivative_verified'] for r in report['peak_transitions'])
        and all(r['future_witness_not_frozen'] for r in report['existential_obligations'])
        and all(r['maximum_error_over_numeric_limit']<=1 for r in report['geometry_checks']), 'Independent smooth-energy geometry and unselected existential witnesses')
    # First stopped CPU bookkeeping attempt is never reclassified as a successful run.
    stopped=p.read(plan['inputs']['prior_CPU_stop']['binding']['path']);oldclean=stopped['owned_cleanup']
    p.c.require(stopped['status']=='E383_CPU_REVIEW_STOP_NO_RETRY' and oldclean['job_empty'] and oldclean['job_close']['closed']
        and oldclean['popen_close']['physical_handle_closed'] and not oldclean['failure_facts'], 'Original alias-table lookup stop and original cleanup preserved')
    next_binding=p.save('next_CPU_remaining_direction_acquisition_contract_requirements_v1.json',dict(
        status='CPU_ONLY_REMAINING19_OUTPUT_RESPONSE_ACQUISITION_CONTRACT_NEXT',
        scope='Prepare a concrete bounded acquisition contract for the19 unmeasured original current20 directions. Preserve original manifest order, sameE346/B1/real complete four-window trajectory, fixed unit normalization and no coefficient/sign/weight/margin selection. Bind one accepted output-column formula pipeline to all173 native and expanded atomic guards per direction, all28 prior adjoint checks, exact13 primal arrays and live histories. Use actual first-case cost only as a labelled observation; account for named-map streaming, setup, durable capture, posthash/restoration, independent CPU review and cleanup. Choose a separately reviewable bounded batch size/stop budget without claiming linear timing extrapolation guarantees completion. CPU preparation only; no GPU, network, new parameter direction or solve.',
        source_single_direction_capture_binding=report['original_capture_binding'],
        complete_single_protection_column_binding=review['report_binding'],
        prior_real_single_case_binding=plan['inputs']['actual']['binding'],
        original_fixed_direction_index=0,remaining_direction_indices=list(range(1,20)),
        existing_parameter_full_covector_count_still28=True,projected_native_column_coverage='1/20',
        unknown19_columns_not_zero_filled=True,full_span_feasibility_unknown=True,
        current_single_direction_sign_conflicts_do_not_prove_full_span_infeasibility=True,
        new_GPU_case_requires_separate_human_acceptance=True,no_automatic_remaining19_batch=True,
        no_new_candidate_or_coefficients_or_solve_or_safe_radius=True,training_authorized=False,sealed_holdout_authorized=False))
    summary=dict(status='PASS_E383_ONE_SAVED_DIRECTION_ALL173_AND_ATOMIC_CPU_PROTECTION_REVIEW',
        report_binding=review['report_binding'],CPU_review_binding=p.c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],
        CPU_outcome_binding=p.c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],original_CPU_technical_stop_binding=plan['inputs']['prior_CPU_stop']['binding'],
        CPU_seconds=review['CPU_seconds'],CPU_parent_seconds=outcome['parent_seconds'],CPU_peak_RSS_bytes=review['CPU_peak_RSS_bytes'],
        original_saved_real_direction_index=0,original_real_output_capture_binding=report['original_capture_binding'],
        original173_native_values_exactly_replayed=True,original173_caps_and147_passing_and42_predicates_retained=True,
        one_output_geometry_CPU_dual_level=1,no_full_network_or_parameter_AD_executed=True,
        independent_method='SciPy rotations and explicit SO3 right-Jacobian Exp/Log calculus; every primitive coordinate and173 signed scalar reductions compared against CPU forwardAD physical transforms.',
        minimum_principal_log_pi_margin=report['minimum_independent_principal_log_pi_margin'],
        maximum_primitive_abs_error=max(r['maximum_abs_error'] for r in report['geometry_checks']),
        maximum_independent_native_slope_error=max(r['maximum_independent_slope_error'] for r in rows),
        maximum_known28_adjoint_error=max(r['known28_adjoint_error'] for r in rows if r['known28_adjoint_error'] is not None),
        native_metrics_with_one_projected_response=173,previously_missing_full_covector_metrics_with_one_projected_response=145,
        full_parameter_covector_coverage_still28=True,remaining_projected_direction_columns_unknown=19,
        canonical42=42,transition_energy_primitives=2773,raw_face_coordinates=3060,raw_face_inequalities=6120,
        original1440_floors=1440,existential_obligations=7,existential_future_witness_not_selected=True,
        MSE_support_identity_checks=96,face_energy_identity_checks=14,coverage=coverage,
        all_current_native_peak_and_range_active_aliases_preserved=True,
        current_native_abs_kink_count=sum(r['branch'].get('at_abs_kink',False) for r in rows),
        near_identity_atomic_norm_slopes_not_admitted=sum(r['near_identity_norm_slope_not_admitted'] for r in report['peak_transitions']),
        both_orientations_have_conflicts_not_an_accepted_correction=True,
        increasing_local_error_is_not_predicted_finite_gate_failure=True,
        slope_conflicts_not_a_full20_span_infeasibility_certificate=True,
        next_CPU_requirements_binding=next_binding,original_CPU_resources_closed=True,
        new_GPU_calls=0,new_model_calls=0,new_full_network_JVPs=0,new_parameter_VJPs=0,new_parameter_points=0,new_updates=0,new_solves=0,
        no_orientation_coefficient_margin_or_safe_radius_selected=True,quality='LOCAL_REGRESSION_STOP',
        unchanged_original_reference_quality_passed=147,quality_total=173,training_authorized=False,paper_files_edited=False)
    binding=p.save('execution_summary_20261018_v1.json',summary);target=binding['path']
    notice=(f'> **2026-10-18 E383已保存单方向完整保护斜率CPU复核通过**：只用E382保存的E34660帧原值/真实方向响应，一次小型CPU物理输出双数变换与独立SciPy/SO3右雅可比Exp/Log公式逐坐标复核，173原生值精确重放，全部173指标两取向斜率、原42直接谓词、2773平滑过渡能量/3060面部坐标6120界、原1440下限与7存在谓词覆盖；96MSE支持/14面部能量恒等式及原28真实伴随通过，当前峰值/极值活跃别名保持，未固定未来见证。'
        f'CPU{review["CPU_seconds"]:.3f}秒，峰值{review["CPU_peak_RSS_bytes"]}字节，原CPU Job/句柄关闭；原生斜率独立最大绝对差1.77e-8、原28误差6.52e-9，pi最小距离{report["minimum_independent_principal_log_pi_margin"]:.6f}弧度；初次CPU别名表读错文件的停止/关闭记录保留，仅修复绑定，未调容差/公式/门限。'
        '正向使26失败项5降21升、147原通过项21降126升；反向使26失败项21降5升、原通过项126降21升。145此前缺完整参数图的指标现有这一投影列（反向125降20升）；这不是新增145张完整参数梯度，另19列仍未知。正斜率不等于有限步越门，两个取向的局部冲突不证明完整20维不可行，未选正负、系数、余量或半径。'
        '无GPU/网络调用/完整网络JVP/新点/参数回传/求解/更新/训练/论文修改，原质量147/173不变。下一仅CPU准备其余19个原命名方向的有界采集契约及每列完整保护/验收预算；不得由首例耗时线性保证完成，不自动启动新批次。'
        f'见[完整173与原子保护方向响应]({target})。')
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;text=path.read_text('utf8');p.c.require('E383已保存单方向完整保护斜率CPU复核通过' not in text,'Unique one-column protection delivery')
        pos=0 if name=='PROGRESS.md' else text.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        add='\n'+local+'\n\n'
        if name.endswith('tasks.md'):add+='- [x] P1 完成E383已保存单方向的173原生/42/2773过渡能量/3060面部/1440下限/7存在保护斜率及独立SO3/28伴随CPU复核；非完整参数梯度或有限步质量通过。\n\n'
        path.write_text(text[:pos]+add+text[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';text=path.read_text('utf8');p.c.require('| E-383 |' not in text,'Unique single-column scientific review row');pos=text.index('| E-382 |')
    row=(f'| E-383 | 已保存真实单方向完整保护斜率CPU复核 | CPU输出物理双数+独立SO3右雅可比；173/42/2773/3060/1440/7OR | 173原值/28伴随/96支持/14能量通过；反向21失败项降、5升，21原通过项升，未选取向 | [完整保护单列](../{target}) | 145此前缺图指标仅获得这一投影列，19列未知；非有限步失败/安全或全空间不可行证书 | CPU{review["CPU_seconds"]:.3f}秒，无GPU/网络/新点/参数回传/求解/更新/训练/论文修改 |\n')
    path.write_text(text[:pos]+row+text[pos:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr));p.c.require(result.returncode==0,'Workbench update/check completed')
    p.c.require('27 open / 370 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'One complete projected-column task delivered, no broken links')
    p.c.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks'],'Only existing workbench warnings')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):p.c.verify(row)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E383_COMPLETE_ONE_PROJECTED_PROTECTION_COLUMN_DELIVERED_CPU_ONLY',
        summary_binding=binding,finalizer_binding=p.c.snapshot(SOURCE)['binding'],workbench_commands=commands,
        operational_bindings=[p.c.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],
        all_frozen_sources_inputs_and_protected_files_unchanged=True,original_CPU_resources_closed=True,
        no_new_network_or_GPU_or_parameter_case_or_solve_started=True,training_authorized=False,paper_files_edited=False))
    print(json.dumps(dict(status=summary['status'],binding=receipt,CPU_seconds=review['CPU_seconds'])),flush=True)


if __name__=='__main__':main()
