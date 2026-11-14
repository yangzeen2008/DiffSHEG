"""Admit exactly one completed real direction; no subsequent model/AD/solve work."""
from pathlib import Path
import json,math,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e380_one_direction_v3 as p
SOURCE='assets/finalize_e382_one_direction_execution_v1.py'


def main():
    p.common.framework_free();protocol=p.load('protocol_v1.json');p.check(protocol)
    auth=p.load('user_authorization_v1.json');outcome=p.load('actual_outcome_v1.json');worker=p.load('worker_result_v1.json')
    cpu=p.load('author_review_v1.json');review=p.load('all28_adjoint_and13_primal_review_v1.json')
    coordinator=p.load('coordinator_result_v1.json');root=p.load('root_coordinator_outcome_v1.json')
    for key,path in [('protocol_binding',p.NS+'/protocol_v1.json'),('startup_acceptance_binding',p.NS+'/startup_acceptance_v1.json'),
        ('CPU_plan_binding',p.NS+'/CPU_review_plan_v1.json'),('orchestrator_binding',p.COORD)]:
        p.require(auth[key]==p.snapshot(path)['binding'],'Accepted one-case frozen execution bindings')
    p.require(auth['scope']==p.SCOPE and auth['direct_human_reply_confirmed'] is True
        and auth['parameter_directions_authorized']==1 and auth['total_seconds_authorized']==600,'Actual human single-case authorization')
    p.require(outcome['status']==worker['status']=='COMPLETE_ONE_E380_DIRECTION_CAPTURE_NO_ADMISSION'
        and coordinator['status']=='PASS_ONE_REAL_DIRECTION_AND_CPU_WITHIN_600_SECONDS'
        and root['status']=='PASS_E380_ROOT_AND_ORIGINAL_HANDLE_CLOSED'
        and cpu['status']==review['status']=='PASS_ONE_REAL_DIRECTION_ALL13_PRIMALS_AND28_ADJOINTS'
        and not any(x['errors'] for x in (outcome,coordinator,root)), 'Actual worker, independent CPU, owner and root completion all passed')
    p.require(0<coordinator['total_seconds']<600 and outcome['outer_elapsed_seconds']<480
        and cpu['CPU_seconds']<80 and worker['CUDA_peak_allocated_bytes']<=protocol['cuda_allocated_bytes']
        and cpu['CPU_peak_RSS_bytes']<protocol['CPU_RSS_bytes'],'Actual total/phase/CUDA and CPU resource bounds')
    handles=[outcome['owned_cleanup']['popen_close'],root['original_coordinator_handle_close']]
    handles += [r['result'] for r in coordinator['coordinator_owned_handle_closures']]
    p.require(len(handles)==4,'Exactly original actual worker, GPU parent, CPU reviewer and coordinator handles')
    for cleanup in (outcome['owned_cleanup'],coordinator['outer_owned_cleanup']):
        p.require(cleanup['job_empty'] and cleanup['job_close']['closed'] and not cleanup['failure_facts']
            and not cleanup.get('ledger_failure_facts',[]),'Inner and outer original Jobs empty/physically closed')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exits=[]
    for handle in handles:
        p.require(handle['physical_handle_closed'] and handle['primary_failure'] is None and not handle['secondary_failures'],'Original process handle physically closed')
        original=handle['original_process'];exits.append(not_live(dict(pid=original['pid'],native_birth_100ns=original['native_create_time_100ns'])))
    p.require(worker['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),800)
        and worker['parameter_directions']==1 and worker['parameter_VJPs']==worker['optimizer_updates']==worker['new_parameter_points']==0,
        'One complete four-window forward-AD direction, no replay/finite differences/backward/new point/update')
    p.require(worker['source_probe_restored'] and worker['temporary_E346_and_B1_restored']
        and worker['original_parameter_and_buffer_objects_and_versions_restored'] and worker['durable_capture_before_post_hash']
        and worker['state_hash_before']==worker['state_hash_after']==protocol['derived_encoder_hash'],
        'Original full source, temporary E346/B1, object/version/RNG/options restoration and durable capture order')
    p.require(cpu['all13_primal_arrays_exact'] and cpu['all3_internal_prefix_tangents_checked'] and cpu['all28_adjoint_checks_passed']
        and review['primal_arrays_exact']==13 and review['internal_history_tangents_checked']==3 and review['adjoints_passed']==28,
        'Every original saved primal byte and generated prefix/adjoint check passed')
    rows=review['rows'];spec=p.read(next(r['binding']['path'] for r in protocol['materials'] if r['role']=='normal_spec'))
    p.require(len(rows)==28 and [r['metric'] for r in rows]==spec['metric_order'],'All28 original metric order, not an observed subset')
    for i,row in enumerate(rows):
        want=spec['expected_native_adjoint_response'][i][0]
        tol=protocol['adjoint_abs_tolerance']+protocol['adjoint_rel_tolerance']*abs(want)
        p.require(all(math.isfinite(row[k]) for k in ('observed_JVP_adjoint','independent_Decimal60_adjoint','expected_existing_VJP_adjoint','absolute_error','numerical_tolerance'))
            and row['expected_existing_VJP_adjoint']==want and row['numerical_tolerance']==tol
            and row['absolute_error']==abs(row['observed_JVP_adjoint']-want)<=tol and row['passed']
            and row['independent_dot_error']<=row['independent_dot_tolerance'],'Unchanged predeclared numerical AD tolerances and independent Decimal60 dot agreement')
    for b in (worker['raw_binding'],cpu['review_binding']):p.require(p.snapshot(b['path'])['binding']==b,'Actual saved output/tangent and independent review full SHA')
    p.require(worker['raw_binding']==review['raw_binding']==p.load('direction_capture_v1.json')['raw_binding'],'Exactly original durable22-array capture')
    mat={r['role']:r for r in protocol['materials']}
    for key,role in [('anchor_input','anchor_delta'),('direction_input','direction')]:
        p.require(worker[key]['full_SHA_verified'] and worker[key]['all_named_coordinates_verified']
            and worker[key]['binding']==mat[role]['binding'] and worker[key]['coordinates']==156042224,'Actual streamed complete original named input SHA')
    p.require(worker['direction_input']['named_digest']==protocol['direction_named_digest'],'Exact original selected direction named digest')
    for row in protocol['materials']:
        p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Consumed original material identities unchanged')
        if row['binding']['bytes']<4<<20:p.verify(p.clean_row(row))
    next_binding=p.save('next_CPU_saved_direction_protection_review_requirements_v1.json',dict(
        status='CPU_ONLY_REVIEW_SAVED_ONE_DIRECTION_RESPONSE_NEXT_NO_NEW_NETWORK',
        actual_capture_binding=worker['raw_binding'],accepted_direction_index=0,original_anchor_hash=protocol['temporary_anchor_hash'],
        scope='Use the already saved real E346 primal and this one accepted output response on CPU to prepare and review native/atomic guard directional-derivative expressions. Cover all original173 native metrics,42 canonical regions,1440 floors and upper, plus E3782773 transitions/3060 raw face coordinates and existential obligations. Preserve exact original native gates, support/alias/abs/extreme branches and nonsmooth caveats; distinguish existing28 numerical adjoint checks from newly derived output-space expressions. Report protected passing-guard effects without selecting a parameter coefficient, sign, weight, margin or solve. No new complete-model calls, GPU execution, parameter maps, actual parameter direction, candidate or batch.',
        source_expression_and_saved_data_review_only=True,
        required_before_any_CPU_AD_execution='Freeze the exact CPU-only output/response transforms and numeric review/budget first; no full-network derivative or new actual model case is authorized.',
        original28_actual_adjoint_pass_is_not_full173_derivative_validation=True,
        twenty_direction_batch_unprepared_and_unauthorized=True,no_JVP_cost_multiplication_as_guarantee=True,
        no_new_candidate_or_safe_radius_or_quality_claim=True,no_coefficients_or_solve=True,
        training_authorized=False,sealed_holdout_authorized=False))
    summary=dict(status='PASS_E382_ONE_REAL_E346_DIRECTION_JVP_AND_INDEPENDENT_CPU_ADMITTED',
        accepted_protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],authorization_binding=p.snapshot(p.NS+'/user_authorization_v1.json')['binding'],
        coordinator_binding=p.snapshot(p.NS+'/coordinator_result_v1.json')['binding'],root_outcome_binding=p.snapshot(p.NS+'/root_coordinator_outcome_v1.json')['binding'],
        GPU_outcome_binding=p.snapshot(p.NS+'/actual_outcome_v1.json')['binding'],worker_result_binding=p.snapshot(p.NS+'/worker_result_v1.json')['binding'],
        CPU_review_binding=p.snapshot(p.NS+'/author_review_v1.json')['binding'],all28_numeric_review_binding=cpu['review_binding'],
        actual_raw_capture_binding=worker['raw_binding'],actual_field_calls_per_network=800,actual_parameter_directions=1,
        direction_index=0,direction_metric=protocol['direction_metric'],original_E346_hash=protocol['temporary_anchor_hash'],
        total_case_seconds=coordinator['total_seconds'],GPU_parent_seconds=outcome['outer_elapsed_seconds'],
        adapter_capture_and_restoration_phase_seconds=worker['actual_forward_AD_seconds'],
        adapter_phase_includes_capture_and_source_probes_not_pure_kernel_time=True,
        CPU_review_seconds=cpu['CPU_seconds'],CPU_peak_RSS_bytes=cpu['CPU_peak_RSS_bytes'],
        CUDA_peak_allocated_bytes=worker['CUDA_peak_allocated_bytes'],CUDA_peak_reserved_bytes=worker['CUDA_peak_reserved_bytes'],
        all13_primal_arrays_bitwise_equal_to_saved_E346=True,all3_generated_prefix_tangents_checked=True,
        actual_native_adjoint_observations=28,actual_native_adjoint_passed=28,expected_matrix_entries_not_misreported_as_observations=True,
        maximum_native_adjoint_abs_error=max(r['absolute_error'] for r in rows),maximum_adjoint_error_to_original_numerical_tolerance_ratio=max(r['absolute_error']/r['numerical_tolerance'] for r in rows),
        independent_Decimal60_dot_checks_passed=28,original_numerical_AD_tolerances_unchanged=True,
        original_two_noise_draws_per_window_constant_tangent_and_order_checked_by_executed_frozen_adapter=True,
        full_original_state_B1_RNG_options_objects_versions_restored=True,
        original_process_exit_observations=exits,all4_original_process_handles_physically_closed=True,
        original_inner_outer_Jobs_empty_and_closed=True,original_GPU_resources_released=True,
        real_forward_AD_support_verified_only_for_this_one_complete_reference_direction=True,
        all20_direction_response_matrix_not_collected=True,remaining_unmeasured_directions=19,
        no_full20_runtime_or_peak_or_feasibility_claim=True,
        original173_42_1440_upper_gates_preserved=True,native_quality_not_recomputed_this_case=True,
        exact_E346_primal_parity_retains_existing_quality_profile=True,
        original_reference_quality_passed=147,original_reference_quality_total=173,rejected_candidate_quality_passed=146,
        quality='LOCAL_REGRESSION_STOP',no_new_quality_improvement_claim=True,
        next_CPU_requirements_binding=next_binding,new_parameter_VJPs=0,new_parameter_points=0,new_solves=0,new_updates=0,
        automatic_retries=0,automatic_later_batches=False,training_authorized=False,paper_files_edited=False)
    binding=p.save('actual_execution_result_20261018_v1.json',summary);target=binding['path']
    notice=(f'> **2026-10-18 E382真实完整模型单方向JVP与独立CPU验收通过**：本次用户释放显存后预启动10553MiB、原执行前预检10548MiB通过10GiB原门，原E346完整参考/第1固定单位方向完成四窗RK4/50、每网络800场，13原值数组逐字节等于已保存E346，3内部生成前缀方向响应及全部28原生VJP/JVP伴随值通过；独立Decimal60点积通过，最大原生伴随绝对差6.52e-9、最大误差/原数值容差2.31e-8，未改数值或科学门限。'
        f'总{coordinator["total_seconds"]:.2f}秒（上限600），GPU父{outcome["outer_elapsed_seconds"]:.2f}秒，带保存/状态探针的适配器阶段{worker["actual_forward_AD_seconds"]:.2f}秒并非纯内核耗时，CPU{cpu["CPU_seconds"]:.3f}秒；峰值CUDA分配{worker["CUDA_peak_allocated_bytes"]}字节（约{worker["CUDA_peak_allocated_bytes"]/(1<<30):.2f}GiB）。'
        '原模型/临时E346与B1/随机流/选项/对象版本恢复，4原进程句柄、原内外Job及退出身份复核通过，GPU工作进程已释放。仅此一个方向的完整JVP兼容/成本得到实测，观测28项，不把560预期项称实际观测；其余19方向未采，不自动批量。'
        '无参数有限差分/新点/反向回传/求解/更新/训练/论文修改；13原值一致沿用E346147/173，未重新算全部质量门、不称质量改善或训练准入。下一仅CPU处理保存的原值/方向响应，准备完整173与原子保护项斜率表达式/分支复核；无新网络/导数批次、系数、余量、求解或安全半径。'
        f'见[真实单方向与独立CPU验收]({target})。')
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;text=path.read_text('utf8');p.require('E382真实完整模型单方向JVP与独立CPU验收通过' not in text,'Unique real single-direction delivery')
        pos=0 if name=='PROGRESS.md' else text.index('\n')+1
        local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        add='\n'+local+'\n\n'
        if name.endswith('tasks.md'):add+='- [x] P1 完成E382真实完整模型单方向JVP/800场、13原值/3生成前缀/28伴随独立CPU验收及原资源恢复关闭；不自动追加19方向，质量仍未通过。\n\n'
        path.write_text(text[:pos]+add+text[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';text=path.read_text('utf8');p.require('| E-382 |' not in text,'Unique actual direction experiment row');pos=text.index('| E-381 |')
    row=(f'| E-382 | 真实完整E346单方向JVP | 原第1单位方向/四窗800场/无checkpoint | 13原值逐字节、3生成前缀、28伴随/Decimal60全部通过；4原句柄/内外Job关闭 | [真实执行与独立验收](../{target}) | 总{coordinator["total_seconds"]:.2f}秒、CUDA分配约{worker["CUDA_peak_allocated_bytes"]/(1<<30):.2f}GiB；仅此方向兼容/成本，19方向未采 | 零更新/新点/回传/求解；原质量147/173保持，不是质量通过；下一仅CPU保存响应分析 |\n')
    path.write_text(text[:pos]+row+text[pos:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr));p.require(result.returncode==0,'Workbench update/check completed')
    p.require('27 open / 369 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'One actual direction task delivered, no broken links')
    p.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks'],'Only existing workbench warnings')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    receipt=p.save('actual_execution_post_delivery_checks_v1.json',dict(status='PASS_E382_ONE_REAL_DIRECTION_DELIVERED_NO_ADDITIONAL_BATCH',
        actual_summary_binding=binding,finalizer_binding=p.snapshot(SOURCE)['binding'],workbench_commands=commands,
        operational_bindings=[p.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],
        frozen_scientific_sources_inputs_and_protected_files_unchanged=True,original_all_created_resources_closed=True,
        no_additional_actual_case_or_direction_or_solve_started=True,training_authorized=False,paper_files_edited=False))
    print(json.dumps(dict(status=summary['status'],binding=receipt,total_seconds=summary['total_case_seconds'])),flush=True)


if __name__=='__main__':main()
