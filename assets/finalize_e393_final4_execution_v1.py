"""Independently admit completed columns from the one accepted final E392 batch."""
from pathlib import Path
import json,math,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import batch_e392_final_directions_v1 as b
p=b.p
SOURCE='assets/finalize_e393_final4_execution_v1.py'


def main():
    p.common.framework_free()
    protocol=p.load('batch_protocol_v1.json');auth=p.load('user_authorization_v1.json')
    actual=p.load('batch_coordinator_result_v1.json');root=p.load('root_batch_outcome_v1.json')
    p.require(auth['scope']==b.SCOPE and auth['direction_indices']==[16,17,18,19]
        and auth['total_seconds_authorized']==900 and auth['direct_human_reply_confirmed'],'One accepted final-four batch only')
    for key,path in [('batch_protocol_binding',p.BATCH_NS+'/batch_protocol_v1.json'),
        ('startup_binding',p.BATCH_NS+'/startup_acceptance_v1.json'),('batch_source_binding',b.SOURCE)]:
        p.require(auth[key]==p.snapshot(path)['binding'],'Unchanged human-accepted execution bindings')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exits=[];handles=[]
    def handle(h):
        p.require(h['physical_handle_closed'] and h['primary_failure'] is None and not h['secondary_failures'],'Original owned Popen handle physically closed')
        o=h['original_process'];exits.append(not_live(dict(pid=o['pid'],native_birth_100ns=o['native_create_time_100ns'])));handles.append(h)
    def clean(c):
        p.require(c and c['job_empty'] and c['job_close']['closed'] and not c['failure_facts']
            and not c.get('ledger_failure_facts',[]),'Original owned Job empty and physically closed')
    clean(actual['outer_owned_cleanup']);handle(root['original_handle_close'])
    if actual['outer_owned_cleanup'].get('popen_close'):handle(actual['outer_owned_cleanup']['popen_close'])
    selected=actual['completed_columns'];indices=[x['index'] for x in selected]
    p.require(indices==list(range(16,16+len(indices))) and len(indices)<=4,'Only completed original-order prefix may be admitted')
    complete=not actual['errors'] and not root['errors'] and len(indices)==4
    if complete:p.require(actual['status']=='PASS_E392_FOUR_REAL_DIRECTIONS_AND_FULL_CPU_REVIEW'
        and root['status']=='PASS_E392_BATCH_ROOT_CLOSED' and 0<actual['total_seconds']<900,'All four passed in original whole-case budget')
    details=[];reports=[]
    prior_binding=protocol['prior_native_projected_matrix_binding']
    p.require(p.snapshot(prior_binding['path'])['binding']==prior_binding,'Original accepted sixteen-column matrix unchanged')
    prior=p.read(prior_binding['path']);p.require(prior['direction_indices']==list(range(16)),'Exact existing sixteen accepted projected columns')
    for entry in prior['original_column_reports']:
        bound=entry['binding'];p.require(p.snapshot(bound['path'])['binding']==bound,'Original accepted full protection column SHA')
        reports.append((entry['index'],p.read(bound['path']),bound))
    prior_sources=p.read('logs/e389_third_direction_batch_20261018_v2/batch_protocol_v1.json')
    for row in prior_sources['sources']+prior_sources['protected']:p.verify(row)
    failed_attempts=[]
    for index in protocol['direction_indices']:
        if index in indices:continue
        prefix=b.case_path(index,'')
        if not (ROOT/(prefix+'run_consumed_v1.json')).exists():continue
        failed=dict(index=index)
        for name,cleanup_key,handle_key in [('actual_outcome_v1.json','owned_cleanup',None),
            ('coordinator_result_v1.json','outer_owned_cleanup',None),('root_coordinator_outcome_v1.json',None,'original_coordinator_handle_close')]:
            path=prefix+name
            if not (ROOT/path).exists():continue
            value=p.read(path);failed[name]=p.snapshot(path)['binding']
            if cleanup_key and value.get(cleanup_key):
                cleanup=value[cleanup_key];clean(cleanup)
                if cleanup.get('popen_close'):handle(cleanup['popen_close'])
            if handle_key:handle(value[handle_key])
            for closure in value.get('coordinator_owned_handle_closures',[]):handle(closure['result'])
        observations=[]
        for name in ('actual_child_resource_guard_stop_facts_v1.json','worker_entry_before_input_hashes_v1.json',
            'worker_inputs_verified_before_CUDA_v1.json','worker_imports_before_CUDA_checks_v1.json'):
            if (ROOT/(prefix+name)).exists():observations.append(dict(binding=p.snapshot(prefix+name)['binding'],value=p.read(prefix+name)))
        failed['actual_saved_observations']=observations;failed_attempts.append(failed)
    for entry in selected:
        i=entry['index'];read=lambda n:p.read(b.case_path(i,n))
        cp=read('protocol_v1.json');worker=read('worker_result_v1.json');outcome=read('actual_outcome_v1.json')
        cr=read('coordinator_result_v1.json');rr=read('root_coordinator_outcome_v1.json');cpu=read('author_review_v1.json')
        review=read('all28_adjoint_and13_primal_review_v1.json')
        p.require(cp['direction_index']==i and cpu['direction_index']==i and entry['seconds']<240
            and worker['status']==outcome['status']=='COMPLETE_ONE_E392_DIRECTION_CAPTURE_NO_ADMISSION'
            and cr['status']=='PASS_ONE_REAL_DIRECTION_AND_CPU_WITHIN_600_SECONDS'
            and rr['status']=='PASS_E392_ROOT_AND_ORIGINAL_HANDLE_CLOSED'
            and cpu['status']==review['status']=='PASS_ONE_REAL_DIRECTION_ALL13_PRIMALS_AND28_ADJOINTS'
            and not any(r['errors'] for r in (outcome,cr,rr)),'Completed original-index case and strict whole-column cap')
        clean(outcome['owned_cleanup']);clean(cr['outer_owned_cleanup'])
        for h in [outcome['owned_cleanup']['popen_close'],rr['original_coordinator_handle_close'],entry['column_root_close']]+[r['result'] for r in cr['coordinator_owned_handle_closures']]:handle(h)
        p.require(worker['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),800)
            and worker['parameter_directions']==1 and worker['parameter_VJPs']==worker['optimizer_updates']==worker['new_parameter_points']==0
            and worker['source_probe_restored'] and worker['temporary_E346_and_B1_restored']
            and worker['original_parameter_and_buffer_objects_and_versions_restored'] and worker['durable_capture_before_post_hash']
            and worker['state_hash_before']==worker['state_hash_after']==cp['derived_encoder_hash'],'Complete real trajectory, zero update and original state restoration')
        p.require(cpu['all173_and_atomic_protection_checked'] and cpu['all13_primal_arrays_exact']
            and cpu['all3_internal_prefix_tangents_checked'] and cpu['all28_adjoint_checks_passed']
            and review['primal_arrays_exact']==13 and review['internal_history_tangents_checked']==3 and review['adjoints_passed']==28
            and cpu['CPU_seconds']<80 and cpu['CPU_peak_RSS_bytes']<2<<30
            and worker['CUDA_peak_allocated_bytes']<=cp['cuda_allocated_bytes'],'All original output/history/adjoint and memory checks')
        material={r['role']:r for r in cp['materials']};spec=p.read(material['normal_spec']['binding']['path'])
        p.require([r['metric'] for r in review['rows']]==spec['metric_order'],'Complete original28 metric order')
        for k,r in enumerate(review['rows']):
            want=spec['expected_native_adjoint_response'][k][i];tol=cp['adjoint_abs_tolerance']+cp['adjoint_rel_tolerance']*abs(want)
            p.require(r['expected_existing_VJP_adjoint']==want and r['numerical_tolerance']==tol
                and r['absolute_error']==abs(r['observed_JVP_adjoint']-want)<=tol and r['passed']
                and r['independent_dot_error']<=r['independent_dot_tolerance'],'Correct indexed original numerical adjoint and Decimal60 check')
        for binding in (worker['raw_binding'],cpu['review_binding'],cpu['protection_binding']):
            p.require(p.snapshot(binding['path'])['binding']==binding,'Complete actual capture and CPU report SHA')
        p.require(entry['protection_binding']==cpu['protection_binding'] and entry['CPU_review_binding']==p.snapshot(b.case_path(i,'author_review_v1.json'))['binding']
            and worker['raw_binding']==review['raw_binding']==read('direction_capture_v1.json')['raw_binding'],'Batch admission tied to original durable evidence')
        for key,role in [('anchor_input','anchor_delta'),('direction_input','direction')]:
            p.require(worker[key]['full_SHA_verified'] and worker[key]['all_named_coordinates_verified']
                and worker[key]['coordinates']==156042224 and worker[key]['binding']==material[role]['binding'],'Original complete named input streamed and SHA checked')
        p.require(worker['direction_input']['named_digest']==cp['direction_named_digest'],'Original fixed named direction')
        for row in cp['materials']:
            p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Consumed input identity unchanged')
            if row['binding']['bytes']<4<<20:p.verify(p.clean_row(row))
        platform_record=read('platform_metadata_before_worker_v1.json');request=read('request_v1.json');platform_fact=read('worker_actual_platform_cache_v1.json')
        p.require(p.snapshot(b.case_path(i,'platform_metadata_before_worker_v1.json'))['binding']==request['platform_metadata_binding']
            and platform_record['descriptor']==read('pipeline_deadline_v1.json')['descriptor']
            and platform_fact['status']=='ACTUAL_SAME_HOST_UNAME_CACHE_INSTALLED_ORIGINAL_FUNCTIONS_PRESERVED'
            and platform_fact['original_platform_functions_preserved'] and platform_fact['values']==platform_record['actual_metadata']['values'],
            'Actual owned same-host metadata bound to original case; no platform/Torch function replacement')
        report=p.read(cpu['protection_binding']['path']);contract=p.read(material['protection_contract']['binding']['path'])
        rows=report['native_rows'];p.require(report['direction_index']==i and len(rows)==173
            and [r['metric'] for r in rows]==[r['metric'] for r in contract['native_guard_rows']]
            and sum(r['currently_passed'] for r in rows)==147,'All173 exact original scalar rows, no changed quality')
        for r,old in zip(rows,contract['native_guard_rows']):
            p.require(r['original_native_value']==old['E346_value'] and r['original_native_cap']==old['original_native_cap']
                and all(math.isfinite(r[k]) for k in ('plus_unit_direction_derivative','minus_unit_direction_derivative','independent_plus_derivative','independent_minus_derivative')),'Original strict native values/caps and finite independently reviewed derivatives')
        p.require(len(report['canonical42'])==42 and len(report['peak_transitions'])==2773
            and len(report['raw_face_coordinates'])==3060 and report['raw_face_inequality_count']==6120
            and len(report['original1440_floors'])==1440 and len(report['existential_obligations'])==7
            and len(report['MSE_support_identities'])==96 and len(report['face_energy_identities'])==14
            and all(r['future_witness_not_frozen'] for r in report['existential_obligations'])
            and all(r['smooth_energy_derivative_verified'] for r in report['peak_transitions'])
            and all(r['maximum_error_over_numeric_limit']<=1 for r in report['geometry_checks']), 'Full original atomic coverage, identities and independent geometry')
        reports.append((i,report,cpu['protection_binding']))
        details.append(dict(index=i,actual_platform_metadata_binding=request['platform_metadata_binding'],actual_platform_cache_binding=p.snapshot(b.case_path(i,'worker_actual_platform_cache_v1.json'))['binding'],original_platform_functions_preserved=True,metric=cp['direction_metric'],whole_column_seconds=entry['seconds'],GPU_parent_seconds=outcome['outer_elapsed_seconds'],
            adapter_seconds_including_capture_and_state_probes=worker['actual_forward_AD_seconds'],CPU_seconds=cpu['CPU_seconds'],
            CUDA_peak_allocated_bytes=worker['CUDA_peak_allocated_bytes'],CPU_peak_RSS_bytes=cpu['CPU_peak_RSS_bytes'],
            maximum_adjoint_abs_error=max(r['absolute_error'] for r in review['rows']),
            maximum_error_over_original_adjoint_tolerance=max(r['absolute_error']/r['numerical_tolerance'] for r in review['rows']),
            maximum_native_independent_slope_error=max(r['maximum_independent_slope_error'] for r in rows),
            capture_binding=worker['raw_binding'],protection_binding=cpu['protection_binding']))
    metric_order=[r['metric'] for r in reports[0][1]['native_rows']]
    p.require(all([r['metric'] for r in report['native_rows']]==metric_order for _,report,_ in reports),'Accepted native columns align by exact original metric name')
    baseline_rows=reports[0][1]['native_rows']
    for index,report,bound in reports:
        p.require(sum(r['known28_adjoint_error'] is not None for r in report['native_rows'])==28
            and all((r['original_native_value'],r['original_native_cap'],r['currently_passed'])==
                (base['original_native_value'],base['original_native_cap'],base['currently_passed'])
                for r,base in zip(report['native_rows'],baseline_rows)),
            'All admitted columns share the same exact original173 values/caps/flags and each retains28 real adjoint checks')
    if complete:p.require([i for i,_,_ in reports]==list(range(20)),'Every one of the twenty original directions appears exactly once, no unknown or duplicate column')
    matrix=p.save('admitted_native_projected_columns_v1.json',dict(status='ACTUAL_ACCEPTED_COLUMNS_ONLY_UNKNOWN_NOT_ZERO_FILLED',
        direction_indices=[i for i,_,_ in reports],metric_order=metric_order,
        plus_response_rows=[[report['native_rows'][k]['plus_unit_direction_derivative'] for _,report,_ in reports] for k in range(173)],
        minus_response_rows=[[report['native_rows'][k]['minus_unit_direction_derivative'] for _,report,_ in reports] for k in range(173)],
        original_column_reports=[dict(index=i,binding=bound) for i,_,bound in reports],
        remaining_unknown_direction_indices=list(range(16+len(selected),20)),
        primitive_responses_retained_in_original_per_column_reports=True,no_coefficient_sign_margin_or_radius_selected=True))
    summary=dict(status='PASS_E393_FOUR_REAL_DIRECTIONS_AND_FULL_PROTECTION_ADMITTED' if complete else 'E393_ACTUAL_BATCH_STOP_COMPLETED_PREFIX_ONLY',
        batch_coordinator_binding=p.snapshot(p.BATCH_NS+'/batch_coordinator_result_v1.json')['binding'],root_outcome_binding=p.snapshot(p.BATCH_NS+'/root_batch_outcome_v1.json')['binding'],
        authorization_binding=p.snapshot(p.BATCH_NS+'/user_authorization_v1.json')['binding'],native_projected_matrix_binding=matrix,
        batch_total_seconds=actual['total_seconds'],actual_batch_errors=actual['errors'],root_errors=root['errors'],
        failed_attempts=failed_attempts,previous_16_accepted_columns_preserved=True,
        previous_unobserved_guard_stop_root_cause_not_retroactively_proven=True,
        accepted_new_direction_indices=indices,accepted_new_direction_count=len(indices),current_projected_direction_coverage=f'{16+len(indices)}/20',
        remaining_unknown_columns=4-len(indices),accepted_columns=details,original_process_exit_observations=exits,
        original_closed_process_handles_checked=len(handles),whole_batch_owned_Job_empty_and_closed=True,
        completed_columns_original_inner_outer_Jobs_and_handles_closed=True,all_native_scientific_and_numeric_tolerances_unchanged=True,
        original_reference_native_quality_passed=147,native_quality_total=173,full_parameter_covectors_still28=True,
        complete_original20_projected_columns=complete,native_projected_matrix_shape=[173,len(reports)],
        original28_adjoint_checks_covered_by_admitted_columns=28*len(reports),
        all_original_direction_order_verified=[i for i,_,_ in reports],
        no_automatic_solve_or_training_after_full_coverage=True,
        actual_output_direction_columns_not_full_parameter_gradients=True,no_finite_step_or_quality_improvement_claim=True,
        actual_same_host_platform_cache_used_and_bound_per_completed_column=True,original_one_child_RSS_time_caps_not_relaxed=True,
        new_parameter_points=0,new_parameter_VJPs=0,new_updates=0,new_solves=0,automatic_later_batches=False,
        automatic_retries=0,training_authorized=False,sealed_holdout_authorized=False,paper_files_edited=False,
        next_step='CPU-only inspect the admitted complete projected response matrix and original smooth/nonsmooth atomic protection contracts; prepare a separately reviewable feasibility-analysis scope. Do not automatically solve, select coefficients/signs/weights/margins, run more GPU points or train. Complete direction collection is not a finite-step safety or quality certificate.')
    binding=p.save('actual_execution_result_20261018_v1.json',summary);target=binding['path']
    title='E393最后4个真实方向及完整保护复核完成' if complete else 'E393真实批次停止并复核已完成前缀'
    notice=(f'> **2026-10-18 {title}**：单次原900秒预算实际{actual["total_seconds"]:.2f}秒，验收新增{len(indices)}个原序方向；当前173指标的真实投影响应覆盖{16+len(indices)}/20，余{4-len(indices)}列未知，不填零、不自动扩批。'
        f'每个已验收方向四窗RK4/50、800场/网络，13原值精确、3生成前缀、28索引伴随/Decimal60与完整173/42区域/2773过渡能量/3060面部6120界/1440下限/7存在谓词及独立SO3复核通过；真实同机平台缓存逐列绑定、原平台函数保持，原单进程/内存/时间与数值/科学门限未放宽。完成列的原内外Job/句柄及整批Job关闭，{len(handles)}原句柄关闭/退出身份复核通过。'
        '这些是原起点上的方向响应，完整参数梯度仍28项，原生值保持147/173，不是有限修正质量改善或安全证明。无新点/回传/求解/更新/训练/holdout/论文修改；全部20方向齐备仍非173完整参数梯度、有限步质量或安全证书；下一仅CPU分析已存完整响应及准备可行性方案，不自动求解、选系数/取向/余量、新GPU点或训练。'
        f'见[真实执行与独立验收]({target})。')
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;text=path.read_text('utf8');p.require(title not in text,'Unique actual batch delivery')
        pos=0 if name=='PROGRESS.md' else text.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        add='\n'+local+'\n\n'
        if name.endswith('tasks.md'):add+=f'- [x] P1 完成E393一次最后4方向实际执行及独立资源/原生保护验收；新增{len(indices)}方向，覆盖{16+len(indices)}/20，不自动后续GPU或训练。\n\n'
        path.write_text(text[:pos]+add+text[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';text=path.read_text('utf8');p.require('| E-393 |' not in text,'Unique E393 actual batch row');pos=text.index('| E-392 |')
    row=(f'| E-393 | 最后4方向真实响应响应与完整CPU保护验收 | 原序方向16至19、每列原值/3前缀/28伴随与173/原子保护 | 新增{len(indices)}列，当前{16+len(indices)}/20；总{actual["total_seconds"]:.2f}秒，原资源关闭 | [真实批次与独立验收](../{target}) | 剩余{4-len(indices)}列未知，非完整参数梯度/有限步质量或安全证书 | 零新点/回传/求解/更新/训练，质量147/173；不自动后续批次 |\n')
    path.write_text(text[:pos]+row+text[pos:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        r=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr));p.require(r.returncode==0,'Workbench update/check completed')
    p.require('27 open / 380 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'Actual batch receipt delivered without broken links')
    p.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks'],'Only existing workbench warnings')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    receipt=p.save('actual_execution_post_delivery_checks_v1.json',dict(status='PASS_E393_ACTUAL_BATCH_EVIDENCE_DELIVERED_NO_MORE_GPU',
        actual_summary_binding=binding,finalizer_binding=p.snapshot(SOURCE)['binding'],workbench_commands=commands,
        operational_bindings=[p.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],
        frozen_sources_inputs_and_protected_manuscripts_unchanged=True,no_additional_GPU_or_solver_or_training_started=True))
    print(json.dumps(dict(status=summary['status'],binding=receipt,coverage=summary['current_projected_direction_coverage'],total_seconds=actual['total_seconds'])),flush=True)


if __name__=='__main__':main()
