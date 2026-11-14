"""Preserve the accepted E380 pre-worker stop; deliver CPU-only diagnostic fixes."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e380_one_direction_v3 as p
from assets import probe_e380_one_direction_v2 as old
SOURCE='assets/finalize_e381_preworker_resource_fix_v1.py'


def closed(outcome):
    clean=outcome['owned_cleanup']
    return (not outcome['errors'] and clean['job_empty'] and clean['job_close']['closed']
        and clean['popen_close']['physical_handle_closed'] and not clean['failure_facts'])


def main():
    p.common.framework_free();protocol=p.load('protocol_v1.json');p.check(protocol)
    original_protocol=old.load('protocol_v1.json');original=old.load('actual_outcome_v1.json')
    coordinator=old.load('coordinator_result_v1.json');root=old.load('root_coordinator_outcome_v1.json')
    exit_review=old.load('post_stop_physical_inventory_and_exit_review_v1.json')
    p.require(original['status']=='E380_ONE_DIRECTION_STOP_NO_RETRY'
        and original['errors'][0]['message']=='Fresh exact original GPU with10GiB free'
        and coordinator['status']=='E380_DIRECTION_PIPELINE_STOP_NO_RETRY'
        and coordinator['GPU_parent_returncode']==1 and coordinator['CPU_returncode'] is None
        and coordinator['total_seconds']<600 and not coordinator['real_direction_admitted_only_for_this_single_case'],
        'Original accepted attempt stopped, no actual JVP or CPU model-output acceptance')
    p.require(exit_review['status']=='PASS_ORIGINAL_PRE_MODEL_STOP_AND_OUTER_RESOURCE_EXIT_REVIEW'
        and exit_review['inner_job_creation_not_reached'] and exit_review['actual_worker_creation_not_reached']
        and exit_review['outer_job_empty_and_closed'] and exit_review['all_created_parent_and_coordinator_handles_closed']
        and exit_review['actual_model_calls']==exit_review['actual_JVPs']==0,
        'Actual pre-worker source flow, original Job and native parent/coordinator exits independently reviewed')
    for name in ('run_consumed_v1.json','request_v1.json','stdout.txt','stderr.txt','direction_primal_and_tangent_v1.npz','worker_result_v1.json','author_review_v1.json'):
        p.require(not (old.OUT/name).exists(),'No actual worker launch, capture or fabricated observations')
    for row in original_protocol['sources']+original_protocol['protected']:p.verify(row)
    initial=exit_review['earliest_post_stop_tool_snapshot_free_MiB']
    fields=[v.strip() for v in exit_review['inventory_stdout'].strip().split(',')]
    p.require(fields[:2]==[p.UUID,p.GPU_NAME] and len(fields)==5 and int(fields[4])<10240 and initial<10240,
        'Two post-stop memory snapshots below unchanged floor; original attempt exact inventory was not recorded')
    outcome=old.save('actual_execution_result_20261018_v1.json',dict(
        status='E380_STOPPED_AT_PRE_WORKER_RESOURCE_GUARD_NO_ACTUAL_JVP',
        authorization_binding=p.snapshot(old.NS+'/user_authorization_v1.json')['binding'],
        coordinator_binding=p.snapshot(old.NS+'/coordinator_result_v1.json')['binding'],
        GPU_parent_outcome_binding=p.snapshot(old.NS+'/actual_outcome_v1.json')['binding'],
        root_outcome_binding=p.snapshot(old.NS+'/root_coordinator_outcome_v1.json')['binding'],
        exit_and_inventory_review_binding=p.snapshot(old.NS+'/post_stop_physical_inventory_and_exit_review_v1.json')['binding'],
        original_case_seconds=coordinator['total_seconds'],root_seconds=root['root_elapsed_seconds'],
        primary_guard='Exact original GPU identity/name with at least10240MiB free',
        original_attempt_exact_memory_inventory_unavailable=True,post_stop_free_MiB=[initial,int(fields[4])],
        post_stop_observations_are_not_original_attempt_telemetry=True,
        inner_job_and_worker_not_created=True,all_created_parent_and_coordinator_resources_closed=True,
        CleanupIncomplete_is_secondary_false_positive_for_uncreated_inner_resources=True,
        original_failed_receipts_preserved=True,actual_model_calls=0,actual_network_fields=0,actual_JVPs=0,
        actual_new_outputs=0,new_parameter_points=0,new_updates=0,new_solves=0,automatic_retries=0,
        real_complete_model_JVP_support_still_unverified=True,quality='LOCAL_REGRESSION_STOP',training_authorized=False))
    prepared=p.load('prepared_review_v1.json');preflight=p.load('real_input_CPU_preflight_v1.json')
    native=p.load('native_smoke_result_v1.json');ready=p.load('startup_acceptance_v1.json')
    p.require(prepared['status']=='PASS_E380_EXECUTOR_REAL_INPUTS_PREPARED_GPU_NOT_STARTED' and closed(prepared)
        and native['status']=='PASS_REAL_CPU_NESTED_JOB_SHARED_QPC_AND_HARD_STOP' and closed(native)
        and ready['status']=='PASS_E380_ONE_DIRECTION_STARTUP_GPU_NOT_STARTED'
        and preflight['status']=='PASS_E380_REAL_INPUT_CPU_STARTUP_PREFLIGHT_ONLY'
        and preflight['prior_pre_worker_actual_stop_and_all_created_resource_closure_verified']
        and preflight['resource_observation_and_uncreated_cleanup_fixes_AST_reviewed_only']
        and preflight['CPU_seconds']<60 and prepared['CPU_parent_seconds']<80 and preflight['CPU_peak_RSS_bytes']<2<<30,
        'Repaired source control flow and complete immutable inputs passed bounded CPU checks; no real model re-execution')
    for key in ('temporary_anchor_hash','direction_index','direction_raw_norm','direction_named_digest','owner_seconds',
        'worker_seconds','watchdog_seconds','CPU_seconds','host_rss_bytes','cuda_allocated_bytes','field_cap',
        'adjoint_abs_tolerance','adjoint_rel_tolerance','scientific_tolerance'):
        p.require(protocol[key]==original_protocol[key],'No memory/budget/direction/scientific or numerical tolerance relaxation')
    for row in protocol['materials']:
        p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'CPU full-SHA-reviewed original input identity unchanged')
        if row['binding']['bytes']<4<<20:p.verify(p.clean_row(row))
    p.require(not any((p.OUT/n).exists() for n in ('user_authorization_v1.json','pipeline_deadline_v1.json',
        'run_consumed_v1.json','request_v1.json','resource_inventory_before_worker_v1.json',
        'direction_primal_and_tangent_v1.npz','worker_result_v1.json','author_review_v1.json')),
        'New CPU repair prepared only; consumed old authorization never copied and no automatic actual retry')
    proposal=p.save('prospective_single_actual_case_v1.json',dict(
        status='CPU_REPAIRED_CASE_READY_BUT_NOT_AUTHORIZED_OR_EXECUTED',scope=p.SCOPE,
        protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],startup_acceptance_binding=p.snapshot(p.NS+'/startup_acceptance_v1.json')['binding'],
        CPU_plan_binding=p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding'],orchestrator_binding=p.snapshot(p.COORD)['binding'],
        original_stopped_attempt_binding=outcome,
        actual_device_UUID=p.UUID,actual_device_name=p.GPU_NAME,local_device_only_no_remote_server=True,
        required_free_GPU_MiB=10240,required_free_host_bytes=16<<30,required_free_disk_bytes=2<<30,
        proposed_total_seconds=600,worker_phase_stop_at_owner_second=480,independent_GPU_stop_at_owner_second=500,
        CPU_phase_maximum_seconds=80,all_CPU_work_stops_by_owner_second=580,cleanup_inside_original600=True,
        direction_index=0,direction_metric=protocol['direction_metric'],direction_raw_norm=protocol['direction_raw_norm'],
        anchor_hash=protocol['temporary_anchor_hash'],parameter_directions=1,network_field_calls=800,
        exact_saved_primal_arrays_required=13,generated_history_tangent_boundaries_required=3,existing_native_adjoint_checks_required=28,
        numerical_adjoint_tolerance=protocol['adjoint_tolerance_rule'],scientific_caps_unchanged=True,
        CUDA_allocator_allocated_cap_bytes=10<<30,host_RSS_cap_bytes=8<<30,CPU_RSS_cap_bytes=2<<30,output_bytes_cap=32<<20,
        raw_inventory_saved_before_unchanged_guard=True,uncreated_inner_resources_not_reported_as_leaks=True,
        all_actual_created_resources_still_require_original_cleanup=True,
        human_action_before_new_case='Release enough local display/application GPU memory to satisfy the existing10240MiB free guard. A new separately accepted one-case execution is required; previous attempt has ended.',
        real_JVP_support_runtime_and_memory_still_unmeasured=True,no_gpu_memory_threshold_reduction=True,
        no_automatic_retry_or20_direction_batch=True,no_new_candidate_or_solve=True,training_authorized=False))
    summary=dict(status='PASS_E381_CPU_RESOURCE_DIAGNOSTIC_FIX_PREPARED_ORIGINAL_GPU_ATTEMPT_STOPPED',
        original_actual_attempt_binding=outcome,original_resources_closed=True,original_actual_model_calls=0,original_actual_JVPs=0,
        original_case_seconds=coordinator['total_seconds'],original_attempt_exact_memory_inventory_unavailable=True,
        post_stop_free_MiB=[initial,int(fields[4])],required_free_MiB=10240,inventory_is_post_stop_snapshot=True,
        repaired_protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],repaired_startup_binding=p.snapshot(p.NS+'/startup_acceptance_v1.json')['binding'],
        repaired_CPU_preflight_binding=p.snapshot(p.NS+'/real_input_CPU_preflight_v1.json')['binding'],
        repaired_native_stop_binding=p.snapshot(p.NS+'/native_smoke_result_v1.json')['binding'],
        CPU_seconds=preflight['CPU_seconds'],CPU_peak_RSS_bytes=preflight['CPU_peak_RSS_bytes'],
        fixes=dict(actual_resource_inventory_durable_before_guard=True,uncreated_resource_cleanup_false_positive_gated=True),
        real_fixed_resource_failure_branch_not_reexecuted=True,fix_validation='AST control-flow review plus actual stopped receipts; full immutable inputs and native Job/QPC hard-stop CPU checks. No fake model/capture or GPU rerun.',
        full_named_direction_and_anchor_maps_SHA_verified=True,archived_normals_SHA_verified=20,independent_expected_adjoint_entries=560,
        no_resource_or_scientific_caps_relaxed=True,actual_cost_still_unknown=True,
        prospective_new_single_case_binding=proposal,new_case_authorization_issued=False,actual_GPU_retry_count=0,
        actual_new_model_JVP_or_outputs=0,new_solves=0,new_parameter_points=0,new_updates=0,
        original_reference_quality_passed=147,rejected_candidate_quality_passed=146,quality_total=173,
        quality='LOCAL_REGRESSION_STOP',training_authorized=False,paper_files_edited=False)
    b=p.save('execution_summary_20261018_v1.json',summary);target=b['path']
    notice=(f'> **2026-10-18 E380真实单方向尝试在资源预检停止，E381仅CPU记录/清理误报修复完成**：用户接受最多600秒后实际协调器运行{coordinator["total_seconds"]:.3f}秒，在GPU身份/10GiB空闲门未通过时停止；原尝试未保存具体库存，停后两次快照空闲10133/9659MiB（非当时精确遥测，均低于10240MiB）。内层Job/worker尚未创建，模型/场/JVP/新输出均0；外层Job为空且关闭、父协调器原句柄及PID退出复核通过。'
        '旧CleanupIncomplete为未创建资源的次生误报，原失败记录保留。v3仅CPU修复：先持久保存实际库存再检查原10GiB门；仅对已创建/尝试构建的内层资源要求清理证据，不把未创建资源写成泄漏；其余原资源关闭要求保留。'
        f'CPU{preflight["CPU_seconds"]:.3f}秒，完整方向/起点SHA与552命名范数、20输出导数/560预期Decimal60复核及原QPC嵌套硬停/句柄关闭通过；修复失败分支仅AST和原真实记录审查，未重跑GPU或伪造模型输出。'
        '原10GiB/8GiB/2GiB及600/480/500/80/580预算、原方向/锚点/28伴随数值容差和173/42/1440/上界均不放宽。修正版无新GPU授权、无自动重试/20批次/求解/训练/论文修改；下一需先释放本机应用显存使空闲≥10GiB，再另行接受新的同范围单次实测，远端服务器不需要。'
        f'见[真实停止与CPU修复证据]({target})。')
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;text=path.read_text('utf8');p.require('E381仅CPU记录/清理误报修复完成' not in text,'Unique resource-fix delivery')
        pos=0 if name=='PROGRESS.md' else text.index('\n')+1
        local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        add='\n'+local+'\n\n'
        if name.endswith('tasks.md'):add+='- [x] P1 完成E381原GPU预检停止/退出证据、库存落盘及未创建资源清理误报CPU修复与实输入/停止复核；GPU单方向尚未执行成功，无自动重试。\n\n'
        path.write_text(text[:pos]+add+text[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';text=path.read_text('utf8');p.require('| E-381 |' not in text,'Unique resource-fix row');pos=text.index('| E-380 |')
    row=(f'| E-381 | 原E380 GPU预检停止与仅CPU记录/清理误报修复 | 10GiB空闲门保持；原尝试0.360秒、模型/JVP0 | 停后10133/9659MiB；原父/协调器退出和Job关闭；v3输入SHA/560预期/原生硬停CPU通过，未重启 | [停止与CPU修复](../{target}) | 实际JVP支持/成本未测；先释放本机显存再另行接受新600秒单例 | CPU{preflight["CPU_seconds"]:.3f}秒；不降门槛/不自动重试/无训练或论文修改 |\n')
    text=text[:pos]+row+text[pos:]
    # Preserve the old preparation row, but make its formerly pending execution state current.
    lines=text.splitlines()
    for i,line in enumerate(lines):
        if line.startswith('| E-380 |'):
            lines[i]=line.replace('待单独接受最多600秒/800场；实际算子/显存/耗时未证，首次CPU合并守卫停止根因未知',
                '已接受后在GPU10GiB空闲预检停止；实际模型/JVP0，见E381；首次CPU合并守卫停止根因仍未知')
    path.write_text('\n'.join(lines)+'\n','utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr));p.require(result.returncode==0,'Workbench update/check completed')
    p.require('27 open / 368 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'Only CPU resource diagnostic repair marked done, no broken links')
    p.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks'],'Only existing workbench warnings')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E381_CPU_RESOURCE_FIX_DELIVERED_NO_ACTUAL_RETRY',
        summary_binding=b,finalizer_binding=p.snapshot(SOURCE)['binding'],workbench_commands=commands,
        operational_bindings=[p.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],
        original_created_resources_closed=True,repaired_CPU_resources_closed=True,protected_files_unchanged=True,
        actual_new_GPU_case_not_authorized_or_started=True,actual_GPU_retry_count=0,training_authorized=False,paper_files_edited=False))
    print(json.dumps(dict(status=summary['status'],binding=receipt,CPU_seconds=preflight['CPU_seconds'])),flush=True)


if __name__=='__main__':main()
