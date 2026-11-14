"""Deliver a concrete third-five CPU preparation without creating GPU authority."""
from pathlib import Path
import ast,json,os,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import batch_e389_third_directions_v2 as b
p=b.p
SOURCE='assets/finalize_e390_import_cache_fix_v1.py'
PRIOR_NS='logs/e386_second_direction_batch_20261018_v2'


def main():
    p.common.framework_free();b.no_actual_case()
    protocol=p.load('batch_protocol_v1.json');plan=p.load('CPU_preflight_plan_v1.json')
    review=p.load('CPU_preflight_review_v1.json');outcome=p.load('CPU_preflight_outcome_v1.json')
    native=p.load('native_smoke_result_v1.json');startup=p.load('startup_acceptance_v1.json')
    p.require(review['status']=='PASS_E389_THIRD5_REAL_INPUT_CONTRACT_CPU_ONLY'
        and outcome['status']=='PASS_E389_CPU_CONTRACT_AND_ORIGINAL_RESOURCES_CLOSED'
        and native['status']=='PASS_REAL_CPU_NESTED_JOB_SHARED_QPC_AND_HARD_STOP'
        and startup['status']=='PASS_E389_THIRD5_BATCH_CPU_STARTUP_GPU_NOT_STARTED','Actual CPU preflight and native lifecycle completed')
    for r in (outcome,native):
        c=r['owned_cleanup'];p.require(not r['errors'] and c['job_empty'] and c['job_close']['closed']
            and c['popen_close']['physical_handle_closed'] and not c['failure_facts'],'Original CPU Job and handle closed')
    p.require(review['CPU_seconds']<120 and outcome['parent_seconds']<150 and review['CPU_peak_RSS_bytes']<2<<30
        and review['future_indexed_output_columns_observed']==0 and review['generalized_reader_reproduces_actual_index0']
        and review['all_selected_input_SHAs_names_norms_verified'] and review['all_original560_expectations_reviewed']
        and [r['index'] for r in review['selected_input_reviews']]==[11,12,13,14,15]
        and [r['index'] for r in review['accepted_previous_batch_indexed_reader_checks']]==[6,7,8,9,10]
        and [r['index'] for r in review['accepted_prior11_report_checks']]==list(range(11)), 'Real next-five inputs, prior eleven reports and five actual indexed captures, no fake new columns')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    for row in plan['inputs']:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Reviewed immutable inputs unchanged')
    prior=p.read(protocol['prior_batch_binding']['path']);old=p.read(PRIOR_NS+'/batch_protocol_v1.json')
    p.require(prior['status']=='PASS_E388_FIVE_REAL_DIRECTIONS_AND_FULL_PROTECTION_ADMITTED'
        and prior['current_projected_direction_coverage']=='11/20' and prior['remaining_unknown_columns']==9
        and p.snapshot(protocol['prior_batch_binding']['path'])['binding']==protocol['prior_batch_binding']
        and p.snapshot(prior['native_projected_matrix_binding']['path'])['binding']==prior['native_projected_matrix_binding'], 'Accepted eleven-column evidence unchanged')
    for row in old['sources']+old['protected']:p.verify(row)
    for key in ('batch_owner_seconds','column_total_cap_seconds','cleanup_and_receipt_reserve_seconds',
        'latest_new_column_start_owner_second','maximum_parallel_GPU_workers','maximum_owned_processes',
        'host_RSS_bytes','CUDA_allocated_bytes','CPU_RSS_bytes','subcase_output_bytes','batch_output_bytes',
        'minimum_free_GPU_MiB','minimum_free_host_bytes','minimum_free_disk_bytes','automatic_retries','automatic_following_batches'):
        p.require(protocol[key]==old[key],'Original resource/deadline/stop cap unchanged: '+key)
    original_stop=p.read('logs/e389_third_direction_batch_20261018/actual_stop_and_exit_review_v1.json')
    cold=p.read('logs/e390_import_resource_diagnosis_20261018/CPU_outcome_v1.json')
    warm=p.read('logs/e390_cached_import_validation_20261018/CPU_outcome_v1.json')
    p.require(original_stop['process_count']==2 and original_stop['RSS_bytes']<original_stop['RSS_limit_bytes']
        and original_stop['captured_new_columns']==0 and original_stop['original_closed_handles']==5
        and original_stop['all_three_original_Jobs_empty_and_closed'], 'Actual third-batch process-count stop and original resource closure')
    for result in (cold,warm):
        clean=result['owned_cleanup'];p.require(not result['errors'] and clean['job_empty'] and clean['job_close']['closed']
            and clean['popen_close']['physical_handle_closed'] and not clean['failure_facts'], 'Real cold and cached CPU import resources closed')
    cold_child=p.read(cold['child_result_binding']['path']);warm_child=p.read(warm['child_result_binding']['path'])
    p.require(cold['peak_process_count']==2 and warm['peak_process_count']==1 and not warm_child['subprocess_audit_events']
        and not cold_child['CUDA_initialized'] and not warm_child['CUDA_initialized']
        and warm_child['platform_cache']['original_platform_functions_preserved']
        and cold_child['torch_version']==warm_child['torch_version']=='2.1.0+cu121', 'Actual original Torch import: cold helper observed, fixed import has no subprocess under one-child guard')
    helpers=[r for r in cold['actual_members'] if r.get('name')=='cmd.exe']
    p.require(len(helpers)==1 and helpers[0]['cmdline'][1:]==['/c','ver']
        and helpers[0]['parent_pid']==cold_child['pid'], 'Original captured System32 version-query helper is a direct import-worker child')
    frames=[r for event in cold_child['subprocess_events'] for r in event['stack']]
    p.require(any(r['name']=='_load_global_deps' and r['file'].endswith('torch\\__init__.py') for r in frames)
        and any(r['name']=='_syscmd_ver' for r in frames), 'Actual installed-library stack links Torch import to Windows version query')
    pairs=[('assets/probe_e389_direction_v2.py','assets/probe_e389_direction_v1.py'),
        ('assets/audit_e389_direction_v2.py','assets/audit_e389_direction_v1.py'),
        ('assets/start_e389_direction_v2.py','assets/start_e389_direction_v1.py'),
        ('logs/run_e389_direction_pipeline_20261018_v2.py','logs/run_e389_direction_pipeline_20261018_v1.py'),
        ('assets/column_protection_e389_v2.py','assets/column_protection_e389_v1.py'),
        ('assets/batch_e389_third_directions_v2.py','assets/batch_e389_third_directions_v1.py')]
    def canonical(text):
        for new,old_path in pairs:text=text.replace(new,old_path).replace(Path(new).stem,Path(old_path).stem)
        return text.replace('logs/e389_third_direction_batch_20261018_v2','logs/e389_third_direction_batch_20261018')
    def function(text,name):return next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name)
    for new,old_path in pairs[2:5]:p.require(canonical((ROOT/new).read_text('utf8'))==(ROOT/old_path).read_text('utf8'), 'Protection formulas, start and inner coordinator unchanged except routing')
    new_text=canonical((ROOT/p.SOURCE).read_text('utf8'));old_text=(ROOT/pairs[0][1]).read_text('utf8')
    worker=function(new_text,'worker');prior_worker=function(old_text,'worker')
    index=next(i for i,n in enumerate(worker.body) if isinstance(n,ast.ImportFrom) and n.module=='assets.worker_platform_cache_e390_v1')
    p.require(isinstance(worker.body[index+1],ast.Expr) and isinstance(worker.body[index+2],ast.Assign)
        and isinstance(worker.body[index+3],ast.Expr), 'Exactly the bound cache-install block precedes original imports')
    del worker.body[index:index+4]
    p.require(ast.dump(worker)==ast.dump(prior_worker),'Original model worker math, RNG, streaming, capture and restoration unchanged after cache setup')
    run=function(new_text,'run');prior_run=function(old_text,'run')
    get_budget=lambda node:next(n for n in node.body if isinstance(n,ast.FunctionDef) and n.name=='budget')
    p.require(ast.dump(get_budget(run))==ast.dump(get_budget(prior_run)), 'Original one-child/RSS/time/STOP guard completely unchanged')
    tr=next(n for n in run.body if isinstance(n,ast.Try));idx=next(i for i,n in enumerate(tr.body) if isinstance(n,ast.ImportFrom) and n.module=='assets.worker_platform_cache_e390_v1')
    del tr.body[idx:idx+3]
    for node in ast.walk(run):
        if isinstance(node,ast.Call):node.keywords=[kw for kw in node.keywords if kw.arg!='platform_metadata_binding']
    p.require(ast.dump(run)==ast.dump(prior_run),'Original owned launch/cleanup unchanged except parent metadata query and request binding')
    review_new=function(canonical((ROOT/p.REVIEW).read_text('utf8')),'review');review_old=function((ROOT/pairs[1][1]).read_text('utf8'),'review')
    idx=next(i for i,n in enumerate(review_new.body) if isinstance(n,ast.ImportFrom) and n.module=='assets.worker_platform_cache_e390_v1')
    del review_new.body[idx:idx+4]
    p.require(ast.dump(review_new)==ast.dump(review_old),'Original independent numeric review unchanged after real cache installation')
    new_batch=canonical((ROOT/b.SOURCE).read_text('utf8'));old_batch=(ROOT/pairs[-1][1]).read_text('utf8')
    for name in ('run_batch','launch','make_clock','native_node','native_smoke'):
        p.require(ast.dump(function(new_batch,name))==ast.dump(function(old_batch,name)),'Independent batch/column deadlines and resource stop unchanged: '+name)
    cases=p.load('case_binding_index_v1.json')['cases'];views=[]
    p.require([r['index'] for r in cases]==[11,12,13,14,15]
        and startup['batch_protocol_binding']==p.snapshot(p.BATCH_NS+'/batch_protocol_v1.json')['binding']
        and startup['case_index_binding']==p.snapshot(p.BATCH_NS+'/case_binding_index_v1.json')['binding'],'Frozen third-batch startup bindings')
    original=p.read('logs/e380_one_direction_preparation_20261018_v3/protocol_v1.json')
    immutable=('temporary_anchor_hash','derived_encoder_hash','reference_sources','expected_raw_arrays','field_cap',
        'parameter_directions','owner_seconds','worker_seconds','watchdog_seconds','CPU_seconds','parameter_VJPs',
        'new_parameter_points','optimizer_updates','adjoint_abs_tolerance','adjoint_rel_tolerance')
    for row in cases:
        i=row['index'];cp=p.read(row['protocol_binding']['path'])
        p.require(row['protocol_binding']==p.snapshot(b.case_path(i,'protocol_v1.json'))['binding']
            and row['CPU_plan_binding']==p.snapshot(b.case_path(i,'CPU_review_plan_v1.json'))['binding']
            and all(cp[k]==original[k] for k in immutable)
            and cp['direction_index']==i and cp['direction_raw_norm']==protocol['selected_directions'][i-11]['raw_norm'],'Original anchor, indexed direction and frozen numeric tolerance')
        r=subprocess.run([p.BASE,'-I','-S','-B','-X','utf8',str(ROOT/p.START),'--ready'],cwd=ROOT,
            env=dict(os.environ,E389_DIRECTION_INDEX=str(i),CUDA_VISIBLE_DEVICES=''),capture_output=True,text=True,encoding='utf8',timeout=15)
        p.require(r.returncode==0,'Actual indexed CPU startup view: '+r.stderr);views.append(dict(index=i,returncode=r.returncode,stdout=r.stdout))
    previous_proposal=p.read(PRIOR_NS+'/prospective_second5_actual_batch_v1.json')
    proposal={k:v for k,v in previous_proposal.items() if k not in ('prior_actual_stop_binding','observation_patch_only_not_a_proven_root_cause_fix')}
    proposal.update(status='CONCRETE_THIRD5_GPU_BATCH_PROPOSAL_NOT_AUTHORIZATION',scope=b.SCOPE,
        batch_protocol_binding=p.snapshot(p.BATCH_NS+'/batch_protocol_v1.json')['binding'],
        startup_binding=p.snapshot(p.BATCH_NS+'/startup_acceptance_v1.json')['binding'],batch_source_binding=p.snapshot(b.SOURCE)['binding'],
        direction_indices=[11,12,13,14,15],current_projected_direction_coverage='11/20',coverage_only_if_all5_later_pass='16/20',
        prior_batch_binding=protocol['prior_batch_binding'],observed_previous_batch_seconds=prior['batch_total_seconds'],
        observed_previous_column_seconds=[r['whole_column_seconds'] for r in prior['accepted_columns']],
        previous_guard_root_cause_not_proven=True,original_resource_failure_observations_retained=True,
        GPU_started=False,next_actual_batch_needs_separate_human_acceptance=True,
        current_process_count_stop_CPU_mechanism_reproduced=True,
        cache_fix='Real same-host standard-library uname cache populated in supervised loading parent; exact snapshot bound to worker and CPU reviewer. No platform/Torch/NumPy functions replaced.',
        original_one_child_cap_retained=True,original_resource_or_time_caps_not_relaxed=True,
        prior_actual_stop_binding=p.snapshot('logs/e389_third_direction_batch_20261018/actual_stop_and_exit_review_v1.json')['binding'],
        fixed_real_CPU_import_binding=p.snapshot('logs/e390_cached_import_validation_20261018/CPU_outcome_v1.json')['binding'])
    proposed=p.save('prospective_third5_actual_batch_v1.json',proposal)
    summary=dict(status='PASS_E390_THIRD_BATCH_STOP_DIAGNOSED_AND_CPU_CACHE_FIX_PREPARED_NO_RETRY',
        prospective_batch_binding=proposed,prior_batch_binding=protocol['prior_batch_binding'],
        prior_actual_stop_binding=proposal['prior_actual_stop_binding'],
        actual_attempt_total_seconds=original_stop['total_seconds'],actual_stop_process_count=2,actual_stop_RSS_bytes=original_stop['RSS_bytes'],
        original_extra_PID_executable_not_captured=True,CPU_same_guard_trigger_mechanism_reproduced=True,
        cold_actual_CPU_import_binding=p.snapshot('logs/e390_import_resource_diagnosis_20261018/CPU_outcome_v1.json')['binding'],
        fixed_actual_CPU_import_binding=proposal['fixed_real_CPU_import_binding'],
        actual_Torch_and_platform_functions_preserved=True,original_one_worker_guard_not_relaxed=True,no_GPU_retry_started=True,
        CPU_preflight_binding=p.snapshot(p.BATCH_NS+'/CPU_preflight_review_v1.json')['binding'],
        CPU_outcome_binding=p.snapshot(p.BATCH_NS+'/CPU_preflight_outcome_v1.json')['binding'],
        native_smoke_binding=p.snapshot(p.BATCH_NS+'/native_smoke_result_v1.json')['binding'],
        startup_binding=p.snapshot(p.BATCH_NS+'/startup_acceptance_v1.json')['binding'],indexed_CPU_startup_views=views,
        CPU_seconds=review['CPU_seconds'],CPU_parent_seconds=outcome['parent_seconds'],CPU_peak_RSS_bytes=review['CPU_peak_RSS_bytes'],
        selected_directions=protocol['selected_directions'],selected_input_full_SHA_bytes=protocol['minimum_selected_direction_SHA_input_bytes'],
        previous11_protection_reports_rehashed=True,previous_batch5_captures_indexed_replayed=True,expected560_not_new_observations=True,
        collector_math_protection_formulas_and_resource_stops_unchanged=True,resource_guard_readings_and_three_worker_phases_retained=True,
        current_projected_direction_coverage='11/20',remaining_unknown_columns=9,full_parameter_covectors=28,
        reference_native_quality_passed=147,native_quality_total=173,last4_registered_only=True,
        new_GPU_calls=0,new_model_calls=0,new_network_JVPs=0,new_parameter_VJPs=0,new_parameter_points=0,new_solves=0,new_updates=0,
        automatic_retries=0,automatic_later_batches=False,training_authorized=False,sealed_holdout_authorized=False,paper_files_edited=False)
    binding=p.save('execution_summary_20261018_v1.json',summary);target=binding['path'];title='E390第三批真实进程数停止定位及CPU缓存修正准备完成'
    notice=(f'> **2026-10-18 {title}**：原第三批11至15实际{original_stop["total_seconds"]:.3f}秒停止，明确2进程>1而RSS301289472字节<8GiB；输入已核验、Torch导入未完成，无新方向捕获/CPU验收。5原句柄/3层Job退出关闭通过，仍11/20、9未知。旧额外PID映像未保存，不能追认其名字；纯CPU真实导入观测到worker直接子进程System32 cmd.exe /c ver及Torch._load_global_deps→platform.system→uname→win32_ver→_syscmd_ver真实调用栈，复现相同计数触发机制。'
        '修正在监督加载阶段取得同机真实Windows元数据，经摘要/原owner绑定和子进程native OS身份检查后填充stdlib原生uname缓存；不替换平台/NumPy/Torch函数或网络模块，原1worker/8GiB RSS/10GiB空闲显存/900整批240整列上限及原数值/科学门限保持。真实CPU冷导入2进程，修正后真实导入仅1进程且无subprocess事件，未初始化CUDA/模型，资源均关闭；原采集数学、随机流、恢复及独立保护公式AST一致。'
        f'新版本CPU{review["CPU_seconds"]:.3f}秒完成5图SHA/552命名范数、560预期、11报告及上一批5真实捕获索引重放；三层停止/资源关闭及5索引启动检查通过。本轮未自动GPU重试，质量仍147/173、完整参数梯度28项；无新点/求解/更新/训练/holdout/论文修改。下一可单独接受同一第三批最多15分钟真实采集及CPU复核，不自动末4或重试，全部通过才16/20。'
        f'见[实际停止、CPU复现与修正方案]({target})。')
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;text=path.read_text('utf8');p.require(title not in text,'Unique E389 notice');pos=0 if name=='PROGRESS.md' else text.index('\n')+1
        add='\n'+(notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice)+'\n\n'
        if name.endswith('tasks.md'):add+='- [x] P1 完成E390真实2进程停止/原资源关闭、真实Torch CPU冷导入复现及原单进程门下缓存修正验证；同批新版本CPU启动通过，未重跑GPU。\n\n'
        path.write_text(text[:pos]+add+text[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';text=path.read_text('utf8');p.require('| E-390 |' not in text,'Unique E390 row');pos=text.index('| E-389 |')
    row=(f'| E-390 | 第三批2进程停止与真实CPU缓存修正 | 原4.669秒计数停止，RSS未超；CPU真实cmd.exe /c ver调用栈 | 冷导入2进程、真实元数据缓存后1进程/无subprocess事件；未换函数，原门不放宽 | [实际停止及修正方案](../{target}) | 仍11/20、9未知；旧额外PID映像未保存，不追认身份；尚未GPU重跑 | CPU{review["CPU_seconds"]:.3f}秒及三层停止/5启动通过；无训练，质量147/173 |\n')
    path.write_text(text[:pos]+row+text[pos:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        r=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr));p.require(r.returncode==0,'Workbench update/check completed')
    p.require('27 open / 377 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'One CPU preparation task delivered, zero broken links')
    p.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks'],'Only existing workbench warnings')
    b.no_actual_case()
    for row in protocol['sources']+protocol['protected']+old['sources']:p.verify(row)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E390_ACTUAL_STOP_AND_REAL_CPU_CACHE_FIX_DELIVERED_NO_GPU_RETRY',
        summary_binding=binding,finalizer_binding=p.snapshot(SOURCE)['binding'],workbench_commands=commands,
        operational_bindings=[p.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],
        original_and_new_frozen_sources_and_protected_manuscripts_unchanged=True,no_GPU_authorization_or_actual_case_created=True))
    print(json.dumps(dict(status=summary['status'],binding=receipt,CPU_seconds=review['CPU_seconds'])),flush=True)


if __name__=='__main__':main()
