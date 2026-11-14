"""Deliver the actual stopped batch and CPU-only observation patch; no GPU retry."""
from pathlib import Path
import ast,copy,json,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import batch_e386_second_directions_v2 as b
p=b.p
SOURCE='assets/finalize_e387_resource_observation_v1.py'
OLD_NS='logs/e386_second_direction_batch_20261018'


def main():
    p.common.framework_free();b.no_actual_case()
    protocol=p.load('batch_protocol_v1.json');cpu=p.load('CPU_preflight_review_v1.json')
    outcome=p.load('CPU_preflight_outcome_v1.json');native=p.load('native_smoke_result_v1.json');ready=p.load('startup_acceptance_v1.json')
    stop_path=OLD_NS+'/actual_stop_and_exit_review_v1.json';stopped=p.read(stop_path)
    p.require(stopped['accepted_new_columns']==0 and stopped['current_coverage']=='6/20'
        and stopped['root_cause_not_proven'] and stopped['trigger_branch_unknown']
        and stopped['original_closed_handles']==5 and stopped['all_three_original_Jobs_empty_and_closed'], 'Original real attempt remains stopped, not a successful or diagnosed model run')
    for path in ('assets/batch_e386_second_directions_v1.py','assets/probe_e386_direction_v1.py'):
        old_protocol=p.read(OLD_NS+'/batch_protocol_v1.json');row=next(r for r in old_protocol['sources'] if r['binding']['path']==path);p.verify(row)
    p.require(cpu['status']=='PASS_E386_SECOND5_REAL_INPUT_CONTRACT_CPU_ONLY'
        and cpu['CPU_seconds']<120 and cpu['CPU_peak_RSS_bytes']<2<<30 and outcome['parent_seconds']<150
        and [r['index'] for r in cpu['selected_input_reviews']]==[6,7,8,9,10]
        and [r['index'] for r in cpu['accepted_first_batch_indexed_reader_checks']]==[1,2,3,4,5]
        and cpu['future_indexed_output_columns_observed']==0 and cpu['all_original560_expectations_reviewed'], 'Same real fixed inputs and original accepted captures reviewed on CPU only')
    p.require(ready['status']=='PASS_E386_SECOND5_BATCH_CPU_STARTUP_GPU_NOT_STARTED'
        and native['status']=='PASS_REAL_CPU_NESTED_JOB_SHARED_QPC_AND_HARD_STOP','Fresh CPU native lifecycle and startup passed')
    for r in (outcome,native):
        c=r['owned_cleanup'];p.require(not r['errors'] and c['job_empty'] and c['job_close']['closed']
            and c['popen_close']['physical_handle_closed'] and not c['failure_facts'],'Original CPU Jobs and handles closed')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    old_protocol=p.read(OLD_NS+'/batch_protocol_v1.json')
    for row in old_protocol['sources']+old_protocol['protected']:p.verify(row)
    for key in ('batch_owner_seconds','column_total_cap_seconds','cleanup_and_receipt_reserve_seconds',
        'latest_new_column_start_owner_second','minimum_free_GPU_MiB','minimum_free_host_bytes','minimum_free_disk_bytes',
        'host_RSS_bytes','CUDA_allocated_bytes','CPU_RSS_bytes','maximum_owned_processes','maximum_parallel_GPU_workers',
        'direction_indices','selected_directions','automatic_retries','automatic_following_batches'):
        p.require(protocol[key]==old_protocol[key],'No resource cap, direction, normalization or stop-budget change: '+key)
    def normalize(s):
        # Normalize this patch's routing only; frozen E250/E383 v2 math stays v2.
        for stem in ('probe_e386_direction','audit_e386_direction','start_e386_direction',
            'run_e386_direction_pipeline_20261018','column_protection_e386','batch_e386_second_directions'):
            s=s.replace(stem+'_v2',stem+'_v1')
        return s.replace('logs/e386_second_direction_batch_20261018_v2','logs/e386_second_direction_batch_20261018')
    def node(source,name):return next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
    newer=normalize((ROOT/'assets/probe_e386_direction_v2.py').read_text('utf8'));older=(ROOT/'assets/probe_e386_direction_v1.py').read_text('utf8')
    new_worker=copy.deepcopy(node(newer,'worker'));old_worker=node(older,'worker')
    phases={'worker_entry_before_input_hashes_v1.json','worker_inputs_verified_before_CUDA_v1.json','worker_imports_before_CUDA_checks_v1.json'}
    def phase_write(n):return isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='save' and isinstance(n.value.args[0],ast.Constant) and n.value.args[0].value in phases
    p.require(sum(phase_write(n) for n in new_worker.body)==3,'Exactly three new bounded phase observations')
    new_worker.body=[n for n in new_worker.body if not phase_write(n)]
    p.require(ast.dump(new_worker)==ast.dump(old_worker),'Actual worker math, original RNG/state and stream unchanged after removing observation writes')
    old_run=node(older,'run');new_run=node(newer,'run')
    old_run.body=[n for n in old_run.body if not isinstance(n,ast.FunctionDef) or n.name!='budget']
    new_run.body=[n for n in new_run.body if not isinstance(n,ast.FunctionDef) or n.name!='budget']
    p.require(ast.dump(old_run)==ast.dump(new_run),'Actual launch and cleanup code unchanged apart from guarded observations')
    guard_source=(ROOT/'assets/probe_e386_direction_v2.py').read_text('utf8')
    p.require("if not (len(members)<=1 and rss<protocol['host_rss_bytes']):" in guard_source
        and 'members=members,process_count=len(members),RSS_bytes=rss' in guard_source
        and "RSS_limit_failed=rss>=protocol['host_rss_bytes']" in guard_source,'Same one-child/original RSS limit; exact failing snapshot saved without re-query')
    old_batch=(ROOT/'assets/batch_e386_second_directions_v1.py').read_text('utf8');new_batch=normalize((ROOT/b.SOURCE).read_text('utf8'))
    for name in ('run_batch','launch','make_clock','native_node','native_smoke'):
        p.require(ast.dump(node(old_batch,name))==ast.dump(node(new_batch,name)),'Unchanged independent time/resource/STOP implementation: '+name)
    for stem in ('column_protection_e386','audit_e386_direction','start_e386_direction'):
        p.require(normalize((ROOT/('assets/'+stem+'_v2.py')).read_text('utf8'))==(ROOT/('assets/'+stem+'_v1.py')).read_text('utf8'),'Numerical protection/reviewer source unchanged except routing')
    views=[]
    for i in (6,7,8,9,10):
        r=subprocess.run([p.BASE,'-I','-S','-B','-X','utf8',str(ROOT/p.START),'--ready'],cwd=ROOT,
            env=dict(__import__('os').environ,E386_DIRECTION_INDEX=str(i),CUDA_VISIBLE_DEVICES=''),capture_output=True,text=True,encoding='utf8',timeout=15)
        p.require(r.returncode==0,'Fresh indexed CPU-only startup view: '+r.stderr);views.append(dict(index=i,returncode=r.returncode,stdout=r.stdout))
    old_proposal=p.read(OLD_NS+'/prospective_second5_actual_batch_v1.json')
    proposal=dict(old_proposal,batch_protocol_binding=p.snapshot(p.BATCH_NS+'/batch_protocol_v1.json')['binding'],
        batch_source_binding=p.snapshot(b.SOURCE)['binding'],startup_binding=p.snapshot(p.BATCH_NS+'/startup_acceptance_v1.json')['binding'],
        prior_actual_stop_binding=p.snapshot(stop_path)['binding'],observation_patch_only_not_a_proven_root_cause_fix=True,
        next_actual_batch_needs_separate_human_acceptance=True,GPU_started=False)
    proposed=p.save('prospective_second5_actual_batch_v1.json',proposal)
    summary=dict(status='PASS_E387_ACTUAL_STOP_REVIEW_AND_CPU_OBSERVATION_PATCH_READY_NO_RETRY',
        prior_actual_stop_binding=p.snapshot(stop_path)['binding'],actual_attempt_total_seconds=stopped['total_actual_seconds'],
        actual_attempt_accepted_new_columns=0,actual_trigger_count_or_RSS_unknown=True,root_cause_not_proven=True,
        actual_worker_phase_not_observed=True,no_claim_actual_CUDA_or_model_calls_were_zero=True,
        original_actual_five_handles_and_three_Jobs_closed=True,
        CPU_preflight_binding=p.snapshot(p.BATCH_NS+'/CPU_preflight_review_v1.json')['binding'],
        CPU_outcome_binding=p.snapshot(p.BATCH_NS+'/CPU_preflight_outcome_v1.json')['binding'],
        native_smoke_binding=p.snapshot(p.BATCH_NS+'/native_smoke_result_v1.json')['binding'],
        startup_binding=p.snapshot(p.BATCH_NS+'/startup_acceptance_v1.json')['binding'],indexed_CPU_startup_views=views,
        CPU_seconds=cpu['CPU_seconds'],CPU_peak_RSS_bytes=cpu['CPU_peak_RSS_bytes'],
        prepared_direction_indices=[6,7,8,9,10],prospective_batch_binding=proposed,
        observation_patch_changes=['Save exact failed process-count/RSS snapshot before the unchanged guard stops.','Save three worker startup phases before inputs, after input hashes and after imports.'],
        actual_collector_math_and_protection_and_stops_unchanged=True,numerical_or_resource_or_scientific_thresholds_relaxed=False,
        current_projected_direction_coverage='6/20',remaining_unknown_columns=14,full_parameter_covectors=28,
        original_reference_quality_passed=147,quality_total=173,new_parameter_points=0,new_updates=0,new_solves=0,
        actual_GPU_retry_started=False,new_CPU_preparation_GPU_calls=0,automatic_retries=0,automatic_later_batches=False,
        training_authorized=False,paper_files_edited=False)
    binding=p.save('execution_summary_20261018_v1.json',summary);target=binding['path']
    title='E387第二批真实资源守卫停止及CPU观测补齐完成'
    notice=(f'> **2026-10-18 {title}**：用户接受的第二批原索引6至10实际在{stopped["total_actual_seconds"]:.3f}秒停止，首列GPU监督器2.906秒触发原“子进程数量或RSS”合并守卫；实际GPU库存10678MiB通过10240MiB原门，无新方向捕获/CPU验收，覆盖仍6/20、14未知。旧案没有当时成员数/RSS/worker阶段读数，无法区分触发分支或证明根因，不称显存OOM、不声称模型/CUDA调用为零。5个原进程句柄及3层原Job关闭、退出身份核验通过。'
        f'仅CPU新版本保留原方向/归一化、900秒整批/240秒整列/10GiB空闲/8GiB RSS/1子进程及原数值与科学门限，失败前保存同一次成员/RSS读数与分别超限标志，增加3个worker启动阶段记录；AST剥离观测后采集数学/随机流/恢复与原验收公式和独立停止实现一致，未证实际异常根因已修复。CPU{cpu["CPU_seconds"]:.3f}秒重新检查5真实输入、560预期与首批5份真实索引捕获，原CPU资源关闭、三层原生停止和5索引启动检查通过。'
        '原停止案/源码/授权均保留；原方案明确不自动重试，本轮未再启动GPU。新版本如获单独接受，仍仅一次第二批最多15分钟并含CPU/清理，不扩批、不训练。质量147/173及28完整参数梯度保持，论文未改。'
        f'见[实际停止、退出核验与新方案]( {target})。').replace(']( ','](')
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;text=path.read_text('utf8');p.require(title not in text,'Unique actual-stop delivery')
        pos=0 if name=='PROGRESS.md' else text.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        add='\n'+local+'\n\n'
        if name.endswith('tasks.md'):add+='- [x] P1 完成E387第二批真实资源停止/5原句柄3层Job退出复核与CPU失败读数/启动阶段观测补齐；根因未知，未自动重跑GPU。\n\n'
        path.write_text(text[:pos]+add+text[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';text=path.read_text('utf8');p.require('| E-387 |' not in text,'Unique E387 row');pos=text.index('| E-386 |')
    row=(f'| E-387 | 第二批实际资源停止与CPU观测补齐 | 原合并进程/RSS守卫；旧无分项读数，不证根因 | 实际4.637秒停止、5句柄/3层Job关闭；无新列，仍6/20；新观测CPU/三层停止/5启动通过 | [实际停止与CPU新方案](../{target}) | 显存原门通过；不称GPU OOM或已修复根因，不放宽门限 | CPU{cpu["CPU_seconds"]:.3f}秒；未自动GPU重试/新点/求解/训练，质量147/173 |\n')
    path.write_text(text[:pos]+row+text[pos:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        r=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr));p.require(r.returncode==0,'Workbench update/check')
    p.require('27 open / 374 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'Actual-stop and CPU observation task delivered')
    p.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks'],'Only existing workbench warnings')
    for row in protocol['sources']+protocol['protected']+old_protocol['sources']:p.verify(row)
    b.no_actual_case()
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E387_STOP_AND_CPU_OBSERVATIONS_DELIVERED_NO_GPU_RETRY',
        summary_binding=binding,finalizer_binding=p.snapshot(SOURCE)['binding'],workbench_commands=commands,
        operational_bindings=[p.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],
        original_actual_stop_and_sources_preserved=True,new_GPU_authorization_or_retry_not_created=True,protected_manuscripts_unchanged=True))
    print(json.dumps(dict(status=summary['status'],binding=receipt,actual_attempt_seconds=stopped['total_actual_seconds'],CPU_seconds=cpu['CPU_seconds'])),flush=True)


if __name__=='__main__':main()
