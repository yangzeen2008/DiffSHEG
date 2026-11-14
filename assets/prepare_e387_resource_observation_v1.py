"""Preserve the actual E386 stop; prepare observations only, never retry the GPU."""
from pathlib import Path
import ast,json,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import batch_e386_second_directions_v1 as old
p=old.p
SOURCE='assets/prepare_e387_resource_observation_v1.py'


def main():
    p.common.framework_free();protocol=p.load('batch_protocol_v1.json');batch=p.load('batch_coordinator_result_v1.json');root=p.load('root_batch_outcome_v1.json')
    case=lambda n:p.read(old.case_path(6,n))
    outcome=case('actual_outcome_v1.json');coord=case('coordinator_result_v1.json');cr=case('root_coordinator_outcome_v1.json')
    p.require(batch['status']=='E386_BATCH_STOP_NO_AUTOMATIC_RETRY' and not batch['completed_columns']
        and outcome['errors']==[dict(message='Actual child RSS/process cap',type='RuntimeError')], 'Original actual combined resource-guard stop')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    handles=[root['original_handle_close'],batch['outer_owned_cleanup']['popen_close'],cr['original_coordinator_handle_close'],
        outcome['owned_cleanup']['popen_close']]+[r['result'] for r in coord['coordinator_owned_handle_closures']]
    exits=[]
    for h in handles:
        p.require(h['physical_handle_closed'] and h['primary_failure'] is None and not h['secondary_failures'],'Original actual process handle closed')
        o=h['original_process'];exits.append(not_live(dict(pid=o['pid'],native_birth_100ns=o['native_create_time_100ns'])))
    for c in (batch['outer_owned_cleanup'],coord['outer_owned_cleanup'],outcome['owned_cleanup']):
        p.require(c['job_empty'] and c['job_close']['closed'] and not c['failure_facts'] and not c.get('ledger_failure_facts',[]),'All three original owned Jobs empty/closed')
    p.require(not (p.OUT/'direction_06/worker_result_v1.json').exists() and not (p.OUT/'direction_06/direction_capture_v1.json').exists()
        and coord['CPU_returncode'] is None,'No completed direction capture or actual CPU admission')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    stop=p.save('actual_stop_and_exit_review_v1.json',dict(status='PASS_E386_ACTUAL_RESOURCE_STOP_ORIGINAL_EXIT_AND_CLOSURE_REVIEW',
        batch_binding=p.snapshot(p.BATCH_NS+'/batch_coordinator_result_v1.json')['binding'],
        actual_GPU_parent_binding=p.snapshot(old.case_path(6,'actual_outcome_v1.json'))['binding'],
        resource_inventory_binding=p.snapshot(old.case_path(6,'resource_inventory_before_worker_v1.json'))['binding'],
        total_actual_seconds=batch['total_seconds'],first_direction_index=6,accepted_new_columns=0,current_coverage='6/20',
        combined_guard_message='Actual child RSS/process cap',actual_process_count_and_RSS_not_recorded=True,
        trigger_branch_unknown=True,root_cause_not_proven=True,not_an_observed_CUDA_OOM=True,
        worker_execution_phase_not_observed=True,no_claim_of_zero_actual_CUDA_or_model_calls=True,
        original_process_exit_observations=exits,original_closed_handles=len(handles),all_three_original_Jobs_empty_and_closed=True,
        actual_capture_not_produced=True,CPU_actual_review_not_started=True,automatic_retry_not_started=True))
    paths=['assets/probe_e386_direction_v1.py','assets/audit_e386_direction_v1.py','assets/start_e386_direction_v1.py',
        'logs/run_e386_direction_pipeline_20261018_v1.py','assets/column_protection_e386_v1.py','assets/batch_e386_second_directions_v1.py']
    pairs=[]
    for source in paths:
        target=source.replace('_v1.py','_v2.py');text=(ROOT/source).read_text('utf8')
        for path in paths:text=text.replace(path,path.replace('_v1.py','_v2.py')).replace(Path(path).stem,Path(path).stem.replace('_v1','_v2'))
        text=text.replace("BATCH_NS='logs/e386_second_direction_batch_20261018'","BATCH_NS='logs/e386_second_direction_batch_20261018_v2'")
        if source.startswith('assets/probe_'):
            original="            members=job.members();require(len(members)<=1 and sum(x['rss_bytes'] for x in members.values())<protocol['host_rss_bytes'],'Actual child RSS/process cap')"
            replacement="""            members=job.members();rss=sum(x['rss_bytes'] for x in members.values())
            if not (len(members)<=1 and rss<protocol['host_rss_bytes']):
                save('actual_child_resource_guard_stop_facts_v1.json',dict(members=members,process_count=len(members),RSS_bytes=rss,
                    maximum_processes=1,RSS_limit_bytes=protocol['host_rss_bytes'],worker_pid=None if proc is None else proc.pid,
                    process_count_limit_failed=len(members)>1,RSS_limit_failed=rss>=protocol['host_rss_bytes'],sample=clock.sample(),
                    guard_thresholds_unchanged=True,automatic_retries=0))
                require(False,'Actual child RSS/process cap: '+json.dumps(dict(process_count=len(members),RSS_bytes=rss)))"""
            p.require(original in text,'Exact original combined guard retained under additional observations');text=text.replace(original,replacement)
            text=text.replace("    for row in protocol['sources']+protocol['protected']:verify(row,budget)\n    # Full SHA", "    save('worker_entry_before_input_hashes_v1.json',dict(worker_pid=os.getpid(),native_birth_100ns=common.native_birth()[0],sample=clock.sample(),CUDA_not_imported=True,model_calls=0))\n    for row in protocol['sources']+protocol['protected']:verify(row,budget)\n    # Full SHA")
            text=text.replace("    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np", "    save('worker_inputs_verified_before_CUDA_v1.json',dict(worker_pid=os.getpid(),sample=clock.sample(),CUDA_not_imported=True,model_calls=0))\n    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np")
            text=text.replace("    torch=real_torch\n    require(","    torch=real_torch\n    save('worker_imports_before_CUDA_checks_v1.json',dict(worker_pid=os.getpid(),sample=clock.sample(),CUDA_initialized=torch.cuda.is_initialized(),model_calls=0))\n    require(")
        if source.startswith('assets/batch_'):
            text=text.replace("'assets/prepare_e386_second_direction_sources_v1.py'","'assets/prepare_e386_second_direction_sources_v1.py',SOURCE.replace('batch_e386_second_directions_v2.py','prepare_e387_resource_observation_v1.py')")
            text=text.replace("'prior_batch_result':prior_path,", "'prior_batch_result':prior_path,\n        'prior_actual_resource_stop':'"+stop['path']+"',")
            text=text.replace("    need=p.read(need_path);", "    stopped=p.read('"+stop['path']+"');p.require(stopped['root_cause_not_proven'] and stopped['all_three_original_Jobs_empty_and_closed'],'Original stop remains stopped, no guessed root cause')\n    need=p.read(need_path);")
        ast.parse(text)
        with (ROOT/target).open('x',encoding='utf8',newline='\n') as f:f.write(text)
        pairs.append(dict(original=source,fresh=target))
    print(json.dumps(dict(status='E387_CPU_OBSERVATION_PATCH_ONLY_NO_GPU_RETRY',original_stop_binding=stop,fresh_sources=pairs)))


if __name__=='__main__':main()
