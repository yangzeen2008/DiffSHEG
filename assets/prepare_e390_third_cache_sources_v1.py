"""Preserve the actual third-batch stop and prepare same-host cache initialization."""
from pathlib import Path
import ast,json,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import batch_e389_third_directions_v1 as old
p=old.p
SOURCE='assets/prepare_e390_third_cache_sources_v1.py'


def main():
    p.common.framework_free();batch=p.load('batch_coordinator_result_v1.json');root=p.load('root_batch_outcome_v1.json')
    case=lambda n:p.read(old.case_path(11,n))
    gpu=case('actual_outcome_v1.json');coord=case('coordinator_result_v1.json');cr=case('root_coordinator_outcome_v1.json');guard=case('actual_child_resource_guard_stop_facts_v1.json')
    p.require(not batch['completed_columns'] and guard['process_count']==2 and guard['process_count_limit_failed']
        and not guard['RSS_limit_failed'] and guard['RSS_bytes']<guard['RSS_limit_bytes'],'Actual process-count-only stop, not RSS or CUDA OOM')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    handles=[root['original_handle_close'],batch['outer_owned_cleanup']['popen_close'],cr['original_coordinator_handle_close'],gpu['owned_cleanup']['popen_close']]+[r['result'] for r in coord['coordinator_owned_handle_closures']]
    exits=[]
    for h in handles:
        p.require(h['physical_handle_closed'] and h['primary_failure'] is None and not h['secondary_failures'],'Original actual process handle closed')
        o=h['original_process'];exits.append(not_live(dict(pid=o['pid'],native_birth_100ns=o['native_create_time_100ns'])))
    for c in (batch['outer_owned_cleanup'],coord['outer_owned_cleanup'],gpu['owned_cleanup']):p.require(c['job_empty'] and c['job_close']['closed'] and not c['failure_facts'],'Original three Jobs empty/closed')
    cold=p.read('logs/e390_import_resource_diagnosis_20261018/CPU_outcome_v1.json');warm=p.read('logs/e390_cached_import_validation_20261018/CPU_outcome_v1.json')
    p.require(cold['peak_process_count']==2 and not cold['errors'] and warm['peak_process_count']==1 and not warm['errors'],'Actual cold and fixed original-library CPU import results')
    stop=p.save('actual_stop_and_exit_review_v1.json',dict(status='PASS_E389_ACTUAL_PROCESS_COUNT_STOP_AND_ORIGINAL_CLOSURE_REVIEW',
        batch_binding=p.snapshot(p.BATCH_NS+'/batch_coordinator_result_v1.json')['binding'],guard_binding=p.snapshot(old.case_path(11,'actual_child_resource_guard_stop_facts_v1.json'))['binding'],
        total_seconds=batch['total_seconds'],process_count=2,RSS_bytes=guard['RSS_bytes'],RSS_limit_bytes=guard['RSS_limit_bytes'],
        original_closed_handles=len(handles),original_exit_observations=exits,all_three_original_Jobs_empty_and_closed=True,
        worker_inputs_phase_binding=p.snapshot(old.case_path(11,'worker_inputs_verified_before_CUDA_v1.json'))['binding'],
        captured_new_columns=0,current_coverage='11/20',extra_original_PID_image_not_captured=True,
        CPU_reproduced_import_subprocess='Windows System32 cmd.exe /c ver, parent actual Torch-import worker',
        CPU_trace='torch._load_global_deps -> platform.system -> uname -> win32_ver -> _syscmd_ver -> subprocess ver',
        old_uncaptured_PID_not_retroactively_identified=True,CPU_reproduced_same_process_guard_trigger_mechanism=True,
        cold_CPU_binding=p.snapshot('logs/e390_import_resource_diagnosis_20261018/CPU_outcome_v1.json')['binding'],
        fixed_CPU_binding=p.snapshot('logs/e390_cached_import_validation_20261018/CPU_outcome_v1.json')['binding'],no_GPU_retry_started=True))
    paths=['assets/probe_e389_direction_v1.py','assets/audit_e389_direction_v1.py','assets/start_e389_direction_v1.py',
        'logs/run_e389_direction_pipeline_20261018_v1.py','assets/column_protection_e389_v1.py','assets/batch_e389_third_directions_v1.py']
    for source in paths:
        target=source.replace('_v1.py','_v2.py');text=(ROOT/source).read_text('utf8')
        for path in paths:text=text.replace(path,path.replace('_v1.py','_v2.py')).replace(Path(path).stem,Path(path).stem.replace('_v1','_v2'))
        text=text.replace("BATCH_NS='logs/e389_third_direction_batch_20261018'","BATCH_NS='logs/e389_third_direction_batch_20261018_v2'")
        if source.startswith('assets/probe_'):
            text=text.replace('        budget();inventory=resource_preflight();budget()',"""        budget();inventory=resource_preflight();budget()
        from assets.worker_platform_cache_e390_v1 import collect
        save('platform_metadata_before_worker_v1.json',dict(actual_metadata=collect(),descriptor=d))
        budget()""")
            text=text.replace("case_start_sample=clock.sample(),case_deadline_tick=", "platform_metadata_binding=snapshot(NS+'/platform_metadata_before_worker_v1.json')['binding'],case_start_sample=clock.sample(),case_deadline_tick=")
            text=text.replace("    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np", """    from assets.worker_platform_cache_e390_v1 import install
    require(snapshot(NS+'/platform_metadata_before_worker_v1.json',budget)['binding']==request['platform_metadata_binding'],'Original owned parent platform metadata binding')
    platform_fact=install(load('platform_metadata_before_worker_v1.json')['actual_metadata'],require)
    save('worker_actual_platform_cache_v1.json',platform_fact)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np""")
        if source.startswith('assets/audit_'):
            text=text.replace('    import numpy as np\n',"""    from assets.worker_platform_cache_e390_v1 import install as install_platform
    platform_name='CPU_preflight_platform_metadata_v1.json' if preflight else 'platform_metadata_before_worker_v1.json'
    if not preflight:p.require(p.snapshot(p.NS+'/'+platform_name,budget)['binding']==p.load('request_v1.json')['platform_metadata_binding'],'Original owned platform metadata for independent CPU review')
    install_platform(p.load(platform_name)['actual_metadata'],p.require)
    import numpy as np
""",1)
            text=text.replace("    try:\n        try:job=jobs.create_owned_job(check=budget)","    try:\n        from assets.worker_platform_cache_e390_v1 import collect\n        p.save('CPU_preflight_platform_metadata_v1.json',dict(actual_metadata=collect()))\n        budget()\n        try:job=jobs.create_owned_job(check=budget)")
        if source.startswith('assets/batch_'):
            text=text.replace("'assets/prepare_e389_third_direction_sources_v1.py'","'assets/prepare_e389_third_direction_sources_v1.py','assets/prepare_e390_third_cache_sources_v1.py','assets/worker_platform_cache_e390_v1.py',__import__('platform').__file__")
            text=text.replace("'prior_actual_resource_stop':", "'prior_third_actual_stop':'"+stop['path']+"',\n        'prior_actual_resource_stop':")
            text=text.replace("    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,torch,psutil", "    from assets.worker_platform_cache_e390_v1 import install\n    install(p.load('CPU_preflight_platform_metadata_v1.json')['actual_metadata'],p.require)\n    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,torch,psutil")
            text=text.replace("    try:\n        try:job=jobs.create_owned_job(check=budget)","    try:\n        from assets.worker_platform_cache_e390_v1 import collect\n        p.save('CPU_preflight_platform_metadata_v1.json',dict(actual_metadata=collect()))\n        budget()\n        try:job=jobs.create_owned_job(check=budget)",1)
        ast.parse(text)
        with (ROOT/target).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    print(json.dumps(dict(status='E390_ACTUAL_SAME_HOST_CACHE_SOURCES_PREPARED_NO_GPU_RETRY',original_stop_binding=stop)))


if __name__=='__main__':main()
