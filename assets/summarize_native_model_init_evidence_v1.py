"""Read saved native evidence and durations; no execution authority or new files."""
from pathlib import Path
import json,sys
root=Path(__file__).absolute().parents[1]
op=json.loads((root/sys.argv[1]/'actual_outcome_v1.json').read_bytes())
capture=op['native_actual_capture'];bound=capture.get('actual_binding')
native={} if bound is None else json.loads((root/bound['path']).read_bytes())
events=[]
for row in capture['raw_membership']:
    if row['binding']['path'].endswith('/worker_stderr_v1.txt'):
        for line in (root/row['binding']['path']).read_text('utf8').splitlines():
            try:value=json.loads(line)
            except ValueError:continue
            if isinstance(value,dict) and value.get('schema')=='e201_native_worker_phase_v1':events.append(value)
phases={}
for event in events:
    name=event['name'];phases.setdefault(name,{})[event['stage']]=event['sample']
durations={name:None if set(samples)!= {'BEFORE','AFTER'} or any(s is None for s in samples.values()) else
           (samples['AFTER']['tick']-samples['BEFORE']['tick'])/samples['AFTER']['frequency_hz'] for name,samples in phases.items()}
worker=native.get('worker_observations') or {}
cleanup=native.get('outer_cleanup') or {}
facts=[]
def collect(value,path='',depth=0):
    if depth>18:return
    if isinstance(value,dict):
        for k,v in value.items():
            p=path+'/'+k
            if k in ('inner_budget_checks','forward_attempts','actual_model_initialized','encoder_hash','encoder_frozen_hash','state_hash_before','state_hash_after','loaded_state_hash','terminal_state_hash','cuda_peak_allocated_bytes','physical_handle_closed','optimizer_updates','query_close','process_signal_wait'):
                facts.append(dict(path=p,value=v))
            elif isinstance(v,(dict,list)):collect(v,p,depth+1)
    elif isinstance(value,list) and len(value)<30:
        for i,v in enumerate(value):collect(v,path+'/'+str(i),depth+1)
collect(worker)
result=dict(operator_status=op['status'],classification=op['native_saved_classification'],
    core_status=native.get('status'),forward_calls=native.get('forward_calls'),optimizer_updates=native.get('optimizer_updates'),
    outer_elapsed_seconds=native.get('outer_elapsed_seconds'),first_failure=native.get('first_operation_failure'),
    errors=native.get('errors'),operator_failure=op['sequence'].get('first_operation_failure'),
    phase_seconds=durations,outer_cleanup={k:cleanup.get(k) for k in ('job_empty','failure_facts','process_signal_wait')},
    outer_popen_closed=(cleanup.get('popen_close') or {}).get('physical_handle_closed'),
    outer_job_closed=(cleanup.get('job_close') or {}).get('closed'),
    worker_status=worker.get('status'),
    worker_initialization=(worker.get('backend') or {}).get('initialization'),
    inner_budget_checks=(worker.get('native_entry') or {}).get('inner_budget_checks'),
    worker_query_closed=(worker.get('query_close') or {}).get('closed'),
    original_owner=op['original_owner'],worker_identity=None if not events else dict(pid=events[0]['original_worker_pid'],birth=events[0]['original_worker_native_create_time_100ns']),
    raw_membership_count=len(capture['raw_membership']))
print(json.dumps(result,ensure_ascii=False,indent=2))
