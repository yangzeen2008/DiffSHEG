"""One actual v4 inference case versus saved raw arrays, never full quality."""
import argparse
import copy
import datetime
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import profile_c010_x2_sampling_v1 as P
from utils.c010_es_owned_process import bounded_json,file_binding,require,python_command,watchdog,output_sizes
Q=P.Q
BASE_WORKER=P.worker
CHECK=ROOT/'logs/c010_inference_guard_v4_checks_20261025/CPU_check_v1.json'
HOT=ROOT/'logs/c010_x2_field_hotpath_v2_real_20261025T103428Z/actual_run/completion_v2.json'
MEMORY=HOT.parent/'worker_result_v1.json'
MODULE=ROOT/'utils/c010_whitened_inference_guard_v4.py'
BASELINE=ROOT/'logs/c010_x2_sampling_profile_real_20261025T102431Z/actual_run/completion_v1.json'


def limits(q):
    l=copy.deepcopy(q['limits']);l.update(owner_seconds=360,worker_seconds=330,watchdog_seconds=345,CPU_scoring_seconds=20,
        output_bytes=32<<20,log_bytes=4<<20,minimum_free_GPU_bytes=8<<30,GPU_allocated_bytes=2<<30,GPU_reserved_bytes=3<<30)
    return l


def load(path):
    path=Path(path).resolve();p=Q.read(path);q=Q.load(P.QUALITY)
    require(p['schema']=='c010_inference_guard_v4_measurement_v1' and p['protocol_file']==str(path),'Separate v4 performance case')
    require(p['limits']==limits(q) and p['fields']==1600 and p['cases']==1 and p['AD']==p['updates']==p['optimizer_instances']==p['label_payload_reads']==0
        and p['training_authorized'] is False and p['automatic_retry'] is p['automatic_extension'] is p['default_promotion'] is False,'Exact inference-only bounded case')
    require(p['quality_protocol_binding']==file_binding(P.QUALITY) and p['prior_manifest_binding']==file_binding(P.PRIOR)
        and p['prior_arrays_binding']==Q.read(P.PRIOR)['arrays_binding'] and p['learning_handoff_binding']==file_binding(P.HANDOFF),'Actual same learned endpoint and saved raw case')
    require(p['CPU_check_binding']==file_binding(CHECK) and p['hotpath_binding']==file_binding(HOT) and p['memory_evidence_binding']==file_binding(MEMORY),'New predicate checks and actual hotpath bindings')
    require(p['baseline_binding']==file_binding(BASELINE),'Fixed previous same-case baseline timing')
    require(Q.read(CHECK)['checks']==21 and Q.read(CHECK)['status']=='NEW_INFERENCE_GUARD_PREDICATES_PASS_NOT_RUNTIME_OR_QUALITY'
        and Q.read(HOT)['status']=='ACTUAL_32_FIELD_HOST_PROFILE_COMPLETE_NOT_QUALITY','Preceding bounded evidence')
    for b in Q.read(CHECK)['source_bindings']:require(file_binding(b['path'])==b,'CPU-checked guard source')
    P.sources(p);return p


def prepare():
    import psutil
    q=Q.load(P.QUALITY);Q.sources(q);Q.validate_bound_learning(q);l=limits(q)
    free=int(subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=10).stdout.strip())*(1<<20)
    require(free>=l['minimum_free_GPU_bytes'] and psutil.virtual_memory().available>=l['minimum_available_host_bytes'] and psutil.disk_usage(str(ROOT)).free>=l['minimum_free_output_disk_bytes'],'Measured inference-case startup resources')
    root=ROOT/'logs'/('c010_inference_guard_v4_real_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'));root.mkdir(exist_ok=False)
    path=root/'measurement_protocol_v1.json'
    files=[file_binding(f) for f in (P.__file__,__file__,MODULE,CHECK,HOT,MEMORY,BASELINE,P.QUALITY,P.PRIOR,P.HANDOFF)]
    p=dict(schema='c010_inference_guard_v4_measurement_v1',protocol_file=str(path),limits=l,fields=1600,cases=1,AD=0,updates=0,optimizer_instances=0,label_payload_reads=0,training_authorized=False,
        quality_protocol_binding=file_binding(P.QUALITY),prior_manifest_binding=file_binding(P.PRIOR),prior_arrays_binding=Q.read(P.PRIOR)['arrays_binding'],learning_handoff_binding=file_binding(P.HANDOFF),
        CPU_check_binding=file_binding(CHECK),hotpath_binding=file_binding(HOT),memory_evidence_binding=file_binding(MEMORY),baseline_binding=file_binding(BASELINE),source_bindings=list({b['path']:b for b in q['source_bindings']+files}.values()),
        automatic_retry=False,automatic_extension=False,default_promotion=False,queued_actions=[])
    bounded_json(path,p);load(path)
    bounded_json(root/'single_case_scope_v1.json',dict(schema='c010_x2_sampling_profile_start_v1',source='direct_user_message',user_instruction='继续推进',intent='one_saved_case_profile_and_raw_equivalence_no_training_or_quality',
        accepted_context='One separate inference v4 performance implementation, using same U32 endpoint and all34 saved raw arrays; no training or quality restart',protocol_sha256=Q.digest(p),limits=l,allow_retry=False))
    bounded_json(root/'prelaunch_resources_v1.json',dict(free_GPU_bytes=free,available_host_bytes=psutil.virtual_memory().available,limits=l,original_quality_GPU_floor_unchanged=True))
    print(dict(root=str(root)),flush=True);return root


def worker(p,token,root,check):
    from unittest.mock import patch
    from utils import c010_x2_quality_capture_v1 as capture
    from utils.c010_whitened_inference_guard_v4 import from_existing,WhitenedInferenceExecutor
    original=capture.restore_real_endpoint
    def restore(*a,**kw):
        e,sha=original(*a,**kw);new=from_existing(e);require(type(new) is WhitenedInferenceExecutor,'Actual new component selected')
        bounded_json(root/'executor_variant_v1.json',dict(schema='c010_inference_guard_v4_selected_v1',guard_source=file_binding(MODULE),registry_rows=len(new._registry_plan.rows),parent_modules=len(new._parent_modules),graph_mode_supported=False,neural_arithmetic_changed=False))
        return new,sha
    with patch.object(capture,'restore_real_endpoint',restore):BASE_WORKER(p,token,root,check)


def stage(p,path,sha,kind):
    # Use the established stage guard and independent array reader; select the
    # new worker only within this explicit entry, without modifying old files.
    from unittest.mock import patch
    with patch.object(P,'worker',worker):P.stage(p,path,sha,kind)


def run(p,output,scope):
    P.admit(p,scope);P.sources(p);path=Path(scope['path']);bounded_json(path.with_name(path.name+'.used.json'),dict(protocol_sha256=Q.digest(p),scope=scope,automatic_retry=False))
    def command(mode,path,sha):return python_command(__file__,['--'+mode,'--protocol',p['protocol_file'],'--token',str(path),'--token-sha',sha],venv_root=ROOT/'.venv')
    token=P.OWN.owned_pair(p,output,command,extra_token=dict(launch_scope=scope));root=Path(token['output_dir']);P.sources(p)
    w=Q.read(root/'worker_result_v1.json');r=Q.read(root/'CPU_readback_v1.json');require(r['worker_binding']==file_binding(root/'worker_result_v1.json') and (root/'executor_variant_v1.json').is_file(),'Actual new executor and independent raw comparison')
    baseline=Q.read(BASELINE)
    c=dict(schema='c010_inference_guard_v4_completion_v1',status='V4_RAW_ARRAY_PARITY_PASS_NOT_QUALITY' if r['all_bitwise_equal'] else 'V4_RAW_ARRAY_PARITY_STOP',fields=1600,AD=0,updates=0,resources_closed=True,quality_evaluated=False,
        baseline_capture_seconds=baseline['capture_seconds'],new_capture_seconds=w['capture_seconds'],observed_single_case_speed_ratio=baseline['capture_seconds']/w['capture_seconds'],
        original_quality_GPU_floor_unchanged=True,default_promotion=False,bindings=[file_binding(root/n) for n in ('worker_result_v1.json','CPU_readback_v1.json','lifecycle_v1.json','executor_variant_v1.json')],queued_actions=[])
    total,logs=output_sizes(root);require(total+(1<<16)<p['limits']['output_bytes'] and logs<p['limits']['log_bytes'] and time.monotonic()<token['owner_deadline'],'Bounded performance publication')
    bounded_json(root/'completion_v1.json',c);print(dict(status=c['status'],new_capture_seconds=c['new_capture_seconds'],observed_single_case_speed_ratio=c['observed_single_case_speed_ratio']),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);g=parser.add_mutually_exclusive_group(required=True)
    for n in ('prepare','run','worker','scorer','watchdog'):g.add_argument('--'+n,action='store_true')
    for n in ('protocol','scope','out','token'):parser.add_argument('--'+n,type=Path)
    parser.add_argument('--token-sha');a=parser.parse_args()
    if a.prepare:prepare()
    else:
        p=load(a.protocol)
        if a.run:run(p,a.out,file_binding(a.scope))
        elif a.worker or a.scorer:stage(p,a.token,a.token_sha,'worker' if a.worker else 'scorer')
        else:bounded_json(Path(a.token).parent/'watchdog_receipt_v1.json',watchdog(a.token,a.token_sha))
