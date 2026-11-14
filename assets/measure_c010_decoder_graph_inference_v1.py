"""One complete original case with isolated decoder graph replay, not quality."""
import argparse
import copy
import datetime
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import profile_c010_x2_sampling_v1 as B
from utils.c010_es_owned_process import bounded_json,file_binding,require,python_command,watchdog,output_sizes
Q=B.Q;BASE_WORKER=B.worker;BASE_SCORER=B.scorer
PROBE=ROOT/'logs/c010_decoder_graph_probe_real_20261025T104952Z/actual_run/completion_v1.json'
CHECK=ROOT/'logs/c010_decoder_graph_copy_checks_20261025/CPU_check_v1.json'
GRAPH=ROOT/'utils/c010_decoder_graph_inference_v1.py'
GUARD=ROOT/'utils/c010_whitened_inference_guard_v4.py'
BASELINE=ROOT/'logs/c010_inference_guard_v4_real_20261025T103923Z/actual_run/completion_v1.json'


def limits(q):
    l=copy.deepcopy(q['limits']);l.update(owner_seconds=360,worker_seconds=330,watchdog_seconds=345,CPU_scoring_seconds=20,output_bytes=32<<20,log_bytes=4<<20,
        minimum_free_GPU_bytes=8<<30,GPU_allocated_bytes=3<<30,GPU_reserved_bytes=4<<30)
    return l


def load(path):
    path=Path(path).resolve();p=Q.read(path);q=Q.load(B.QUALITY)
    require(p['schema']=='c010_decoder_graph_inference_measurement_v1' and p['protocol_file']==str(path),'Separate full-case decoder graph measurement')
    require(p['limits']==limits(q) and p['fields']==1600 and p['cases']==1 and p['graphs_cap']==34 and p['warmup_block_forward_cap']==102 and p['graph_replay_cap']==27200,'Fixed exact one-chain graph limits')
    require(p['AD']==p['updates']==p['optimizer_instances']==p['labels']==0 and p['training_authorized'] is False and p['automatic_retry'] is p['automatic_extension'] is p['default_promotion'] is False,'No learning or automatic repeat')
    require(p['quality_protocol_binding']==file_binding(B.QUALITY) and p['prior_manifest_binding']==file_binding(B.PRIOR) and p['prior_arrays_binding']==Q.read(B.PRIOR)['arrays_binding'],'Same actual endpoint and saved raw case')
    require(p['probe_binding']==file_binding(PROBE) and Q.read(PROBE)['status']=='ONE_DECODER_GRAPH_RAW_PARITY_PASS_NOT_SAMPLER_OR_QUALITY' and p['baseline_binding']==file_binding(BASELINE),'Actual isolated block proof and fixed v4 baseline')
    require(p['CPU_check_binding']==file_binding(CHECK) and Q.read(CHECK)['source_binding']==file_binding(GRAPH),'New graph-copy source checks')
    B.sources(p);return p


def admit(p,b):
    require(b['bytes']<=65536 and file_binding(b['path'])==b,'Exclusive new one-case graph scope')
    s=Q.read(b['path']);require(s['source']=='direct_user_message' and s['intent']=='one_U32_raw_case_with_isolated_decoder_graphs_no_training_or_quality'
        and s['protocol_sha256']==Q.digest(p) and s['limits']==p['limits'] and s['allow_retry'] is False,'Exact one-case continuation')


def prepare():
    import psutil
    q=Q.load(B.QUALITY);Q.sources(q);Q.validate_bound_learning(q);l=limits(q)
    free=int(subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=10).stdout.strip())*(1<<20)
    require(free>=l['minimum_free_GPU_bytes'] and psutil.virtual_memory().available>=l['minimum_available_host_bytes'] and psutil.disk_usage(str(ROOT)).free>=l['minimum_free_output_disk_bytes'],'Separate single-case graph resource floors')
    root=ROOT/'logs'/('c010_decoder_graph_inference_real_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'));root.mkdir(exist_ok=False)
    path=root/'measurement_protocol_v1.json'
    extras=[file_binding(f) for f in (B.__file__,__file__,GRAPH,GUARD,PROBE,CHECK,BASELINE,B.QUALITY,B.PRIOR,ROOT/'.venv/Lib/site-packages/torch/cuda/graphs.py')]
    p=dict(schema='c010_decoder_graph_inference_measurement_v1',protocol_file=str(path),limits=l,fields=1600,cases=1,graphs_cap=34,warmup_block_forward_cap=102,graph_replay_cap=27200,
        AD=0,updates=0,optimizer_instances=0,labels=0,training_authorized=False,quality_protocol_binding=file_binding(B.QUALITY),prior_manifest_binding=file_binding(B.PRIOR),prior_arrays_binding=Q.read(B.PRIOR)['arrays_binding'],
        probe_binding=file_binding(PROBE),CPU_check_binding=file_binding(CHECK),baseline_binding=file_binding(BASELINE),source_bindings=list({b['path']:b for b in q['source_bindings']+extras}.values()),
        original_quality_budgets_unchanged=True,parent_state_history_route_guards_outside_graphs=True,precision_changed=False,automatic_retry=False,automatic_extension=False,default_promotion=False,queued_actions=[])
    bounded_json(path,p);load(path)
    bounded_json(root/'single_case_scope_v1.json',dict(source='direct_user_message',user_instruction='继续推进',intent='one_U32_raw_case_with_isolated_decoder_graphs_no_training_or_quality',
        accepted_context='One independent full-case follow-up to actual one-block parity/speed proof; same learned U32 and34 saved arrays; no full quality attempt or training',protocol_sha256=Q.digest(p),limits=l,allow_retry=False))
    bounded_json(root/'prelaunch_resources_v1.json',dict(free_GPU_bytes=free,available_host_bytes=psutil.virtual_memory().available,limits=l))
    print(dict(root=str(root)),flush=True);return root


def worker(p,token,root,check):
    from unittest.mock import patch
    from utils import c010_x2_quality_capture_v1 as capture
    from utils.c010_whitened_inference_guard_v4 import from_existing
    from utils.c010_decoder_graph_inference_v1 import DecoderGraphInference
    original=capture.restore_real_endpoint;manager=None;failure=None
    def restore(*a,**kw):
        nonlocal manager
        e,sha=original(*a,**kw);fast=from_existing(e);manager=DecoderGraphInference(fast,check);manager.install()
        bounded_json(root/'executor_variant_v1.json',dict(schema='c010_decoder_graph_selected_v1',graph_source=file_binding(GRAPH),guard_source=file_binding(GUARD),blocks=len(manager.blocks),outer_route_and_history_unchanged=True,precision_changed=False))
        return fast,sha
    try:
        with patch.object(capture,'restore_real_endpoint',restore):BASE_WORKER(p,token,root,check)
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc));raise
    finally:
        try:
            if manager is not None:manager.close()
        finally:
            bounded_json(root/'decoder_graph_receipt_v1.json',dict(failure=failure,manager=None if manager is None else manager.receipt(),queued_actions=[]))


def scorer(p,token,root,check):
    require('torch' not in sys.modules,'Separate raw-array CPU reader')
    row=Q.read(root/'decoder_graph_receipt_v1.json');r=row['manager']
    require(row['failure'] is None and r is not None and not r['active'] and r['all_forward_methods_restored'],'Closed actual decoder graph wrapper')
    require(r['captures']==34 and r['warmup_block_forwards']==102 and r['graph_replay_requests']==27200 and len(r['block_rows'])==34
        and all(b['replays']==800 for b in r['block_rows']),'Exact extra warmups/captures/replays; full original field count stays1600')
    BASE_SCORER(p,token,root,check)


def stage(p,path,sha,kind):
    from unittest.mock import patch
    with patch.object(B,'admit',admit),patch.object(B,'worker',worker),patch.object(B,'scorer',scorer):B.stage(p,path,sha,kind)


def run(p,output,scope):
    admit(p,scope);B.sources(p);path=Path(scope['path']);bounded_json(path.with_name(path.name+'.used.json'),dict(protocol_sha256=Q.digest(p),scope=scope,automatic_retry=False))
    def command(mode,path,sha):return python_command(__file__,['--'+mode,'--protocol',p['protocol_file'],'--token',str(path),'--token-sha',sha],venv_root=ROOT/'.venv')
    token=B.OWN.owned_pair(p,output,command,extra_token=dict(launch_scope=scope));root=Path(token['output_dir']);B.sources(p)
    w=Q.read(root/'worker_result_v1.json');r=Q.read(root/'CPU_readback_v1.json');require(r['worker_binding']==file_binding(root/'worker_result_v1.json'),'Exact independent raw-case reader')
    base=Q.read(BASELINE)
    c=dict(schema='c010_decoder_graph_inference_completion_v1',status='DECODER_GRAPH_RAW_CASE_PARITY_PASS_NOT_QUALITY' if r['all_bitwise_equal'] else 'DECODER_GRAPH_RAW_CASE_PARITY_STOP',fields=1600,
        warmup_block_forwards=102,graph_captures=34,graph_replay_requests=27200,AD=0,updates=0,resources_closed=True,quality_evaluated=False,default_promotion=False,
        baseline_v4_seconds=base['new_capture_seconds'],new_capture_seconds=w['capture_seconds'],observed_single_case_speed_ratio=base['new_capture_seconds']/w['capture_seconds'],
        bindings=[file_binding(root/n) for n in ('worker_result_v1.json','CPU_readback_v1.json','decoder_graph_receipt_v1.json','executor_variant_v1.json','lifecycle_v1.json')],queued_actions=[])
    total,logs=output_sizes(root);require(total+(1<<16)<p['limits']['output_bytes'] and logs<p['limits']['log_bytes'] and time.monotonic()<token['owner_deadline'],'Bounded graph-case final publication')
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
