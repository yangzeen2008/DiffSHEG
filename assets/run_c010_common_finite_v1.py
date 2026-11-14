"""One bounded three-point finite inference, separate copies, no committed update."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import require,bounded_json,file_binding,make_token,python_command,await_release,WindowsJob,supervise_stage,watchdog
from utils.c010_pinned_output_scan_v2 import FastCompletedSampleGuard as Guard
from utils.c010_common_finite_capture_v1 import run as worker
from utils.c010_range_finite_readback_v1 import point_hash
from utils.c010_common_finite_readback_v1 import run as readback
from assets import run_c010_forearm_range_parameter_v5 as V5

DESIGN=ROOT/'logs/c010_range_finite_response_design_20261026'
CPU=ROOT/'logs/c010_range_finite_runtime_CPU_v2_20261026/CPU_result_v1.json'
OLD=ROOT/'logs/c010_forearm_range_parameter_v5_real_20261025T212115Z'
DEFAULT=ROOT/'logs/c010_common_finite_runtime_20261026/disabled_protocol_v1.json'
FLAGS=('execution_enabled','execution_ready')
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
digest=lambda p:hashlib.sha256(json.dumps(p,sort_keys=True,separators=(',',':')).encode()).hexdigest()


from assets import run_c010_range_finite_inference_v2 as PREVIOUS
PROJECTED=ROOT/'logs/c010_interior_finite_design_20261026'
PARAMETER=ROOT/'logs/c010_left_block_parameter_real_20261025T230228Z'


def build(path):
    import copy
    from assets import run_c010_transfer_v1 as OLD
    p=OLD.build(path);design=ROOT/'logs/c010_common_direction_design_20261026';prepared=ROOT/'logs/c010_common_finite_design_20261026'
    plan=read(design/'disabled_finite_validation_v1.json');prep=read(prepared/'CPU_preparation_v1.json');rule=read(prepared/'frozen_rule_v1.json')
    require(prep['status']=='FIXED_COMMON_PACKET_ALL10_NEGATIVE_AND_CACHE_PROOF_PASS_NOT_INFERENCE' and rule['new_fields']==6400 and rule['epsilon']==1/1024,'Fixed common packet and cached-baseline design')
    for b in prep['source_bindings']:require(file_binding(b['path'])==b,'Frozen new common-point and cache proof sources')
    manifest=read(plan['baseline_reuse_manifest_binding']['path']);cohort=copy.deepcopy(manifest['cases'])
    first=read(ROOT/'logs/c010_interior_finite_real_20261025T232006Z/actual_run/CPU_readback_v1.json')['point_metrics']['baseline']
    other=read(ROOT/'logs/c010_transfer_real_20261025T233253Z/actual_run/CPU_readback_v1.json')['source_results']
    for i,row in enumerate(cohort):
        require(row['index']==i and row['source']['role']=='residual_training' and row['source']['prior_exposure']=='EXPOSED_OPEN_TRAIN_PARENT_E9_SEEN','All four original opened TRAIN sources')
        if i:require(row['identity']==other[i-1]['identity'],'Original remaining source order')
        row['baseline_metrics']=first if i==0 else other[i-1]['metrics']['baseline']
    require(prep['expected_original_parameter_hash']==p['expected_original_parameter_hash']==manifest['expected_original_parameter_hash'],'Same original W544 point')
    require(file_binding(prep['point_package_binding']['path'])==prep['point_package_binding'],'Exact new common packet')
    p.update(schema='c010_common_finite_protocol_v1',cohort=cohort,points=['plus'],field_cap=6400,saved_baselines_reused=4,
        point_package_binding=prep['point_package_binding'],candidate_parameter_hash=prep['candidate_parameter_hash'],
        point_parameter_hashes={'plus':prep['candidate_parameter_hash']},projected_direction_binding=prep['direction_binding'],
        preparation_binding=file_binding(prepared/'CPU_preparation_v1.json'),native14_guard_binding=file_binding(prepared/'frozen_rule_v1.json'),
        nonbaseline_copy_instances=4,total_adapter_copy_instances=4,
        budget=dict(fields=6400,new_cases=4,saved_baselines_reused=4,fields_per_new_case=1600,AD=0,committed_updates=0),
        selection='All4 original source metadata order, same saved direction/radius/noises, cached baselines; no retuning.',
        transfer_acceptance=rule['acceptance'],central_difference_test='NOT_APPLICABLE_CACHED_BASELINE_PLUS_ONLY_NO_NEW_GRADIENT')
    paths=[Path(__file__),ROOT/'assets/prepare_c010_common_finite_v1.py',ROOT/'utils/c010_common_finite_capture_v1.py',ROOT/'utils/c010_common_finite_readback_v1.py',
        ROOT/'utils/c010_cached_baseline_pair_v1.py',prepared/'CPU_preparation_v1.json',prepared/'frozen_rule_v1.json',
        plan['baseline_reuse_manifest_binding']['path'],prep['point_package_binding']['path']]
    extra=[]
    for row in cohort:
        for key in ('baseline_manifest_binding','baseline_arrays_binding','cached_TRAIN_target_binding'):
            b=row[key];require(file_binding(b['path'])==b,'Frozen original cache inputs');extra.append(b)
        if row['latest_same_point_graph_proof_binding']:extra.append(row['latest_same_point_graph_proof_binding'])
    p['source_bindings']=list({b['path']:b for b in p['source_bindings']+prep['source_bindings']+extra+[file_binding(x) for x in paths]}.values())
    return p


def load(path=DEFAULT):
    p=read(path);expected=build(path)
    require(set(p)==set(expected) and all(p[k]==v for k,v in expected.items() if k not in FLAGS),'Exact frozen three-point finite protocol')
    require(all(type(p[k]) is bool for k in FLAGS),'Typed finite execution flags')
    for b in p['source_bindings']:require(file_binding(b['path'])==b,'Frozen finite-inference sources')
    return p


def admit(p,scope):
    require(all(p[k] is True for k in FLAGS),'Finite inference disabled before resources/model/child')
    require(p==load(p['protocol_file']) and file_binding(scope['path'])==scope,'Exact saved finite protocol and separate scope')
    s=read(scope['path'])
    require(s['schema']=='c010_common_finite_start_v1' and s['source']=='direct_user_message' and bool(s['user_instruction'])
        and s['intent']=='one_W544_fixed_common_direction_all4_cached_baseline_finite_no_commit' and s['protocol_sha256']==digest(p)
        and s['fields']==6400 and s['AD']==s['committed_updates']==0 and s['temporary_finite_parameter_points']==1
        and s['limits']==p['limits'] and s['allow_retry'] is s['allow_extension'] is False,'One named fixed finite inference only')


def run(p,out,scope):
    admit(p,scope);require('torch' not in sys.modules,'CPU-only native owner before worker')
    import psutil
    free=int(subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=10).stdout.strip())<<20
    require(free>=p['limits']['minimum_free_GPU_bytes'] and psutil.virtual_memory().available>=p['limits']['minimum_available_host_bytes']
        and psutil.disk_usage(str(ROOT)).free>=p['limits']['minimum_free_output_disk_bytes'],'Original zero-update resource floors')
    used=Path(scope['path']);bounded_json(used.with_name(used.name+'.used.json'),dict(scope=scope,automatic_retry=False))
    root=Path(out).resolve();root.mkdir(exist_ok=False)
    token=make_token(root,dict(protocol_sha256=digest(p),limits=p['limits']));token.update(protocol_file=p['protocol_file'],launch_scope=scope)
    path=root/'owner_token_v1.json';bounded_json(path,token);sha=file_binding(path)['sha256']
    def command(kind):return python_command(__file__,['--'+kind,'--protocol',p['protocol_file'],'--token',str(path),'--token-sha',sha],venv_root=ROOT/'.venv')
    job=WindowsJob(token['job_name']);guard=Guard(token,job);watch=None;failure=None;decision=None
    try:
        with (root/'watchdog_stdout.txt').open('x') as stdout,(root/'watchdog_stderr.txt').open('x') as stderr:
            watch=subprocess.Popen(command('watchdog'),cwd=ROOT,shell=False,stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        supervise_stage(command('worker'),'worker',token,path,job,cwd=ROOT,guard=guard)
        start=time.monotonic();decision=readback(p,root)
        require(time.monotonic()-start<p['limits']['CPU_scoring_seconds'],'CPU finite readback deadline')
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc))
    finally:
        if job.members():job.terminate()
        remaining=sorted(job.members());(root/'OWNER_FINISHED').touch(exist_ok=False)
        if watch is not None:
            try:watch.wait(timeout=3)
            except subprocess.TimeoutExpired:watch.kill();watch.wait(timeout=5);failure=failure or dict(type='Cleanup',message='Watchdog timeout')
        job.close();bounded_json(root/'lifecycle_v1.json',dict(failure=failure,resources_closed=not remaining and watch is not None and watch.returncode==0,
            remaining_job_PIDs=remaining,owner_seconds=time.monotonic()-token['start'],peak_job_RSS_bytes=guard.peak_RSS,automatic_retry=False,queued_actions=[]))
    require(failure is None and read(root/'lifecycle_v1.json')['resources_closed'],'Finite inference stopped; no automatic retry')
    require(time.monotonic()<token['owner_deadline'],'Original owner publication deadline')
    bounded_json(root/'completion_v1.json',dict(status='COMMON_DIRECTION_ALL4_FINITE_COMPLETE_NOT_UNSEEN_QUALITY_OR_TRAINING',
        fields=6400,AD=0,saved_baselines_reused=4,committed_updates=0,optimizer_instances=0,temporary_finite_parameter_points=1,nonbaseline_copy_instances=4,
        local_decision=decision,cached_TRAIN_target_archive_parses=4,new_direct_label_payload_reads=0,original_dataset_payload_reads=0,development_label_payload_reads=0,sealed_label_payload_reads=0,
        original_model_preserved=True,resources_closed=True,quality_evaluated=False,default_promotion=False,queued_actions=[],
        bindings=[file_binding(root/n) for n in ('worker_result_v1.json','CPU_readback_v1.json','cache_target_barrier_v1.json','lifecycle_v1.json','worker_owner_receipt_v1.json')]))
    print(dict(status='COMMON_DIRECTION_ALL4_FINITE_COMPLETE',local_decision=decision['status'],committed_updates=0),flush=True)


def child(p,path,sha):
    require(all(p[k] is True for k in FLAGS),'Disabled before stage handshake')
    token=await_release(path,sha,'worker');admit(p,token['launch_scope'])
    require(token['protocol_sha256']==digest(p) and token['limits']==p['limits'],'Exact worker identity and budget')
    root=Path(token['output_dir']);job=WindowsJob(token['job_name'],open_existing=True);guard=Guard(token,job);last=[0.]
    def check():
        now=time.monotonic();require(now<token['worker_deadline'] and not (root/'STOP').exists(),'Absolute worker deadline/STOP')
        if now-last[0]>=.25:guard.sample();last[0]=now
        t=sys.modules.get('torch')
        if t is not None and t.cuda.is_initialized():require(t.cuda.max_memory_allocated()<=p['limits']['GPU_allocated_bytes'] and t.cuda.max_memory_reserved()<=p['limits']['GPU_reserved_bytes'],'Original zero-update GPU caps')
    try:worker(p,token,check)
    finally:job.close()


if __name__=='__main__':
    a=argparse.ArgumentParser();g=a.add_mutually_exclusive_group(required=True)
    for mode in ('prepare','run','worker','watchdog'):g.add_argument('--'+mode,action='store_true')
    for name in ('protocol','out','scope','token'):a.add_argument('--'+name,type=Path)
    a.add_argument('--token-sha');args=a.parse_args()
    if args.prepare:
        DEFAULT.parent.mkdir(exist_ok=False);bounded_json(DEFAULT,build(DEFAULT));load();print('COMMON_DIRECTION_FINITE_PREPARED_DISABLED')
    else:
        p=load(args.protocol)
        if args.run:run(p,args.out,file_binding(args.scope))
        elif args.worker:child(p,args.token,args.token_sha)
        else:bounded_json(Path(args.token).parent/'watchdog_receipt_v1.json',watchdog(args.token,args.token_sha))
