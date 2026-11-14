"""One Solomon amplitude derivative; reuse ten saved normals, no updates."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import math

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import require,bounded_json,file_binding,make_token,python_command,await_release,WindowsJob,supervise_stage,watchdog
from utils.c010_pinned_output_scan_v2 import FastCompletedSampleGuard as Guard
from utils.c010_solomon_block_parameter_worker_v1 import run as worker
from utils.c010_solomon_block_readback_v1 import run as readback
from assets import run_c010_range_finite_inference_v2 as PREVIOUS

DEFAULT=ROOT/'logs/c010_solomon_block_runtime_20261026/disabled_protocol_v1.json'
FLAGS=('execution_enabled','execution_ready')
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
digest=lambda p:hashlib.sha256(json.dumps(p,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def build(path):
    from assets import run_c010_right_block_parameter_v1 as OLD
    p=OLD.build(path)
    design=ROOT/'logs/c010_joint_local_protection_design_20261026'
    finite=ROOT/'logs/c010_common_finite_real_20261026T002847Z'
    spec=read(design/'disabled_next_single_cost_information_v1.json')
    old=read(finite/'enabled_protocol_v1.json');row=old['cohort'][2]
    require(spec['selected_coordinate']=='Solomon_right_arm_amplitude_error_40_50' and spec['identity']==row['identity'],'Frozen single new-cost priority')
    for key in ('old_parameter_gradients_binding','finite_sideband_binding','finite_legacy_readback_binding','original_projection_research_binding','finite_witness_rule_binding','finite_witness_point_package_binding'):
        p.pop(key)
    p.update(schema='c010_solomon_block_parameter_protocol_v1',execution_enabled=False,execution_ready=False,
        protocol_file=str(Path(path).resolve()),source=row['source'],identity=row['identity'],noise_seed=row['identity']['seed'],
        baseline_generation_binding=row['baseline_arrays_binding'],target_archive_binding=row['cached_TRAIN_target_binding'],
        ten_registry_binding=file_binding(ROOT/'logs/c010_common_direction_design_20261026/ten_vector_inventory_and_Gram_v1.json'),
        known_direction_binding=old['direction_binding'] if 'direction_binding' in old else read(ROOT/'logs/c010_common_direction_design_20261026/disabled_finite_validation_v1.json')['direction_binding'],
        finite_witness_packet_binding=old['point_package_binding'],finite_original_readback_binding=file_binding(finite/'actual_run/CPU_readback_v1.json'),
        numeric_gate=dict(tau_absolute=1e-8,tau_relative=1e-7,span_resolution_factor=10,central_remainder_relative=.1),
        output_scope='One complete Solomon native amplitude normal; original10 reused;11-row tangent feasibility only;no finite quality candidate or training.')
    paths=[__file__,ROOT/'utils/c010_solomon_block_parameter_worker_v1.py',ROOT/'utils/c010_solomon_block_readback_v1.py',
        ROOT/'assets/audit_c010_solomon_block_v1.py',design/'final_handoff_v1.json',design/'disabled_next_single_cost_information_v1.json',
        p['ten_registry_binding']['path'],p['finite_original_readback_binding']['path'],p['baseline_generation_binding']['path'],p['target_archive_binding']['path'],
        p['finite_witness_packet_binding']['path'],p['known_direction_binding']['path']]
    p['source_bindings']=list({b['path']:b for b in p['source_bindings']+[file_binding(x) for x in paths]}.values())
    return p


def load(path=DEFAULT):
    p=read(path);expected=build(path)
    require(set(p)==set(expected) and all(p[k]==v for k,v in expected.items() if k not in FLAGS),'Exact one-cost parameter protocol')
    require(all(type(p[k]) is bool for k in FLAGS),'Typed execution flags')
    for b in p['source_bindings']:require(file_binding(b['path'])==b,'Frozen one-cost sources')
    return p


def admit(p,scope):
    require(all(p[k] is True for k in FLAGS),'One-cost VJP disabled before resources/model/child')
    require(p==load(p['protocol_file']) and file_binding(scope['path'])==scope,'Exact protocol and independent single-use scope')
    s=read(scope['path'])
    require(s['schema']=='c010_solomon_block_parameter_start_v1' and s['source']=='direct_user_message' and bool(s['user_instruction'])
        and s['intent']=='one_W544_Solomon_right40_50_amplitude_parameter_VJP_zero_update' and s['protocol_sha256']==digest(p)
        and s['field_cap']==2400 and s['model_parameter_VJPs']==1 and s['committed_updates']==s['parameter_perturbations']==0
        and s['limits']==p['limits'] and s['allow_retry'] is s['allow_extension'] is False,'One new local constraint gradient only')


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
    bounded_json(root/'completion_v1.json',dict(status='SOLOMON_SINGLE_COST_PARAMETER_VJP_COMPLETE_NOT_QUALITY_OR_TRAINING',
        fields=read(root/'worker_result_v1.json')['fields'],field_cap=2400,AD=1,committed_updates=0,optimizer_instances=0,model_parameter_VJPs=1,parameter_perturbations=0,
        local_decision=decision,training_target_archive_reads=2,original_label_payload_reads=0,development_label_payload_reads=0,sealed_label_payload_reads=0,
        original_model_preserved=True,resources_closed=True,quality_evaluated=False,default_promotion=False,queued_actions=[],
        bindings=[file_binding(root/n) for n in ('worker_result_v1.json','CPU_readback_v1.json','lifecycle_v1.json','worker_owner_receipt_v1.json')]))
    print(dict(status='SOLOMON_SINGLE_COST_PARAMETER_VJP_COMPLETE',local_decision=decision['status'],committed_updates=0),flush=True)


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
        DEFAULT.parent.mkdir(exist_ok=False);bounded_json(DEFAULT,build(DEFAULT));load();print('ONE_BLOCK_PARAMETER_VJP_PREPARED_DISABLED')
    else:
        p=load(args.protocol)
        if args.run:run(p,args.out,file_binding(args.scope))
        elif args.worker:child(p,args.token,args.token_sha)
        else:bounded_json(Path(args.token).parent/'watchdog_receipt_v1.json',watchdog(args.token,args.token_sha))
