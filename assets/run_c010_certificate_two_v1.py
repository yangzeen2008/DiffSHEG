"""Two frozen certificate normals; no parameter update or new direction."""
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
from utils.c010_certificate_two_worker_v1 import run as worker
from utils.c010_certificate_two_readback_v1 import run as readback
from assets import run_c010_range_finite_inference_v2 as PREVIOUS

DEFAULT=ROOT/'logs/c010_certificate_two_runtime_20261026/disabled_protocol_v1.json'
FLAGS=('execution_enabled','execution_ready')
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
digest=lambda p:hashlib.sha256(json.dumps(p,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def build(path):
    from assets import run_c010_solomon_block_parameter_v1 as OLD
    p=OLD.build(path);design=ROOT/'logs/c010_two_direction_screen_20261026'
    spec=read(design/'disabled_next_certificate_information_v1.json');screen=read(design/'CPU_result_v1.json')
    source=read(ROOT/'logs/c010_fixed11_finite_real_20261026T010503Z/disabled_next_two_direction_CPU_v1.json')
    require(spec['future_parameter_VJPs']==2 and spec['future_max_fields']==4800 and len(spec['selected'])==2
        and screen['feasibility']['all76_hybrid'] is False,'Frozen two-cost certificate scope')
    cohort=[]
    for i,row in enumerate(spec['selected']):
        cohort.append(dict(index=i,source=row['source'],identity=row['identity'],cost_key=row['key'],cost_span=row['span'],
            baseline_generation_binding=row['baseline_arrays_binding'],target_archive_binding=row['cached_TRAIN_target_binding']))
    for key in ('source','identity','noise_seed','baseline_generation_binding','target_archive_binding'):p.pop(key)
    p.update(schema='c010_certificate_two_parameter_protocol_v1',protocol_file=str(Path(path).resolve()),cohort=cohort,
        field_cap=4800,AD=2,model_parameter_VJPs=2,forward_fields=3200,rematerialization_field_cap=1600,
        budget=dict(field_cap=4800,full_graphs=2,fields_per_chain=2400,model_parameter_VJPs=2,committed_updates=0,parameter_perturbations=0),
        old_packet_binding=source['previous_parameter_packet_binding'],new_packet_binding=source['current_parameter_packet_binding'],
        old_readback_binding=source['old_readback_binding'],new_readback_binding=source['current_readback_binding'],
        screen_binding=file_binding(design/'linear_systems_and_certificates_v1.json'),
        new_span_CPU_binding=file_binding(ROOT/'logs/c010_certificate_spans_CPU_20261026/CPU_result_v1.json'),
        output_scope='Exactly two native left-arm normals. Replace original three-row certificate secants with true projections; no13-row/full-space direction or finite candidate.')
    p['limits'].update(worker_seconds=600,watchdog_seconds=660,owner_seconds=720)
    proof=read(p['new_span_CPU_binding']['path']);require(proof['checks']==2 and proof['model_calls']==proof['AD']==0,'Only two new synthetic span parity checks')
    paths=[__file__,ROOT/'utils/c010_certificate_left_cost_v1.py',ROOT/'utils/c010_certificate_single_parameter_worker_v1.py',
        ROOT/'utils/c010_certificate_two_worker_v1.py',ROOT/'utils/c010_certificate_two_readback_v1.py',ROOT/'assets/audit_c010_certificate_two_v1.py',
        design/'disabled_next_certificate_information_v1.json',design/'final_handoff_v1.json',p['screen_binding']['path'],p['new_span_CPU_binding']['path']]
    extras=[source[k] for k in ('previous_parameter_packet_binding','current_parameter_packet_binding','old_readback_binding','current_readback_binding')]
    extras += [row[k] for row in cohort for k in ('baseline_generation_binding','target_archive_binding')]
    p['source_bindings']=list({b['path']:b for b in p['source_bindings']+extras+proof['source_bindings']+[file_binding(x) for x in paths]}.values())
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
    require(s['schema']=='c010_certificate_two_parameter_start_v1' and s['source']=='direct_user_message' and bool(s['user_instruction'])
        and s['intent']=='two_W544_certificate_left_amplitude_parameter_VJPs_zero_update' and s['protocol_sha256']==digest(p)
        and s['field_cap']==4800 and s['model_parameter_VJPs']==2 and s['committed_updates']==s['parameter_perturbations']==0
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
    bounded_json(root/'completion_v1.json',dict(status='TWO_CERTIFICATE_NORMALS_COMPLETE_NOT_QUALITY_OR_TRAINING',
        fields=read(root/'worker_result_v1.json')['fields'],field_cap=4800,AD=2,committed_updates=0,optimizer_instances=0,model_parameter_VJPs=2,parameter_perturbations=0,
        local_decision=decision,training_target_archive_reads=4,original_label_payload_reads=0,development_label_payload_reads=0,sealed_label_payload_reads=0,
        original_model_preserved=True,resources_closed=True,quality_evaluated=False,default_promotion=False,queued_actions=[],
        bindings=[file_binding(root/n) for n in ('worker_result_v1.json','CPU_readback_v1.json','lifecycle_v1.json','worker_owner_receipt_v1.json')]))
    print(dict(status='TWO_CERTIFICATE_NORMALS_COMPLETE',local_decision=decision['status'],committed_updates=0),flush=True)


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
