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
from utils.c010_range_finite_capture_v2 import run as worker
from utils.c010_range_finite_readback_v1 import point_hash
from utils.c010_projected_finite_readback_v1 import run as readback
from assets import run_c010_forearm_range_parameter_v5 as V5

DESIGN=ROOT/'logs/c010_range_finite_response_design_20261026'
CPU=ROOT/'logs/c010_range_finite_runtime_CPU_v2_20261026/CPU_result_v1.json'
OLD=ROOT/'logs/c010_forearm_range_parameter_v5_real_20261025T212115Z'
DEFAULT=ROOT/'logs/c010_projected_finite_runtime_20261026/disabled_protocol_v1.json'
FLAGS=('execution_enabled','execution_ready')
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
digest=lambda p:hashlib.sha256(json.dumps(p,sort_keys=True,separators=(',',':')).encode()).hexdigest()


from assets import run_c010_range_finite_inference_v2 as PREVIOUS
PROJECTED=ROOT/'logs/c010_projected_finite_design_20261026'
PARAMETER=ROOT/'logs/c010_right_block_parameter_real_20261025T223048Z'


def build(path):
    import numpy as np
    p=PREVIOUS.build(path);prep=read(PROJECTED/'CPU_preparation_v1.json');rule=read(PROJECTED/'frozen_rule_v1.json')
    require(prep['status']=='FIXED_PROJECTED_POINTS_AND_NATIVE14_CPU_CHECKS_PASS_NOT_FINITE_INFERENCE','New projected point package and native guard proof')
    for binding in prep['source_bindings']:require(file_binding(binding['path'])==binding,'Frozen projected point and reader sources')
    require(rule['epsilon']==1/1024 and rule['candidate']=='plus' and rule['allowed_native_amplitude_regressions']==0,'Fixed original radius and strict native guard')
    pack=prep['point_package_binding'];require(file_binding(pack['path'])==pack,'Exact projected FP32 copies')
    with np.load(pack['path'],allow_pickle=False) as z:hashes={name:point_hash(tuple(z[name+'_'+b] for b in ('DC','AC'))) for name in p['points']}
    require(hashes['baseline']==p['expected_original_parameter_hash'] and len(set(hashes.values()))==3,'Original source and two distinct projected points')
    p.update(schema='c010_projected_finite_protocol_v1',point_package_binding=pack,point_parameter_hashes=hashes,
        preparation_binding=file_binding(PROJECTED/'CPU_preparation_v1.json'),projected_direction_binding=prep['projected_direction_binding'],
        native14_guard_binding=file_binding(PROJECTED/'frozen_rule_v1.json'),native14_strict_nonincrease_required=True)
    paths=[Path(__file__),ROOT/'utils/c010_projected_finite_readback_v1.py',ROOT/'utils/c010_native_arm_amplitude_v1.py',
        ROOT/'assets/prepare_c010_projected_finite_v1.py',PROJECTED/'CPU_preparation_v1.json',PROJECTED/'frozen_rule_v1.json',pack['path'],
        prep['projected_direction_binding']['path'],PARAMETER/'final_handoff_v1.json']
    p['source_bindings']=list({binding['path']:binding for binding in p['source_bindings']+prep['source_bindings']+[file_binding(x) for x in paths]}.values())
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
    require(s['schema']=='c010_projected_finite_start_v1' and s['source']=='direct_user_message' and bool(s['user_instruction'])
        and s['intent']=='one_W544_fixed_projected_three_point_with_native14_guard_no_commit' and s['protocol_sha256']==digest(p)
        and s['fields']==4800 and s['AD']==s['committed_updates']==0 and s['temporary_finite_parameter_points']==2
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
    bounded_json(root/'completion_v1.json',dict(status='PROJECTED_THREE_POINT_FINITE_COMPLETE_NOT_QUALITY_OR_TRAINING',
        fields=4800,AD=0,committed_updates=0,optimizer_instances=0,temporary_finite_parameter_points=2,
        local_decision=decision,training_target_archive_reads=2,original_label_payload_reads=0,development_label_payload_reads=0,sealed_label_payload_reads=0,
        original_model_preserved=True,resources_closed=True,quality_evaluated=False,default_promotion=False,queued_actions=[],
        bindings=[file_binding(root/n) for n in ('worker_result_v1.json','CPU_readback_v1.json','native_amplitude_readback_v1.json','combined_readback_v1.json','lifecycle_v1.json','worker_owner_receipt_v1.json')]))
    print(dict(status='PROJECTED_THREE_POINT_FINITE_COMPLETE',local_decision=decision['status'],committed_updates=0),flush=True)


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
        DEFAULT.parent.mkdir(exist_ok=False);bounded_json(DEFAULT,build(DEFAULT));load();print('PROJECTED_FINITE_PREPARED_DISABLED')
    else:
        p=load(args.protocol)
        if args.run:run(p,args.out,file_binding(args.scope))
        elif args.worker:child(p,args.token,args.token_sha)
        else:bounded_json(Path(args.token).parent/'watchdog_receipt_v1.json',watchdog(args.token,args.token_sha))
