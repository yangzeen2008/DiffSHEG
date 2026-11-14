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
from utils.c010_transfer_capture_v1 import run as worker
from utils.c010_range_finite_readback_v1 import point_hash
from utils.c010_transfer_readback_v1 import run as readback
from assets import run_c010_forearm_range_parameter_v5 as V5

DESIGN=ROOT/'logs/c010_range_finite_response_design_20261026'
CPU=ROOT/'logs/c010_range_finite_runtime_CPU_v2_20261026/CPU_result_v1.json'
OLD=ROOT/'logs/c010_forearm_range_parameter_v5_real_20261025T212115Z'
DEFAULT=ROOT/'logs/c010_transfer_runtime_20261026/disabled_protocol_v1.json'
FLAGS=('execution_enabled','execution_ready')
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
digest=lambda p:hashlib.sha256(json.dumps(p,sort_keys=True,separators=(',',':')).encode()).hexdigest()


from assets import run_c010_range_finite_inference_v2 as PREVIOUS
PROJECTED=ROOT/'logs/c010_interior_finite_design_20261026'
PARAMETER=ROOT/'logs/c010_left_block_parameter_real_20261025T230228Z'


def build(path):
    import copy
    from assets import run_c010_interior_finite_v1 as OLD
    from utils.c010_forearm_range_label_contract_v1 import checked_training_binding
    p=OLD.build(path)
    t=read(ROOT/'logs/c010_W32_plus512_pinned_real_20261025T175845Z/enabled_protocol_v6.json')
    binding=t['original_candidate_binding'];require(file_binding(binding['path'])==binding,'Original source metadata only')
    sources=read(binding['path'])['training_source_metadata']
    require(len(sources)==4 and sources[0]['clip']=='1_wayne_0_16_16','Fixed original four-source order')
    cohort=[]
    for index,source in enumerate(sources[1:]):
        require(source['role']=='residual_training' and source['prior_exposure']=='EXPOSED_OPEN_TRAIN_PARENT_E9_SEEN','Only already-open TRAIN sources')
        require(source['source_speaker_id']==index+2 and source['noise_seed']==241102+index,'Original identity/noise order, no selection')
        source=copy.deepcopy(source);identity={k:source[k] for k in ('clip','source_speaker_id','window_indices')};identity['seed']=source['noise_seed']
        labels=[b for b in source['label_bindings_copied_from_manifest'] if b['identity']==identity]
        require(len(labels)==1,'One exact already-open TRAIN label metadata')
        checked_training_binding(labels[0],source)
        cohort.append(dict(index=index,source=source,identity=identity,label_binding=labels[0]))
    for key in ('source','identity','noise_seed','baseline_generation_binding','target_archive_binding','old_CPU_readback_binding'):p.pop(key)
    p.update(schema='c010_fixed_transfer_protocol_v1',cohort=cohort,points=['baseline','plus'],field_cap=9600,
        temporary_finite_parameter_points=1,nonbaseline_copy_instances=3,total_adapter_copy_instances=6,
        point_parameter_hashes={k:p['point_parameter_hashes'][k] for k in ('baseline','plus')},
        budget=dict(fields=9600,source_count=3,cases=6,fields_per_case=1600,AD=0,committed_updates=0),
        selection='All remaining original TRAIN metadata rows1:4, in order; no labels parsed before six captures and worker exit',
        transfer_acceptance='All3 sources must each improve range beyond original tau, have no four metric cost increase beyond original tau, and no native14 amplitude error increase. No pooled score can hide a regression.',
        central_difference_test='NOT_APPLICABLE_NO_NEW_GRADIENT_OR_REVERSE_POINT')
    p['CPU_transfer_binding']=file_binding(ROOT/'logs/c010_transfer_pair_CPU_20261026/CPU_result_v1.json')
    cpu=read(p['CPU_transfer_binding']['path']);require(cpu['status']=='NEW_TRANSFER_PAIR_CPU4_PASS' and cpu['check_count']==4,'Only new two-point scoring adaptation checked')
    for b in cpu['source_bindings']:require(file_binding(b['path'])==b,'New paired scorer proof sources')
    paths=[Path(__file__),ROOT/'utils/c010_transfer_capture_v1.py',ROOT/'utils/c010_transfer_readback_v1.py',ROOT/'utils/c010_transfer_pair_score_v1.py',
        ROOT/'utils/c010_forearm_range_label_contract_v1.py',binding['path'],p['CPU_transfer_binding']['path']]
    p['source_bindings']=list({b['path']:b for b in p['source_bindings']+cpu['source_bindings']+[file_binding(x) for x in paths]}.values())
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
    require(s['schema']=='c010_fixed_transfer_start_v1' and s['source']=='direct_user_message' and bool(s['user_instruction'])
        and s['intent']=='one_W544_fixed_interior_transfer_other3_open_TRAIN_pairs_no_commit' and s['protocol_sha256']==digest(p)
        and s['fields']==9600 and s['AD']==s['committed_updates']==0 and s['temporary_finite_parameter_points']==1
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
    bounded_json(root/'completion_v1.json',dict(status='THREE_SOURCE_FIXED_TRANSFER_COMPLETE_NOT_UNSEEN_QUALITY_OR_TRAINING',
        fields=9600,AD=0,committed_updates=0,optimizer_instances=0,temporary_finite_parameter_points=1,nonbaseline_copy_instances=3,
        local_decision=decision,opened_TRAIN_label_payload_reads=3,original_dataset_payload_reads=0,development_label_payload_reads=0,sealed_label_payload_reads=0,
        original_model_preserved=True,resources_closed=True,quality_evaluated=False,default_promotion=False,queued_actions=[],
        bindings=[file_binding(root/n) for n in ('worker_result_v1.json','CPU_readback_v1.json','label_barrier_v1.json','lifecycle_v1.json','worker_owner_receipt_v1.json')]))
    print(dict(status='THREE_SOURCE_FIXED_TRANSFER_COMPLETE',local_decision=decision['status'],committed_updates=0),flush=True)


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
        DEFAULT.parent.mkdir(exist_ok=False);bounded_json(DEFAULT,build(DEFAULT));load();print('FIXED_TRANSFER_PREPARED_DISABLED')
    else:
        p=load(args.protocol)
        if args.run:run(p,args.out,file_binding(args.scope))
        elif args.worker:child(p,args.token,args.token_sha)
        else:bounded_json(Path(args.token).parent/'watchdog_receipt_v1.json',watchdog(args.token,args.token_sha))
