"""32 actual fields of one saved case under cProfile, zero learning/quality."""
import argparse
import copy
import cProfile
import datetime
from pathlib import Path
import pstats
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import profile_c010_x2_sampling_v1 as B
from utils.c010_es_owned_process import bounded_json,file_binding,require,python_command,await_release,WindowsJob,watchdog,output_sizes
from utils.c010_ce_live_outputs import LiveResourceGuard
Q=B.Q
PROFILE=ROOT/'logs/c010_x2_sampling_profile_real_20261025T102431Z/actual_run/completion_v1.json'


class FieldLimit(Exception):pass


def load(path):
    path=Path(path).resolve();p=Q.read(path);q=Q.load(B.QUALITY)
    require(p['schema']=='c010_x2_field_hotpath_v1' and p['protocol_file']==str(path),'Separate short host profile')
    limits=copy.deepcopy(q['limits']);limits.update(owner_seconds=120,worker_seconds=90,watchdog_seconds=105,CPU_scoring_seconds=20,output_bytes=8<<20,log_bytes=4<<20)
    require(p['limits']==limits and p['fields']==32 and p['training_authorized'] is False and p['AD']==p['updates']==p['optimizer_instances']==p['labels']==0,'32 fields and no learning/labels')
    require(p['automatic_retry'] is p['automatic_extension'] is False,'One bounded hotpath sample')
    require(p['full_case_profile_binding']==file_binding(PROFILE) and Q.read(PROFILE)['status']=='PROFILE_RAW_ARRAY_BITWISE_PARITY_PASS','Actual parity-checked full timing predecessor')
    B.sources(p);return p


def admit(p,b):
    require(b['bytes']<=65536 and file_binding(b['path'])==b,'Exclusive 32-field scope')
    s=Q.read(b['path']);require(s['intent']=='one_32_field_CPU_hotpath_profile_no_learning_or_quality' and s['source']=='direct_user_message' and s['protocol_sha256']==Q.digest(p) and s['limits']==p['limits'] and s['allow_retry'] is False,'Exact short profile scope')


def prepare():
    import psutil,subprocess
    q=Q.load(B.QUALITY);Q.sources(q);Q.validate_bound_learning(q)
    require(int(subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=10).stdout.strip())*(1<<20)>=q['limits']['minimum_free_GPU_bytes'] and psutil.virtual_memory().available>=q['limits']['minimum_available_host_bytes'],'Original GPU/host floors')
    root=ROOT/'logs'/('c010_x2_field_hotpath_real_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'));root.mkdir(exist_ok=False)
    limits=copy.deepcopy(q['limits']);limits.update(owner_seconds=120,worker_seconds=90,watchdog_seconds=105,CPU_scoring_seconds=20,output_bytes=8<<20,log_bytes=4<<20)
    path=root/'profile_protocol_v1.json';p=dict(schema='c010_x2_field_hotpath_v1',protocol_file=str(path),fields=32,AD=0,updates=0,optimizer_instances=0,labels=0,training_authorized=False,limits=limits,full_case_profile_binding=file_binding(PROFILE),source_bindings=list({b['path']:b for b in q['source_bindings']+[file_binding(B.__file__),file_binding(__file__),file_binding(B.QUALITY),file_binding(PROFILE)]}.values()),automatic_retry=False,automatic_extension=False,queued_actions=[])
    bounded_json(path,p);load(path)
    bounded_json(root/'single_profile_scope_v1.json',dict(source='direct_user_message',user_instruction='继续推进',intent='one_32_field_CPU_hotpath_profile_no_learning_or_quality',protocol_sha256=Q.digest(p),limits=limits,allow_retry=False))
    print(dict(root=str(root)),flush=True)


def worker(p,token,root,check):
    import torch
    from unittest.mock import patch
    from utils.c010_x2_quality_capture_v1 import restore_real_endpoint
    from utils.c010_es_bound_inputs import BoundInputs
    from utils.c010_arm_dual_executor import make_noise_schedule
    q=Q.load(B.QUALITY);Q.sources(q);Q.validate_bound_learning(q);fields=0;done=False;failure=None;hooks=[];pr=cProfile.Profile();elapsed=None;rows=[];blocked=dict(AD=0,optimizer=0,labels=0)
    require(torch.cuda.mem_get_info()[0]>=p['limits']['minimum_free_GPU_bytes'],'GPU startup floor');torch.cuda.reset_peak_memory_stats()
    def deny(k):
        def call(*a,**kw):blocked[k]+=1;raise ValueError('Forbidden profile operation: '+k)
        return call
    def tick(m,a):
        nonlocal fields
        check()
        if fields==32:raise FieldLimit('Exact predeclared profile field cap')
        fields+=1
    try:
        with patch.object(torch.autograd,'grad',deny('AD')),patch.object(torch.autograd,'backward',deny('AD')),patch.object(torch.Tensor,'backward',deny('AD')),patch.object(torch.optim.Optimizer,'__init__',deny('optimizer')),patch.object(BoundInputs,'_label',deny('labels')):
            task=q['cases'][0];e,_=restore_real_endpoint(q,task['scheme'],check);inputs=BoundInputs(q,check_budget=check,read_receipt=deny('labels'));features,_=inputs.conditions(q['data']['development'][0],device=e._engine.device);noise=make_noise_schedule(1,task['identity']['seed'],device=e._engine.device)
            torch.cuda.synchronize();start=time.perf_counter();pr.enable()
            try:
                with e.graph_session(deadline_monotonic=token['worker_deadline'],cancelled=lambda:(check() or False)) as session:
                    hooks=[e.reference.register_forward_pre_hook(tick),e.candidate.register_forward_pre_hook(tick)]
                    try:session.run(features,noise,build_graph=False)
                    finally:
                        for h in hooks:h.remove()
                        hooks=[]
            except FieldLimit:done=True
            finally:pr.disable();torch.cuda.synchronize();elapsed=time.perf_counter()-start
            e._guard_fixed(values=True);require(done and fields==32 and inputs.payload_reads==0 and not any(blocked.values()),'Expected bounded partial profile exit and no learning')
        stats=pstats.Stats(pr)
        for (filename,line,name),(primitive,total,selftime,cumulative,callers) in stats.stats.items():
            rows.append(dict(file=filename,line=line,name=name,primitive_calls=primitive,total_calls=total,self_seconds=selftime,cumulative_seconds=cumulative))
        rows.sort(key=lambda r:r['self_seconds'],reverse=True)
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc));raise
    finally:
        for h in hooks:h.remove()
        bounded_json(root/'worker_result_v1.json',dict(schema='c010_x2_field_hotpath_worker_v1',protocol_sha256=Q.digest(p),attempt_nonce=token['nonce'],failure=failure,fields=fields,expected_field_limit=done,AD=0,updates=0,optimizer_instances=0,labels=0,blocked=blocked,elapsed_seconds=elapsed,profile_rows=rows,profile_total_self_seconds=sum(r['self_seconds'] for r in rows),quality_evaluated=False,partial_outputs_scoreable=False,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),queued_actions=[]))


def scorer(p,token,root,check):
    require('torch' not in sys.modules,'Metadata reader only');w=Q.read(root/'worker_result_v1.json');check()
    require(w['failure'] is None and w['fields']==32 and w['expected_field_limit'] and w['protocol_sha256']==Q.digest(p) and w['attempt_nonce']==token['nonce'],'Complete short profile receipt')
    require(w['profile_rows'] and not any(w['blocked'].values()) and all(w[k]==0 for k in ('AD','updates','optimizer_instances','labels')),'No learning/labels')
    bounded_json(root/'CPU_readback_v1.json',dict(status='ACTUAL_32_FIELD_HOST_PROFILE_COMPLETE_NOT_QUALITY',protocol_sha256=Q.digest(p),attempt_nonce=token['nonce'],worker_binding=file_binding(root/'worker_result_v1.json'),quality_evaluated=False))


def stage(p,path,sha,kind):
    token=await_release(path,sha,kind);admit(p,token['launch_scope']);B.sources(p);require(token['protocol_sha256']==Q.digest(p) and token['limits']==p['limits'],'Exact profile token')
    root=Path(token['output_dir']);job=WindowsJob(token['job_name'],open_existing=True);guard=LiveResourceGuard(token,job);last=[0.];start=time.monotonic()
    def check():
        now=time.monotonic();require(now<token['worker_deadline'] and not (root/'STOP').exists(),'Hotpath deadline/STOP')
        if kind=='scorer':require(now-start<p['limits']['CPU_scoring_seconds'],'Metadata CPU bound')
        if now-last[0]>=.25:guard.sample();last[0]=now
        t=sys.modules.get('torch')
        if t is not None and t.cuda.is_initialized():require(t.cuda.max_memory_allocated()<=p['limits']['GPU_allocated_bytes'] and t.cuda.max_memory_reserved()<=p['limits']['GPU_reserved_bytes'],'GPU peaks')
    try:
        if kind=='worker':worker(p,token,root,check)
        else:scorer(p,token,root,check)
    finally:job.close()


def run(p,output,scope):
    admit(p,scope);B.sources(p);path=Path(scope['path']);bounded_json(path.with_name(path.name+'.used.json'),dict(protocol_sha256=Q.digest(p),scope=scope,automatic_retry=False))
    def command(mode,path,sha):return python_command(__file__,['--'+mode,'--protocol',p['protocol_file'],'--token',str(path),'--token-sha',sha],venv_root=ROOT/'.venv')
    token=B.OWN.owned_pair(p,output,command,extra_token=dict(launch_scope=scope));root=Path(token['output_dir']);B.sources(p);w=Q.read(root/'worker_result_v1.json');r=Q.read(root/'CPU_readback_v1.json');require(r['worker_binding']==file_binding(root/'worker_result_v1.json'),'Exact profile metadata binding')
    c=dict(status=r['status'],fields=32,updates=0,AD=0,resources_closed=True,quality_evaluated=False,bindings=[file_binding(root/n) for n in ('worker_result_v1.json','CPU_readback_v1.json','lifecycle_v1.json')],queued_actions=[])
    total,logs=output_sizes(root);require(total+(1<<16)<p['limits']['output_bytes'] and logs<p['limits']['log_bytes'] and time.monotonic()<token['owner_deadline'],'Profile publication budget');bounded_json(root/'completion_v1.json',c)
    print(dict(status=c['status'],elapsed_seconds=w['elapsed_seconds'],top_self=w['profile_rows'][:18]),flush=True)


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
