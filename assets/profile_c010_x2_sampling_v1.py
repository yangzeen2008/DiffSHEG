"""One source-bound raw-case timing replay; no learning or quality scoring."""
import argparse
import copy
import datetime
from functools import wraps
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_x2_quality_contract_v1 as Q
from utils.c010_es_owned_process import bounded_json,file_binding,require,python_command,await_release,WindowsJob,watchdog,output_sizes
from utils.c010_ce_live_outputs import LiveResourceGuard
from assets import run_c010_whitened_zero_update_v2 as OWN

QUALITY=ROOT/'logs/c010_x2_quality_real_20261025T100347Z/enabled_protocol_v1.json'
PRIOR=QUALITY.parent/'actual_run/case_00/capture_manifest_v1.json'
HANDOFF=ROOT/'logs/c010_x2_learning_real_20261025T095851Z/final_handoff_v1.json'


class Timings:
    """Nested host elapsed timings; inclusive times must not be summed."""
    def __init__(self):self.rows={};self.stack=[]

    def wrap(self,name,fn):
        @wraps(fn)
        def run(*a,**kw):
            start=time.perf_counter();frame=[0.];self.stack.append(frame)
            try:return fn(*a,**kw)
            finally:
                elapsed=time.perf_counter()-start;self.stack.pop()
                if self.stack:self.stack[-1][0]+=elapsed
                r=self.rows.setdefault(name,dict(calls=0,inclusive_seconds=0.,exclusive_seconds=0.))
                r['calls']+=1;r['inclusive_seconds']+=elapsed;r['exclusive_seconds']+=elapsed-frame[0]
        return run


def sources(p):
    for b in p['source_bindings']:require(file_binding(b['path'])==b,'Fixed timing source bytes')


def load(path):
    path=Path(path).resolve();p=Q.read(path);q=Q.load(QUALITY)
    require(p['schema']=='c010_x2_sampling_profile_v1' and p['protocol_file']==str(path),'Explicit one-case profile protocol')
    require(p['quality_protocol_binding']==file_binding(QUALITY) and p['prior_manifest_binding']==file_binding(PRIOR)
        and p['prior_arrays_binding']==Q.read(PRIOR)['arrays_binding'] and p['learning_handoff_binding']==file_binding(HANDOFF),'Saved actual raw case and learned endpoint')
    limits=copy.deepcopy(q['limits']);limits.update(owner_seconds=360,worker_seconds=330,watchdog_seconds=345,CPU_scoring_seconds=20,output_bytes=32<<20,log_bytes=4<<20)
    require(p['limits']==limits and p['fields']==1600 and p['cases']==1 and p['training_authorized'] is False
        and p['AD']==p['updates']==p['optimizer_instances']==p['label_payload_reads']==0,'One finite graph-free timing case')
    require(p['automatic_retry'] is p['automatic_extension'] is p['default_promotion'] is False,'No repeat or promotion')
    sources(p);return p


def admit(p,b):
    require(b['bytes']<=65536 and file_binding(b['path'])==b,'Bound one timing scope')
    s=Q.read(b['path']);require(s['schema']=='c010_x2_sampling_profile_start_v1' and s['source']=='direct_user_message'
        and s['intent']=='one_saved_case_profile_and_raw_equivalence_no_training_or_quality'
        and s['protocol_sha256']==Q.digest(p) and s['limits']==p['limits'] and s['allow_retry'] is False,'Exact timing-only continuation')


def prepare():
    import psutil
    import subprocess
    q=Q.load(QUALITY);Q.sources(q);Q.validate_bound_learning(q)
    old=Q.read(PRIOR);require(file_binding(old['arrays_binding']['path'])==old['arrays_binding'],'Unchanged saved raw output')
    free=int(subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],check=True,capture_output=True,text=True,timeout=10).stdout.strip())*(1<<20)
    require(free>=q['limits']['minimum_free_GPU_bytes'] and psutil.virtual_memory().available>=q['limits']['minimum_available_host_bytes']
        and psutil.disk_usage(str(ROOT)).free>=q['limits']['minimum_free_output_disk_bytes'],'Original startup resource floors')
    root=ROOT/'logs'/('c010_x2_sampling_profile_real_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'));root.mkdir(exist_ok=False)
    limits=copy.deepcopy(q['limits']);limits.update(owner_seconds=360,worker_seconds=330,watchdog_seconds=345,CPU_scoring_seconds=20,output_bytes=32<<20,log_bytes=4<<20)
    path=root/'profile_protocol_v1.json'
    p=dict(schema='c010_x2_sampling_profile_v1',protocol_file=str(path),quality_protocol_binding=file_binding(QUALITY),prior_manifest_binding=file_binding(PRIOR),prior_arrays_binding=old['arrays_binding'],learning_handoff_binding=file_binding(HANDOFF),
        fields=1600,cases=1,AD=0,updates=0,optimizer_instances=0,label_payload_reads=0,training_authorized=False,limits=limits,
        source_bindings=list({b['path']:b for b in q['source_bindings']+[file_binding(__file__),file_binding(QUALITY),file_binding(PRIOR),file_binding(HANDOFF)]}.values()),
        automatic_retry=False,automatic_extension=False,default_promotion=False,queued_actions=[])
    bounded_json(path,p);load(path)
    bounded_json(root/'single_profile_scope_v1.json',dict(schema='c010_x2_sampling_profile_start_v1',source='direct_user_message',user_instruction='继续推进',intent='one_saved_case_profile_and_raw_equivalence_no_training_or_quality',protocol_sha256=Q.digest(p),limits=limits,allow_retry=False))
    print(dict(root=str(root),status='ONE_CASE_PROFILE_PREPARED'),flush=True)


def worker(p,token,root,check):
    import torch
    from unittest.mock import patch
    from utils.c010_x2_quality_capture_v1 import restore_real_endpoint,capture
    from utils.c010_es_bound_inputs import BoundInputs
    from utils.c010_arm_dual_executor import make_noise_schedule
    from utils import c010_whitened_arm_executor_v3 as V3
    q=Q.load(QUALITY);Q.sources(q);Q.validate_bound_learning(q)
    require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=p['limits']['minimum_free_GPU_bytes'],'Original GPU floor')
    torch.cuda.reset_peak_memory_stats();fields=0;failure=None;timing=Timings();manifest=None;elapsed=None;blocked=dict(AD=0,optimizer=0,labels=0)
    def deny(kind):
        def call(*a,**kw):blocked[kind]+=1;raise ValueError('Forbidden timing operation: '+kind)
        return call
    def tick():
        nonlocal fields
        check();require(fields<1600,'One timing case field cap');fields+=1
    try:
        with patch.object(torch.autograd,'grad',deny('AD')),patch.object(torch.autograd,'backward',deny('AD')),patch.object(torch.Tensor,'backward',deny('AD')),patch.object(torch.optim.Optimizer,'__init__',deny('optimizer')),patch.object(BoundInputs,'_label',deny('labels')):
            task=q['cases'][0];e,_=restore_real_endpoint(q,task['scheme'],check)
            inputs=BoundInputs(q,check_budget=check,read_receipt=deny('labels'));features,_=inputs.conditions(q['data']['development'][0],device=e._engine.device)
            noises=make_noise_schedule(1,task['identity']['seed'],device=e._engine.device)
            bounded_json(root/'model_ready_v1.json',dict(fields=0,elapsed_from_owner=time.monotonic()-token['start']))
            # Keep every original check and arithmetic call. Only nested host timing wrappers.
            with patch.object(V3._GraphSession,'check',timing.wrap('session_check',V3._GraphSession.check)),patch.object(e,'_guard_fixed',timing.wrap('whitened_guard',e._guard_fixed)),patch.object(e._engine,'_unchanged_parents',timing.wrap('parent_guard',e._engine._unchanged_parents)),patch.object(e.adapter,'components',timing.wrap('adapter_components',e.adapter.components)):
                torch.cuda.synchronize();start=time.perf_counter()
                manifest=capture(e,features,noises,task,q,root/'case_00',token['worker_deadline'],check,on_field=tick)
                torch.cuda.synchronize();elapsed=time.perf_counter()-start
            e._guard_fixed(values=True)
            require(fields==1600 and inputs.payload_reads==0 and not any(blocked.values()),'Exact label-free zero-update timing run')
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc));raise
    finally:
        bounded_json(root/'worker_result_v1.json',dict(schema='c010_x2_sampling_profile_worker_v1',origin='actual_one_case_timing_only',protocol_sha256=Q.digest(p),attempt_nonce=token['nonce'],failure=failure,
            fields=fields,AD=0,optimizer_instances=0,updates=0,label_payload_reads=0,blocked_attempts=blocked,capture=manifest,capture_seconds=elapsed,timings=timing.rows,
            timing_semantics='Host elapsed with nested inclusive/exclusive accounting; no per-call GPU sync; full capture endpoints synchronized',
            peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),quality_evaluated=False,queued_actions=[]))


def scorer(p,token,root,check):
    require('torch' not in sys.modules,'Separate raw-array CPU reader')
    import numpy as np
    w=Q.read(root/'worker_result_v1.json');require(w['failure'] is None and w['fields']==1600 and w['protocol_sha256']==Q.digest(p) and w['attempt_nonce']==token['nonce'],'Complete exact timing worker')
    require(not any(w['blocked_attempts'].values()) and all(w[k]==0 for k in ('AD','optimizer_instances','updates','label_payload_reads')),'No forbidden operation')
    new=w['capture']['arrays_binding'];old=p['prior_arrays_binding']
    for b in (new,old):require(file_binding(b['path'])==b,'Raw array source bytes')
    rows=[]
    with np.load(new['path'],allow_pickle=False) as a,np.load(old['path'],allow_pickle=False) as b:
        require(set(a.files)==set(b.files),'Exact raw array members')
        for k in sorted(a.files):
            check();x,y=a[k],b[k];require(x.shape==y.shape and x.dtype==y.dtype,'Same raw shape/type')
            rows.append(dict(name=k,bitwise_equal=x.tobytes()==y.tobytes(),max_abs_difference=float(np.max(np.abs(x.astype(np.float64)-y.astype(np.float64))))))
    equal=all(r['bitwise_equal'] for r in rows)
    bounded_json(root/'CPU_readback_v1.json',dict(status='PROFILE_RAW_ARRAY_BITWISE_PARITY_PASS' if equal else 'PROFILE_RAW_ARRAY_PARITY_STOP',protocol_sha256=Q.digest(p),attempt_nonce=token['nonce'],worker_binding=file_binding(root/'worker_result_v1.json'),arrays=rows,all_bitwise_equal=equal,quality_evaluated=False,labels_read=0))


def stage(p,path,sha,kind):
    token=await_release(path,sha,kind);admit(p,token['launch_scope']);sources(p)
    require(token['protocol_sha256']==Q.digest(p) and token['protocol_file']==p['protocol_file'] and token['limits']==p['limits'],'Exact timing stage')
    root=Path(token['output_dir']);job=WindowsJob(token['job_name'],open_existing=True);guard=LiveResourceGuard(token,job);started=time.monotonic();last=[0.]
    def check():
        now=time.monotonic();require(now<token['worker_deadline'] and not (root/'STOP').exists(),'Timing STOP/deadline')
        if kind=='scorer':require(now-started<p['limits']['CPU_scoring_seconds'],'Timing CPU deadline')
        if now-last[0]>=.25:guard.sample();last[0]=now
        torch=sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():require(torch.cuda.max_memory_allocated()<=p['limits']['GPU_allocated_bytes'] and torch.cuda.max_memory_reserved()<=p['limits']['GPU_reserved_bytes'],'Timing GPU caps')
    try:
        if kind=='worker':worker(p,token,root,check)
        else:scorer(p,token,root,check)
    finally:job.close()


def run(p,output,scope):
    admit(p,scope);sources(p);path=Path(scope['path']);bounded_json(path.with_name(path.name+'.used.json'),dict(protocol_sha256=Q.digest(p),scope=scope,automatic_retry=False))
    def command(mode,path,sha):return python_command(__file__,['--'+mode,'--protocol',p['protocol_file'],'--token',str(path),'--token-sha',sha],venv_root=ROOT/'.venv')
    token=OWN.owned_pair(p,output,command,extra_token=dict(launch_scope=scope));root=Path(token['output_dir']);sources(p)
    w=Q.read(root/'worker_result_v1.json');r=Q.read(root/'CPU_readback_v1.json')
    require(r['worker_binding']==file_binding(root/'worker_result_v1.json'),'Exact independent raw readback')
    complete=dict(status=r['status'],fields=w['fields'],AD=0,updates=0,resources_closed=True,quality_evaluated=False,capture_seconds=w['capture_seconds'],timings=w['timings'],bindings=[file_binding(root/n) for n in ('worker_result_v1.json','CPU_readback_v1.json','lifecycle_v1.json')],queued_actions=[])
    total,logs=output_sizes(root);require(time.monotonic()<token['owner_deadline'] and total+(1<<16)<p['limits']['output_bytes'] and logs<=p['limits']['log_bytes'],'Timing publication budget')
    bounded_json(root/'completion_v1.json',complete);print(dict(status=complete['status'],capture_seconds=w['capture_seconds'],timings=w['timings']),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);g=a.add_mutually_exclusive_group(required=True)
    for n in ('prepare','run','worker','scorer','watchdog'):g.add_argument('--'+n,action='store_true')
    a.add_argument('--protocol',type=Path);a.add_argument('--scope',type=Path);a.add_argument('--out',type=Path);a.add_argument('--token',type=Path);a.add_argument('--token-sha');args=a.parse_args()
    if args.prepare:prepare()
    else:
        p=load(args.protocol)
        if args.run:run(p,args.out,file_binding(args.scope))
        elif args.worker or args.scorer:stage(p,args.token,args.token_sha,'worker' if args.worker else 'scorer')
        else:bounded_json(Path(args.token).parent/'watchdog_receipt_v1.json',watchdog(args.token,args.token_sha))
