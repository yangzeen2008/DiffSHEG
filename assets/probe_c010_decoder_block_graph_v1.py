"""One real reference field and isolated decoder-block graph feasibility only.

No full candidate sampling, labels, AD, optimizer, training or quality. Exactly
one capture attempt, fixed warmup/test/timing counts, no fallback/retry.
"""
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
Q=B.Q
PREVIOUS=ROOT/'logs/c010_inference_guard_v4_real_20261025T103923Z/final_handoff_v1.json'
MODEL=ROOT/'models/transformer.py'


class FieldLimit(Exception):pass


def limits(q):
    result=copy.deepcopy(q['limits']);result.update(owner_seconds=150,worker_seconds=120,watchdog_seconds=135,CPU_scoring_seconds=20,
        output_bytes=8<<20,log_bytes=4<<20,minimum_free_GPU_bytes=8<<30,GPU_allocated_bytes=2<<30,GPU_reserved_bytes=3<<30)
    return result


def load(path):
    path=Path(path).resolve();p=Q.read(path);q=Q.load(B.QUALITY)
    require(p['schema']=='c010_decoder_block_graph_probe_v1' and p['protocol_file']==str(path),'Separate decoder-only graph feasibility protocol')
    require(p['limits']==limits(q) and p['reference_fields']==1 and p['candidate_fields']==0 and p['isolated_block_forward_cap']==38
        and p['capture_attempts']==1 and p['warmups']==3 and p['test_variants']==2 and p['benchmark_repetitions']==32 and p['graph_replay_cap']==34,'Exact one-field/one-capture bounded schedule')
    require(p['AD']==p['updates']==p['optimizer_instances']==p['labels']==0 and p['training_authorized'] is False
        and p['automatic_retry'] is p['automatic_extension'] is p['default_promotion'] is False,'No learning, labels, retries, promotion')
    require(p['quality_protocol_binding']==file_binding(B.QUALITY) and p['predecessor_binding']==file_binding(PREVIOUS)
        and Q.read(PREVIOUS)['status']=='ACTUAL_SAME_CASE_BITWISE_PARITY_WITH_PARTIAL_SPEED_GAIN_NOT_QUALITY','Actual profile and learned-source predecessor')
    B.sources(p);return p


def admit(p,b):
    require(b['bytes']<=65536 and file_binding(b['path'])==b,'Exclusive one isolated decoder scope')
    s=Q.read(b['path']);require(s['source']=='direct_user_message' and s['intent']=='one_reference_field_then_one_decoder_graph_feasibility_no_training_or_quality'
        and s['protocol_sha256']==Q.digest(p) and s['limits']==p['limits'] and s['allow_retry'] is False,'Exact continuation scope')


def prepare():
    import psutil
    q=Q.load(B.QUALITY);Q.sources(q);Q.validate_bound_learning(q);l=limits(q)
    free=int(subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=10).stdout.strip())*(1<<20)
    require(free>=l['minimum_free_GPU_bytes'] and psutil.virtual_memory().available>=l['minimum_available_host_bytes'] and psutil.disk_usage(str(ROOT)).free>=l['minimum_free_output_disk_bytes'],'Separate small-probe resource floors')
    root=ROOT/'logs'/('c010_decoder_graph_probe_real_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'));root.mkdir(exist_ok=False)
    path=root/'probe_protocol_v1.json'
    extras=[file_binding(f) for f in (__file__,B.__file__,B.QUALITY,PREVIOUS,MODEL,ROOT/'.venv/Lib/site-packages/torch/cuda/graphs.py')]
    p=dict(schema='c010_decoder_block_graph_probe_v1',protocol_file=str(path),limits=l,reference_fields=1,candidate_fields=0,isolated_block_forward_cap=38,
        capture_attempts=1,warmups=3,test_variants=2,benchmark_repetitions=32,graph_replay_cap=34,AD=0,updates=0,optimizer_instances=0,labels=0,training_authorized=False,
        quality_protocol_binding=file_binding(B.QUALITY),predecessor_binding=file_binding(PREVIOUS),source_bindings=list({b['path']:b for b in q['source_bindings']+extras}.values()),
        capture_error_mode='global',full_sampler_graph_wrapping=False,original_quality_budgets_unchanged=True,automatic_retry=False,automatic_extension=False,default_promotion=False,queued_actions=[])
    bounded_json(path,p);load(path)
    bounded_json(root/'single_probe_scope_v1.json',dict(source='direct_user_message',user_instruction='继续推进',intent='one_reference_field_then_one_decoder_graph_feasibility_no_training_or_quality',
        accepted_context='Isolate one actual fixed-source decoder block below dynamic parent routing and history guards; original FP32 operations; two fixed input variants and32-repeat local timing only',protocol_sha256=Q.digest(p),limits=l,allow_retry=False))
    bounded_json(root/'prelaunch_resources_v1.json',dict(free_GPU_bytes=free,available_host_bytes=psutil.virtual_memory().available,limits=l))
    print(dict(root=str(root)),flush=True);return root


def worker(p,token,root,check):
    import torch
    import numpy as np
    from unittest.mock import patch
    from utils.c010_x2_quality_capture_v1 import restore_real_endpoint
    from utils.c010_es_bound_inputs import BoundInputs
    from utils.c010_arm_dual_executor import make_noise_schedule,_same_tree
    from assets.measure_c010_e095_fixed_risk_v1 import model_hash
    q=Q.load(B.QUALITY);Q.sources(q);Q.validate_bound_learning(q)
    require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=p['limits']['minimum_free_GPU_bytes'],'Probe CUDA floor')
    torch.cuda.reset_peak_memory_stats();state=dict(reference_fields=0,candidate_fields=0,isolated_block_forwards=0,capture_attempts=0,graph_replay_requests=0,AD=0,updates=0,optimizer_instances=0,labels=0)
    failure=None;hooks=[];arrays={};details={};blocked=dict(AD=0,optimizer=0,labels=0);g=None
    def deny(kind):
        def call(*a,**kw):blocked[kind]+=1;raise ValueError('Forbidden decoder probe operation: '+kind)
        return call
    def clone(v):
        if torch.is_tensor(v):return v.detach().clone()
        if isinstance(v,dict):return {k:clone(x) for k,x in v.items()}
        if isinstance(v,tuple):return tuple(clone(x) for x in v)
        require(v is None or isinstance(v,(str,int,float,bool)),'Explicit bounded tensor input tree');return v
    try:
        with patch.object(torch.autograd,'grad',deny('AD')),patch.object(torch.autograd,'backward',deny('AD')),patch.object(torch.Tensor,'backward',deny('AD')),patch.object(torch.optim.Optimizer,'__init__',deny('optimizer')),patch.object(BoundInputs,'_label',deny('labels')):
            e,_=restore_real_endpoint(q,q['cases'][0]['scheme'],check)
            inputs=BoundInputs(q,check_budget=check,read_receipt=deny('labels'));features,_=inputs.conditions(q['data']['development'][0],device=e._engine.device)
            noise=make_noise_schedule(1,q['cases'][0]['identity']['seed'],device=e._engine.device)
            block=e.reference.encoder_exp.temporal_decoder_blocks[0]
            require(type(block).__name__ in ('LinearTemporalDiffusionTransformerLayer','LinearTemporalDiffusionTransformerLayer_2')
                and not block._forward_hooks and not block._forward_pre_hooks and not block.training,'Exact isolated original eval decoder block')
            captured=[]
            def record(module,args,kwargs,out):captured.append((clone(args),clone(kwargs),out.detach().clone()))
            def tick(branch):
                def call(module,args):
                    check()
                    if sum(state[k] for k in ('reference_fields','candidate_fields'))==1:raise FieldLimit('Declared one-reference-field input capture complete')
                    require(branch=='reference','Reference runs first');state['reference_fields']+=1
                return call
            with e.graph_session(deadline_monotonic=token['worker_deadline'],cancelled=lambda:(check() or False)) as session:
                hooks=[e.reference.register_forward_pre_hook(tick('reference')),e.candidate.register_forward_pre_hook(tick('candidate')),block.register_forward_hook(record,with_kwargs=True)]
                try:session.run(features,noise,build_graph=False)
                except FieldLimit:pass
                finally:
                    for h in hooks:h.remove()
                    hooks=[]
            require(len(captured)==1 and state['reference_fields']==1 and state['candidate_fields']==0,'One actual first-reference decoder input/output')
            args,kwargs,actual=captured.pop();saved_options=copy.deepcopy(vars(block.opt));e._guard_fixed(values=True)
            # The selected decoder forward reads static architecture options,
            # not the parent's temporary expression/gesture route flags.
            details.update(block_class=type(block).__name__,block_path='reference.encoder_exp.temporal_decoder_blocks.0',captured_from_original_field=True,
                input_shapes=[list(x.shape) if torch.is_tensor(x) else None for x in args],reference_model_state_sha256=model_hash(e.reference))
            def block_call(a,k):
                check();require(state['isolated_block_forwards']<p['isolated_block_forward_cap'],'Isolated block call cap');state['isolated_block_forwards']+=1
                return block(*a,**k)
            static_args=clone(args);static_kwargs=clone(kwargs)
            stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(p['warmups']):block_call(static_args,static_kwargs)
            torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize();check()
            # No resource scanner, item(), host timer or Python tensor-value
            # check runs inside the graph capture. All stage guards stay outside.
            state['capture_attempts']+=1;state['isolated_block_forwards']+=1;g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=stream,capture_error_mode=p['capture_error_mode']):static_output=block(*static_args,**static_kwargs)
            torch.cuda.synchronize();check()
            variants=[]
            for variant in range(p['test_variants']):
                a=clone(args);k=clone(kwargs)
                if variant:a=(a[0]+torch.full_like(a[0],0.001),*a[1:])
                expected=block_call(a,k)
                # Input tensor positions and pointers remain fixed for replay.
                for dst,src in zip(static_args,a):
                    if torch.is_tensor(dst):dst.copy_(src)
                for key in static_kwargs:
                    if torch.is_tensor(static_kwargs[key]):static_kwargs[key].copy_(k[key])
                g.replay();state['graph_replay_requests']+=1;torch.cuda.synchronize();check()
                arrays[f'variant_{variant}_eager']=expected.cpu().numpy().copy();arrays[f'variant_{variant}_graph']=static_output.cpu().numpy().copy()
                variants.append(dict(index=variant,bitwise_equal=arrays[f'variant_{variant}_eager'].tobytes()==arrays[f'variant_{variant}_graph'].tobytes()))
            arrays['actual_field_block_output']=actual.cpu().numpy().copy()
            details['actual_vs_eager_bitwise_equal']=arrays['actual_field_block_output'].tobytes()==arrays['variant_0_eager'].tobytes()
            require(details['actual_vs_eager_bitwise_equal'] and all(v['bitwise_equal'] for v in variants),'Original field, isolated eager and graph parity before local timing')
            # Both local timings use the same final input and endpoint sync.
            torch.cuda.synchronize();started=time.perf_counter()
            for _ in range(p['benchmark_repetitions']):last=block_call(static_args,static_kwargs)
            torch.cuda.synchronize();eager_seconds=time.perf_counter()-started
            check();started=time.perf_counter()
            for _ in range(p['benchmark_repetitions']):
                check();require(state['graph_replay_requests']<p['graph_replay_cap'],'Graph replay request cap');g.replay();state['graph_replay_requests']+=1
            torch.cuda.synchronize();graph_seconds=time.perf_counter()-started
            require(torch.equal(last,static_output),'Final local benchmark output unchanged')
            require(state['isolated_block_forwards']==38 and state['graph_replay_requests']==34 and state['capture_attempts']==1,'Exact fixed local schedule')
            require(_same_tree(vars(block.opt),saved_options) and not any(blocked.values()) and inputs.payload_reads==0,'No option/label/forbidden-operation change')
            e._guard_fixed(values=True);require(model_hash(e.reference)==model_hash(e.candidate)==q['parent']['expected_model_state_sha256_from_archive'],'Both parent states unchanged')
            details.update(variants=variants,eager32_seconds=eager_seconds,graph32_seconds=graph_seconds,local_speed_ratio=eager_seconds/graph_seconds,
                local_benchmark_scope='One decoder block, one non-interleaved32-call comparison, both with per-call budget checks and endpoint sync; not complete sampler speed',
                runtime_version=torch.__version__,full_sampler_graph_wrapping=False)
            with (root/'block_arrays_v1.npz').open('xb') as f:np.savez(f,**arrays)
            details['arrays_binding']=file_binding(root/'block_arrays_v1.npz');check()
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc));raise
    finally:
        for h in hooks:h.remove()
        bounded_json(root/'worker_result_v1.json',dict(schema='c010_decoder_graph_worker_v1',protocol_sha256=Q.digest(p),attempt_nonce=token['nonce'],failure=failure,**state,details=details,blocked_attempts=blocked,
            quality_evaluated=False,partial_outputs_scoreable=False,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),queued_actions=[]))


def scorer(p,token,root,check):
    require('torch' not in sys.modules,'Independent CPU raw block reader')
    import numpy as np
    w=Q.read(root/'worker_result_v1.json');require(w['failure'] is None and w['protocol_sha256']==Q.digest(p) and w['attempt_nonce']==token['nonce'],'Exact complete decoder probe')
    require(w['reference_fields']==1 and w['candidate_fields']==0 and w['isolated_block_forwards']==38 and w['graph_replay_requests']==34 and w['capture_attempts']==1,'Actual exact one-field local schedule')
    require(all(w[k]==0 for k in ('AD','updates','optimizer_instances','labels')) and not any(w['blocked_attempts'].values()),'No learning/labels')
    b=w['details']['arrays_binding'];require(file_binding(b['path'])==b,'Exact graph/eager output bytes')
    comparisons=[]
    with np.load(b['path'],allow_pickle=False) as a:
        require(set(a.files)=={'actual_field_block_output','variant_0_eager','variant_0_graph','variant_1_eager','variant_1_graph'},'Exact local array members')
        for left,right in (('actual_field_block_output','variant_0_eager'),('variant_0_eager','variant_0_graph'),('variant_1_eager','variant_1_graph')):
            check();x,y=a[left],a[right];require(x.shape==y.shape and x.dtype==y.dtype and np.isfinite(x).all() and np.isfinite(y).all(),'Finite original block output types')
            comparisons.append(dict(left=left,right=right,bitwise_equal=x.tobytes()==y.tobytes()))
    require(all(c['bitwise_equal'] for c in comparisons),'Independent exact graph/eager parity')
    bounded_json(root/'CPU_readback_v1.json',dict(status='ONE_DECODER_GRAPH_RAW_PARITY_PASS_NOT_SAMPLER_OR_QUALITY',protocol_sha256=Q.digest(p),attempt_nonce=token['nonce'],worker_binding=file_binding(root/'worker_result_v1.json'),comparisons=comparisons,labels_read=0,quality_evaluated=False))


def stage(p,path,sha,kind):
    from unittest.mock import patch
    with patch.object(B,'admit',admit),patch.object(B,'worker',worker),patch.object(B,'scorer',scorer):B.stage(p,path,sha,kind)


def run(p,output,scope):
    admit(p,scope);B.sources(p);path=Path(scope['path']);bounded_json(path.with_name(path.name+'.used.json'),dict(protocol_sha256=Q.digest(p),scope=scope,automatic_retry=False))
    def command(mode,path,sha):return python_command(__file__,['--'+mode,'--protocol',p['protocol_file'],'--token',str(path),'--token-sha',sha],venv_root=ROOT/'.venv')
    token=B.OWN.owned_pair(p,output,command,extra_token=dict(launch_scope=scope));root=Path(token['output_dir']);B.sources(p)
    w=Q.read(root/'worker_result_v1.json');r=Q.read(root/'CPU_readback_v1.json');require(r['worker_binding']==file_binding(root/'worker_result_v1.json'),'Exact independent CPU block reader')
    c=dict(schema='c010_decoder_graph_completion_v1',status=r['status'],reference_fields=1,candidate_fields=0,isolated_block_forwards=38,graph_replays=34,updates=0,AD=0,resources_closed=True,quality_evaluated=False,
        full_sampler_graph_wrapping=False,default_promotion=False,local_speed_ratio=w['details']['local_speed_ratio'],bindings=[file_binding(root/n) for n in ('worker_result_v1.json','block_arrays_v1.npz','CPU_readback_v1.json','lifecycle_v1.json')],queued_actions=[])
    total,logs=output_sizes(root);require(total+(1<<16)<p['limits']['output_bytes'] and logs<p['limits']['log_bytes'] and time.monotonic()<token['owner_deadline'],'Probe final publication bound')
    bounded_json(root/'completion_v1.json',c);print(dict(status=c['status'],details=w['details']),flush=True)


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
