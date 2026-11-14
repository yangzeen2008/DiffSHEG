"""One fixed-source real ES pair with zero updates, never a training launcher.

Preparation/audit do not load Torch/checkpoints/label content. The single owned
worker runs two complete E9 pairs, endpoint derivatives and one small-head VJP.
No optimizer, retry, development sweep, seed search or quality promotion.
"""
from pathlib import Path
import argparse
import ast
import copy
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT = ROOT/'logs/c010_conditional_endpoint_real_pair_20261025'
DATA = ROOT/'logs/c010_arm_opened_bank_adapter_20261024/export_v3'
OLD = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1'
HISTORY = ROOT/'logs/c010_arm_eight_update_screen_20261025/actual_run/runtime_protocol_v1.json'
PYTHON = ROOT/'.venv/Scripts/python.exe'
PAIR_SEED = 251025


def require(ok,message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text('utf8'))


def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)


def binding(path):
    path=Path(path); h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
    return dict(path=str(path),bytes=path.stat().st_size,sha256=h.hexdigest())


def bound(item):
    now=binding(item['path'])
    require(now['bytes']==item['bytes'] and now['sha256']==item['sha256'],'Bound file changed: '+item['path'])


def prepare():
    OUT.mkdir(exist_ok=False)
    old=read(HISTORY); p=old['fixed_spec']; source=p['data']['train'][0]
    require(source['clip']=='1_wayne_0_16_16' and source['window_indices']==[2120,2121,2122,2123], 'First prior opened training source only')
    gen=read(DATA/'generation/manifest_v1.json'); score=read(DATA/'scoring/manifest_v1.json')
    row=next(v for v in gen['chains'] if v['clip']==source['clip'])
    label=next(v for v in score['cases'] if v['identity']['clip']==source['clip'])
    require(row['role']==label['role']=='residual_training' and row['window_indices']==source['window_indices'], 'Opened training metadata only')
    old_bindings={str(Path(b['path'])):b for b in old['input_bindings']}
    for path in (DATA/'generation/manifest_v1.json',DATA/'scoring/manifest_v1.json',DATA/'generation'/row['features']['path'],OLD/'config.json',OLD/'protocol.json',OLD/'source_snapshot.zip'):
        bound(old_bindings[str(path)])
    # Label binding is copied from already bound metadata. Its content is NOT
    # hashed/opened until the callback after both generation returns.
    label_binding=dict(path=str(DATA/'scoring'/label['path']),bytes=label['bytes'],sha256=label['sha256'])
    files=[Path(__file__),HISTORY,DATA/'generation/manifest_v1.json',DATA/'scoring/manifest_v1.json',
           DATA/'generation'/row['features']['path'],OLD/'config.json',OLD/'protocol.json',OLD/'source_snapshot.zip',
           ROOT/'utils/c010_conditional_endpoint_pair.py',ROOT/'utils/c010_conditional_energy_score.py',
           ROOT/'utils/c010_arm_dual_executor.py',ROOT/'utils/rollout_stage0.py',ROOT/'utils/window_stitching.py',
           ROOT/'utils/c010_arm_opened_bank_adapter.py',ROOT/'utils/c010_arm_screen_gate.py',
           ROOT/'datasets/rotation_converter.py',ROOT/'datasets/beat_bvh_layout.py',
           ROOT/'models/transformer.py',ROOT/'models/flow_matching.py',
           ROOT/'assets/e580_paired_recipe_methods_v1.py',ROOT/'assets/measure_c010_e095_fixed_risk_v1.py',
           ROOT/'logs/c010_conditional_endpoint_pair_20261025/corrected_v2/verification_result_v1.json']
    checkpoint=ROOT/p['parent']['checkpoint']
    plan=dict(schema='c010_real_conditional_pair_zero_update_v1',
        scope='One first-opened-training-source pair; two full cold-start dual runs and one small-head derivative, zero updates',
        human_scope='Continue after synthetic pair assembly; bounded zero-update validation, not additional training',
        source_identity={k:source[k] for k in ('clip','source_speaker_id','window_indices')},
        feature_lookup_seed=source['noise_seed'],pair_seed=PAIR_SEED,
        label_identity=label['identity'],label_binding=label_binding,label_content_reads_before_generation=0,
        parent=dict(path=str(checkpoint),sha256=p['parent']['expected_checkpoint_sha256_from_archive'],
                    state_sha256=p['parent']['expected_model_state_sha256_from_archive']),
        residual='34392 parameters; original local seed241024 and zero last affine; do not restore failed learned head',
        limits=dict(total_field_calls=4800,forward_field_calls=3200,rematerialization_field_calls=1600,
                    worker_seconds=600,watchdog_seconds=660,owner_seconds=900,
                    worker_RSS_bytes=8<<30,GPU_allocated_bytes=6<<30,GPU_reserved_bytes=8<<30,
                    minimum_host_available_bytes=12<<30,minimum_GPU_free_bytes=9<<30,
                    output_bytes=32<<20,log_bytes=8<<20),
        derivative='Two endpoint tensor gradients without model recompute, then one shared small-head VJP; no parent VJP',
        output_policy='Retain two normalized generated/reference endpoints plus small-head derivative for reuse; no new quality scores or model checkpoint',
        optimizer_instances=0,optimizer_updates=0,automatic_retries=0,automatic_followups=0,
        development_or_sealed_outputs_allowed=False,new_training_admission=False,queued_actions=[],
        input_bindings=[binding(path) for path in files])
    save('frozen_protocol_v1.json',plan)
    print(json.dumps(dict(status='REAL_PAIR_PROTOCOL_PREPARED_NO_MODEL_OR_LABEL_CONTENT_READ',maximum_field_calls=4800,worker_seconds=600)))


def audit():
    plan=read(OUT/'frozen_protocol_v1.json')
    for item in plan['input_bindings']:bound(item)
    source=Path(__file__).read_text('utf8'); tree=ast.parse(source)
    calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call)]
    prohibited=[n.func.attr for n in calls if isinstance(n.func,ast.Attribute) and n.func.attr in ('step','backward','load_optimizer_state','zero_grad')]
    require(not prohibited,'No optimizer/update/backward-buffer API may appear in this runner')
    require(not any(isinstance(n.func,ast.Attribute) and n.func.attr in ('Adam','AdamW','SGD') for n in calls),'No optimizer construction')
    previous=read(ROOT/'logs/c010_conditional_endpoint_pair_20261025/corrected_v2/verification_result_v1.json')
    require(previous['tests_run']==16 and previous['errors']==previous['failures']==0,'Completed new assembly checks required')
    require(plan['limits']['total_field_calls']==2*(800+800+800) and plan['optimizer_updates']==0,'Single pair exact budget')
    require(not any(n.split('.')[0] in ('torch','models','datasets','trainers') for n in sys.modules),'Audit must not import frameworks/models/data')
    result=dict(status='CPU_REAL_PAIR_RUNNER_AUDIT_PASS',frozen_protocol_sha256=binding(OUT/'frozen_protocol_v1.json')['sha256'],
        source_bindings_pass=True,no_optimizer_or_parameter_update_calls=True,
        prior_new_assembly_checks_reused=16,old_tests_rerun=False,
        real_model_calls=0,checkpoint_content_reads=0,label_content_reads=0,training_admission=False)
    save('cpu_audit_v1.json',result); print(json.dumps(result))


def worker():
    import gc
    import psutil
    import types
    import numpy as np
    import torch
    began=time.monotonic(); plan=read(OUT/'frozen_protocol_v1.json'); limits=plan['limits']; token=read(OUT/'owner_token_v1.json')
    require(os.environ.get('C010_ES_PAIR_NONCE')==token['nonce']
            and any(p.pid==token['pid'] and p.create_time()==token['create_time'] for p in psutil.Process().parents()), 'Original bound live owner required')
    calls=0; label_reads=0; peak_rss=0; phase='initializing'; hooks=[]; pair=None; executor=None; reference=None; candidate=None
    endpoints=None; gradient=None; output_grads=None; features=None; state_ok=False; head_ok=False; verified=False; failure=None; result=None
    stream=(OUT/'actual_fields_v1.jsonl').open('x',encoding='utf8',buffering=1)
    def budget():
        nonlocal peak_rss
        info=psutil.Process().memory_info(); peak_rss=max(peak_rss,info.rss,getattr(info,'peak_wset',0))
        require(time.monotonic()<token['worker_deadline'] and not (OUT/'STOP').exists(),'Worker deadline or STOP')
        require(peak_rss<=limits['worker_RSS_bytes'],'Worker host memory cap')
        if torch.cuda.is_initialized():
            require(torch.cuda.max_memory_allocated()<=limits['GPU_allocated_bytes']
                    and torch.cuda.max_memory_reserved()<=limits['GPU_reserved_bytes'],'CUDA memory caps')
        require(calls<=limits['total_field_calls'],'Whole-pair field call cap')
    def field(module,args):
        nonlocal calls
        budget(); require(calls<limits['total_field_calls'],'No extra field call or retry allowed');calls+=1
        stream.write(json.dumps(dict(call=calls,phase=phase,owner_elapsed=time.monotonic()-token['start']))+'\n')
    try:
        for item in plan['input_bindings']:bound(item)
        budget()
        require(psutil.virtual_memory().available>=limits['minimum_host_available_bytes'],'Host available-memory prerequisite')
        require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=limits['minimum_GPU_free_bytes'],'GPU free-memory prerequisite')
        torch.set_num_threads(4);torch.set_grad_enabled(False)
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.use_deterministic_algorithms(True)
        from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves
        route_dataset_leaves()
        from models.transformer import UniDiffuser
        from utils.c010_arm_dual_executor import ArmDualTrajectoryExecutor
        from utils.c010_arm_opened_bank_adapter import load_feature_windows
        from utils.c010_conditional_endpoint_pair import generate_conditional_endpoint_pair
        from assets.measure_c010_e095_fixed_risk_v1 import model_hash
        require(binding(plan['parent']['path'])['sha256']==plan['parent']['sha256'],'Exact original E9 checkpoint file')
        opt=types.SimpleNamespace(**read(OLD/'config.json'));opt.device=torch.device('cuda:0')
        reference=UniDiffuser(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,aud_latent_dim=opt.audio_latent_dim,
            style_dim=opt.style_dim,num_frames=opt.n_poses,num_layers=opt.num_layers,latent_dim=opt.latent_dim,
            no_clip=opt.no_clip,no_eff=opt.no_eff,pe_type=opt.PE)
        saved=torch.load(str(plan['parent']['path']),map_location='cpu',mmap=True,weights_only=False)
        reference.load_state_dict(saved['encoder'],strict=True);del saved
        candidate=copy.deepcopy(reference);reference.to(opt.device);candidate.to(opt.device)
        executor=ArmDualTrajectoryExecutor(reference,candidate)
        require(model_hash(reference)==model_hash(candidate)==plan['parent']['state_sha256'],'Exact equal E9 parent states')
        verified=True
        require(sum(p.numel() for p in executor.residual.parameters())==34392,'Original fixed-size small head')
        before={k:v.detach().clone() for k,v in executor.residual.state_dict().items()}
        require(torch.count_nonzero(executor.residual.layers[-1].weight)==torch.count_nonzero(executor.residual.layers[-1].bias)==0,'Original zero-affine head only')
        features,identity=load_feature_windows(DATA/'generation',plan['source_identity']['clip'],plan['feature_lookup_seed'],device=opt.device)
        require({k:identity[k] for k in plan['source_identity']}==plan['source_identity'],'Fixed source condition')
        def load_labels():
            nonlocal label_reads
            budget();require(calls==3200 and label_reads==0,'Exactly two generation returns before sole label read')
            label_reads+=1
            item=plan['label_binding']; path=Path(item['path']); raw=path.read_bytes()
            require(len(raw)==item['bytes'] and hashlib.sha256(raw).hexdigest()==item['sha256'],'Post-generation label binding')
            labels=json.loads(raw.decode('utf8'))
            require(labels['identity']==plan['label_identity'],'Original selected label identity')
            save('label_read_receipt_v1.json',dict(field_calls_at_read=calls,content_read_count=label_reads,after_both_complete_generations=True))
            return labels
        hooks=[reference.register_forward_pre_hook(field),candidate.register_forward_pre_hook(field)]
        phase='two_complete_generations'
        pair=generate_conditional_endpoint_pair(executor,features,source_identity=plan['source_identity'],pair_seed=plan['pair_seed'],
            load_labels=load_labels,deadline_monotonic=token['worker_deadline'],cancelled=lambda:(budget() or False))
        require(calls==3200 and label_reads==1,'Complete fixed paired forward count')
        require(all(torch.equal(r['reference_committed'],r['candidate_committed']) for r in pair.rollouts),'Unmodified zero-head equality to each own reference')
        require(not torch.equal(pair.rollouts[0]['candidate_committed'],pair.rollouts[1]['candidate_committed']),'Distinct pair outputs')
        phase='endpoint_derivatives_without_model_recompute'
        with torch.enable_grad():
            output_grads=torch.autograd.grad(pair.terms.score,tuple(r['candidate_committed'] for r in pair.rollouts),retain_graph=True)
        require(calls==3200 and all(torch.isfinite(g).all() and g.norm()>0 for g in output_grads),'Both finite endpoint paths without field calls')
        endpoint_norms=[float(g.double().norm().cpu()) for g in output_grads]
        del output_grads;output_grads=None
        phase='one_shared_small_head_derivative'
        with torch.enable_grad():gradient=pair.head_gradients()
        budget();require(calls==4800,'Exactly1600 candidate rematerialization calls')
        require(gradient['gradient_L2']>0,'Finite nonzero real combined small-head derivative')
        head_ok=all(torch.equal(v,before[k]) for k,v in executor.residual.state_dict().items())
        require(head_ok and all(p.grad is None for p in executor.residual.parameters()),'No small-head state or grad-buffer writes')
        state_ok=model_hash(reference)==model_hash(candidate)==plan['parent']['state_sha256']
        require(state_ok,'Original parents unchanged after both graphs')
        arrays={f'{branch}_{i+1}':r[branch+'_committed'].detach().cpu().numpy().copy()
                for i,r in enumerate(pair.rollouts) for branch in ('reference','candidate')}
        with (OUT/'pair_endpoints_v1.npz').open('xb') as f:np.savez(f,**arrays)
        del arrays
        with (OUT/'small_head_derivative_v1.npz').open('xb') as f:
            np.savez(f,**{name:g.cpu().numpy() for (name,_),g in zip(executor.residual.named_parameters(),gradient['gradients'])})
        details=[dict(name=name,norm=float(g.double().norm().cpu()),nonzero=int(torch.count_nonzero(g).cpu()))
                 for (name,_),g in zip(executor.residual.named_parameters(),gradient['gradients'])]
        save('real_pair_measurement_v1.json',dict(status='REAL_E9_PAIRED_ENDPOINT_AND_HEAD_DERIVATIVE_COMPLETE',
            source_identity=plan['source_identity'],pair_seed=plan['pair_seed'],loss=float(pair.terms.score.detach().cpu()),
            attraction=float(pair.terms.attraction.detach().cpu()),repulsion=float(pair.terms.repulsion.detach().cpu()),
            endpoint_derivative_norms=endpoint_norms,small_head_derivative_L2=gradient['gradient_L2'],per_parameter=details,
            forward_calls=3200,recompute_calls=1600,actual_field_calls=calls,counts_by_draw=gradient['counts_live'],
            pair_receipt=pair.receipt,parent_states_unchanged=state_ok,small_head_unchanged=head_ok,
            zero_head_each_draw_equals_own_reference=True,optimizer_updates=0,
            real_quality_evaluated=False,training_admission=False))
        result='REAL_PAIR_ZERO_UPDATE_EXECUTION_PASS_NOT_QUALITY_OR_TRAINING_ADMISSION'
    except BaseException as exc:
        failure=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc(),phase=phase,calls=calls)
        save('worker_failure_v1.json',failure)
        result='REAL_PAIR_RUNTIME_STOP_NO_RETRY'
    finally:
        for hook in hooks:hook.remove()
        stream.close()
        peak_alloc=torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else 0
        peak_reserved=torch.cuda.max_memory_reserved() if torch.cuda.is_initialized() else 0
        pair=gradient=features=executor=reference=candidate=output_grads=None
        gc.collect()
        if torch.cuda.is_initialized():torch.cuda.empty_cache()
        save('worker_result_v1.json',dict(status=result,actual_field_calls=calls,label_content_reads=label_reads,
            optimizer_instances=0,optimizer_updates=0,parent_checkpoint_verified=verified,
            parent_states_unchanged=state_ok,small_head_unchanged=head_ok,
            peak_GPU_allocated_bytes=peak_alloc,peak_GPU_reserved_bytes=peak_reserved,peak_worker_RSS_bytes=peak_rss,
            worker_seconds=time.monotonic()-began,failure=failure,automatic_retry=False,queued_actions=[]))


def run():
    import psutil
    plan=read(OUT/'frozen_protocol_v1.json'); audit_result=read(OUT/'cpu_audit_v1.json')
    require(audit_result['status']=='CPU_REAL_PAIR_RUNNER_AUDIT_PASS'
            and audit_result['frozen_protocol_sha256']==binding(OUT/'frozen_protocol_v1.json')['sha256'],'Bound CPU audit required')
    for item in plan['input_bindings']:bound(item)
    require(not (OUT/'owner_token_v1.json').exists(),'One actual attempt only; no automatic retry')
    start=time.monotonic(); limits=plan['limits']
    token=dict(pid=os.getpid(),create_time=psutil.Process().create_time(),nonce=os.urandom(24).hex(),start=start,
               worker_deadline=start+limits['worker_seconds'],watchdog_deadline=start+limits['watchdog_seconds'])
    save('owner_token_v1.json',token)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',C010_ES_PAIR_NONCE=token['nonce'])
    tracked={};peak=0;stop=None
    with (OUT/'worker_stdout.txt').open('x',encoding='utf8') as stdout,(OUT/'worker_stderr.txt').open('x',encoding='utf8') as stderr:
        child=subprocess.Popen([str(PYTHON),'-B','-X','utf8',str(Path(__file__).resolve()),'--worker'],cwd=ROOT,env=env,stdout=stdout,stderr=stderr,
                               creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        save('worker_identity_v1.json',dict(pid=child.pid,owner_pid=os.getpid()))
        while child.poll() is None:
            try:
                tree=[psutil.Process(child.pid)]+psutil.Process(child.pid).children(recursive=True)
                rss=0
                for p in tree:tracked[p.pid]=p.create_time();rss+=p.memory_info().rss
                peak=max(peak,rss)
                size=sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())
                logs=sum(p.stat().st_size for p in OUT.iterdir() if p.is_file() and p.suffix in ('.txt','.jsonl'))
                if time.monotonic()>token['watchdog_deadline'] or rss>limits['worker_RSS_bytes'] or size>limits['output_bytes'] or logs>limits['log_bytes'] or (OUT/'STOP').exists():
                    stop='OWNED_DEADLINE_MEMORY_OUTPUT_OR_STOP'
                    for p in reversed(tree):
                        try:p.kill()
                        except psutil.Error:pass
                    break
            except psutil.NoSuchProcess:pass
            time.sleep(.25)
        child.wait(timeout=20)
    alive=[]
    for pid,created in tracked.items():
        try:
            if psutil.Process(pid).create_time()==created and psutil.Process(pid).is_running():alive.append(pid)
        except psutil.NoSuchProcess:pass
    worker_result=read(OUT/'worker_result_v1.json') if (OUT/'worker_result_v1.json').exists() else dict(status='WORKER_RESULT_MISSING',actual_field_calls=None)
    result=dict(status=worker_result['status'] if not stop and child.returncode==0 and not alive else 'OWNED_REAL_PAIR_STOP',
        worker_exit_code=child.returncode,stop_reason=stop,resources_closed=not alive,remaining_PIDs=alive,
        owner_seconds=time.monotonic()-start,peak_tree_RSS_bytes=peak,
        actual_field_calls=worker_result['actual_field_calls'],optimizer_updates=0,
        training_admission=False,real_quality_evaluated=False,automatic_retry=False,queued_actions=[])
    save('owner_receipt_v1.json',result);print(json.dumps(result))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    for option in ('prepare','audit','run','worker'):group.add_argument('--'+option,action='store_true')
    args=parser.parse_args()
    if args.prepare:prepare()
    elif args.audit:audit()
    elif args.run:run()
    else:worker()
