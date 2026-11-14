"""One W544 TRAIN-source own-history rollout and five parameter VJPs, zero updates.

Existing graph_session, restore, native owner/Job/watchdog and resource scanner
are reused. No optimizer, parameter perturbation, coefficient search or retry.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import require,bounded_json,file_binding,make_token,python_command,await_release,WindowsJob,supervise_stage,watchdog,Identity
from utils.c010_pinned_output_scan_v2 import FastCompletedSampleGuard as Guard
from utils import c010_W544_quality_contract_v1 as Q
from utils.c010_forearm_range_label_contract_v1 import checked_training_binding
DEFAULT=ROOT/'logs/c010_forearm_range_parameter_runtime_v4_20261026/disabled_protocol_v4.json'
OLDQ=ROOT/'logs/c010_W544_quality_real_20261025T181929Z/enabled_protocol_v1.json'
CPU=ROOT/'logs/c010_forearm_range_live_CPU_20261026/CPU_result_v1.json'
LABEL_CPU=ROOT/'logs/c010_forearm_range_label_repair_20261026/CPU_result_v1.json'
CONTEXT_CPU=ROOT/'logs/c010_forearm_range_grad_context_CPU_20261026/CPU_result_v1.json'
PREVIOUS=ROOT/'logs/c010_forearm_range_parameter_v3_real_20261025T204925Z/actual_run'
FLAGS=('execution_enabled','execution_ready')
OBS=('range','jerk_left','jerk_right','jerk_right_hand','arm_pose')
read=lambda path:json.loads(Path(path).read_text(encoding='utf-8'))
digest=lambda p:hashlib.sha256(json.dumps(p,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def build(path):
    q=Q.load(OLDQ);cpu=read(CPU)
    context=read(CONTEXT_CPU);require(context['check_count']==16 and context['status']=='EXPLICIT_GRAD_SCOPE_CPU16_PASS_NOT_MODEL_PARAMETER_VJP','Explicit loader-disabled context regression')
    lc=read(LABEL_CPU);require(lc['check_count']==7 and file_binding(lc['source_binding']['path'])==lc['source_binding'],'New label-metadata regression CPU7')
    require(cpu['status']=='NEW_LIVE_RANGE_ENDPOINT_MATH_CPU_PASS_NOT_MODEL_VJP' and cpu['check_count']==15,'New live range CPU evidence')
    require(file_binding(cpu['source_binding']['path'])==cpu['source_binding'],'New math source remains CPU-verified')
    t=read(ROOT/'logs/c010_W32_plus512_pinned_real_20261025T175845Z/enabled_protocol_v6.json')
    candidate=read(t['original_candidate_binding']['path']);source=copy.deepcopy(candidate['training_source_metadata'][0])
    require(source['clip']=='1_wayne_0_16_16' and source['window_indices']==[2120,2121,2122,2123],'One first original TRAIN source, fixed without selection')
    label=next(b for b in source['label_bindings_copied_from_manifest'] if b['identity']['seed']==source['noise_seed'])
    checked_training_binding(label,source)  # metadata only, before any model/resource/child
    p=dict(schema='c010_forearm_range_parameter_protocol_v1',protocol_file=str(Path(path).resolve()),execution_enabled=False,execution_ready=False,
        training_authorized=False,parameter_updates_permitted=False,optimizer_instances=0,updates=0,
        source=source,label_binding=label,noise_seed=source['noise_seed'],quality_protocol_binding=file_binding(OLDQ),endpoint=q['endpoint'],
        same_point_generation_binding=read(PREVIOUS/'generation_receipt_v1.json')['generated_binding'],
        model_VJPs=5,field_cap=5600,forward_fields=1600,rematerialization_field_cap=4000,observables=list(OBS),
        expected_per_VJP_reference_fields=0,expected_per_VJP_candidate_fields=800,
        interpretation='One local parameter direction, not finite-update quality or target rejection. Full/DC-only/AC-only directions are algebraic readouts, never applied.',
        loss_coefficient=None,automatic_retry=False,automatic_extension=False,default_promotion=False,queued_actions=[],
        limits=dict(worker_seconds=600,watchdog_seconds=660,owner_seconds=720,CPU_scoring_seconds=60,
            worker_RSS_bytes=8<<30,GPU_allocated_bytes=6<<30,GPU_reserved_bytes=8<<30,
            minimum_available_host_bytes=12<<30,minimum_free_GPU_bytes=9<<30,minimum_free_output_disk_bytes=1<<30,
            output_bytes=64<<20,log_bytes=8<<20))
    paths=[__file__,ROOT/'utils/c010_forearm_cross_range_torch_v1.py',CPU,LABEL_CPU,CONTEXT_CPU,PREVIOUS/'generation_receipt_v1.json',
        read(PREVIOUS/'generation_receipt_v1.json')['generated_binding']['path'],ROOT/'assets/verify_c010_range_grad_context_v1.py',
        ROOT/'utils/c010_forearm_range_label_contract_v1.py',ROOT/'utils/c010_forearm_cross_range_numpy_v1.py',
        ROOT/'logs/c010_forearm_cross_range_design_20261026/final_handoff_v1.json',
        ROOT/'logs/c010_forearm_cross_range_design_20261026/frozen_design_v1.json',
        ROOT/'utils/c010_pinned_output_scan_v2.py',ROOT/'utils/c010_es_owned_process.py',
        ROOT/'utils/c010_whitened_arm_executor_v3.py',ROOT/'utils/c010_W544_quality_capture_v1.py']
    p['source_bindings']=list({b['path']:b for b in q['source_bindings']+[file_binding(x) for x in paths]+[t['original_candidate_binding'],p['quality_protocol_binding']]}.values())
    return p


def load(path=DEFAULT):
    p=read(path);expected=build(path)
    require(set(p)==set(expected) and all(p[k]==v for k,v in expected.items() if k not in FLAGS),'Exact fixed one-source derivative protocol')
    require(all(type(p[k]) is bool for k in FLAGS),'Typed new execution flags')
    for b in p['source_bindings']:require(file_binding(b['path'])==b,'Frozen derivative source bytes')
    return p


def admit(p,scope):
    require(all(p[k] is True for k in FLAGS),'Parameter diagnostic disabled before resources/model/child')
    require(p==load(p['protocol_file']) and file_binding(scope['path'])==scope,'Exact saved protocol and separate scope')
    s=read(scope['path']);require(s['schema']=='c010_forearm_range_parameter_start_v1' and s['source']=='direct_user_message' and bool(s['user_instruction'])
        and s['intent']=='one_W544_first_train_source_range_parameter_direction_zero_update'
        and s['protocol_sha256']==digest(p) and s['fields']==5600 and s['model_VJPs']==5 and s['updates']==0
        and s['limits']==p['limits'] and s['allow_retry'] is s['allow_extension'] is False,'One named bounded parameter diagnostic only')


def worker(p,token,check):
    import numpy as np
    import torch
    from unittest.mock import patch
    from utils.c010_W544_quality_capture_v1 import restore_real_endpoint
    from utils.c010_es_bound_inputs import BoundInputs
    from utils.c010_arm_dual_executor import make_noise_schedule
    from utils.c010_arm_zero_update_pipeline import _tree_hash
    from utils.c010_conditional_endpoint_pair import _verify_rollout
    from utils import c010_forearm_cross_range_torch_v1 as L
    from assets.measure_c010_e095_fixed_risk_v1 import model_hash
    root=Path(token['output_dir']);phase='forward';fields=0;vjp=0;labels=0;forbidden=0;counts={};gradients={};failure=None
    require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=p['limits']['minimum_free_GPU_bytes'],'Original zero-update GPU floor')
    torch.cuda.reset_peak_memory_stats()
    def deny(*a,**kw):
        nonlocal forbidden
        forbidden+=1;raise ValueError('No optimizer or backward-buffer API in parameter diagnostic')
    def tick(track):
        nonlocal fields
        check();require(fields<p['field_cap'],'Exact overall logical field cap');fields+=1
        c=counts.setdefault(phase,dict(reference=0,candidate=0));c[track]+=1
        cap=800 if phase=='forward' or track=='candidate' else 0
        require(c[track]<=cap,'Fixed field cap per forward/VJP phase')
    try:
        with patch.object(torch.optim.Optimizer,'__init__',deny),patch.object(torch.autograd,'backward',deny),patch.object(torch.Tensor,'backward',deny):
            q=Q.load(p['quality_protocol_binding']['path']);e,param_hash=restore_real_endpoint(q,Q.W,check)
            loader_grad_mode=torch.is_grad_enabled()
            before=_tree_hash(e.adapter.state_dict());base_before=_tree_hash(e.base_head.state_dict())
            params=e.adapter_parameters();require([n for n,_ in e.adapter.named_parameters()]==['V_DC','V_AC'],'Explicit two-block derivative order')
            inputs=BoundInputs({},check_budget=check,read_receipt=lambda r:None);features,identity=inputs.conditions(p['source'],device=e._engine.device)
            noise=make_noise_schedule(1,p['noise_seed'],device=e._engine.device)
            hooks=[]
            try:
                with torch.enable_grad(), e.graph_session(deadline_monotonic=token['worker_deadline'],cancelled=lambda:(check() or False)) as session:
                    hooks=[e.reference.register_forward_pre_hook(lambda m,a:tick('reference')),e.candidate.register_forward_pre_hook(lambda m,a:tick('candidate'))]
                    result=session.run(features,noise,build_graph=True)
                    require(fields==1600 and counts['forward']==dict(reference=800,candidate=800),'Complete generation before labels')
                    _verify_rollout(result,e._engine.arm,e._engine.protected)
                    require(file_binding(p['same_point_generation_binding']['path'])==p['same_point_generation_binding'],'Frozen same-point forward reference')
                    with np.load(p['same_point_generation_binding']['path'],allow_pickle=False) as previous:
                        require(np.array_equal(previous['candidate'],result['candidate_committed'].detach().cpu().numpy()) and np.array_equal(previous['reference'],result['reference_committed'].cpu().numpy()),'Explicit grad scope preserves exact saved same-point forward')
                    generated=root/'generated_endpoints_v1.npz'
                    with generated.open('xb') as f:np.savez_compressed(f,candidate=result['candidate_committed'].detach().cpu().numpy(),reference=result['reference_committed'].cpu().numpy())
                    bounded_json(root/'generation_receipt_v1.json',dict(status='ONE_W544_FULL_OWN_HISTORY_GRAPH_GENERATED_BEFORE_TARGET',fields=1600,label_payload_reads=0,
                        identity=identity,restored_parameter_hash=param_hash,counts=counts['forward'],build_graph=True,own_history_verified=True,
                        generated_binding=file_binding(generated),updates=0))
                    checked_training_binding(p['label_binding'],p['source'],actual_identity=identity,verify_file=True)
                    label=read(p['label_binding']['path']);labels+=1
                    require(label['identity']==identity and label['schema']=='c010_arm_zero_update_labels_v1','One train-loss target only')
                    x=result['candidate_committed'];target=torch.tensor(label['target'],dtype=x.dtype,device=x.device)[None]
                    mean=torch.tensor(label['statistics']['aa_mean'],dtype=x.dtype,device=x.device);std=torch.tensor(label['statistics']['aa_std'],dtype=x.dtype,device=x.device)
                    scalars,aux=L.observables(x,target,mean,std)
                    require(torch.is_grad_enabled() and x.requires_grad and all(v.requires_grad and v.grad_fn is not None for v in scalars.values()),'Explicit live scalar-to-parameter graph before VJP')
                    require(tuple(scalars)==OBS and float(aux['range_branch_margin'])>1e-4,'Fixed finite range support away from pi branch')
                    rawpath=root/'endpoint_observations_v1.npz'
                    with rawpath.open('xb') as f:np.savez_compressed(f,candidate=x.detach().cpu().numpy(),reference=result['reference_committed'].cpu().numpy(),
                        target=target.cpu().numpy(),mean=mean.cpu().numpy(),std=std.cpu().numpy(),predicted_features=aux['predicted_features'].detach().cpu().numpy(),target_features=aux['target_features'].cpu().numpy())
                    bounded_json(root/'forward_complete_v1.json',dict(fields=fields,label_payload_reads=labels,identity=identity,range_branch_margin=float(aux['range_branch_margin']),
                        scalar_values={k:float(v.detach()) for k,v in scalars.items()},endpoint_binding=file_binding(rawpath),updates=0,
                        loader_grad_mode=loader_grad_mode,explicit_grad_mode=torch.is_grad_enabled(),all_scalars_require_grad=True,same_point_forward_exact=True))
                    for i,name in enumerate(OBS):
                        phase=name;check();require(vjp<5,'Five parameter VJPs only');vjp+=1
                        g=torch.autograd.grad(scalars[name],params,retain_graph=i<4,allow_unused=False)
                        require(all(torch.isfinite(a).all() for a in g) and all(a.grad is None for a in params),'Finite parameter derivatives without grad buffers')
                        require(counts[name]==dict(reference=0,candidate=800),'Exactly800 candidate rematerializations per VJP')
                        gradients[name]=tuple(a.detach().cpu().numpy().copy() for a in g)
                        bounded_json(root/f'derivative_{i:02d}.json',dict(observable=name,VJP=vjp,fields=fields,phase_fields=counts[name],gradient_block_L2=[float(np.linalg.norm(a.astype(np.float64))) for a in gradients[name]],updates=0))
            finally:
                for h in hooks:h.remove()
            e._guard_fixed(values=True);check()
            require(fields==5600 and vjp==5 and labels==1 and forbidden==0 and before==_tree_hash(e.adapter.state_dict()) and base_before==_tree_hash(e.base_head.state_dict())
                and all(a.grad is None for m in (e.reference,e.candidate,e.base_head,e.adapter) for a in m.parameters())
                and model_hash(e.reference)==model_hash(e.candidate)==q['parent']['expected_model_state_sha256_from_archive'],'Complete immutable real parameter diagnostic')
            gpath=root/'parameter_derivatives_v1.npz'
            with gpath.open('xb') as f:np.savez_compressed(f,**{name+'_'+block:a for name,gg in gradients.items() for block,a in zip(('DC','AC'),gg)})
            torch.cuda.synchronize();bounded_json(root/'worker_result_v1.json',dict(schema='c010_forearm_range_parameter_worker_v1',protocol_sha256=digest(p),attempt_nonce=token['nonce'],
                failure=None,actual_fields=fields,model_VJPs=vjp,label_payload_reads=labels,updates=0,optimizer_instances=0,all_states_unchanged=True,
                restored_parameter_hash=param_hash,counts=counts,derivatives_binding=file_binding(gpath),endpoint_binding=file_binding(rawpath),
                peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),queued_actions=[]))
    except BaseException as exc:
        failure=dict(type=type(exc).__name__,message=str(exc))
        bounded_json(root/'worker_failure_v1.json',dict(failure=failure,attempted_fields=fields,model_VJP_attempts=vjp,model_VJPs_completed=len(gradients),label_payload_reads=labels,updates=0,counts=counts,
            generation_receipt_binding=file_binding(root/'generation_receipt_v1.json') if (root/'generation_receipt_v1.json').exists() else None,queued_actions=[]));raise


def readback(p,root):
    import numpy as np
    from scipy.spatial.transform import Rotation
    from utils.c010_forearm_cross_range_numpy_v1 import paired_training_discrepancy,features as range_features
    w=read(root/'worker_result_v1.json');forward=read(root/'forward_complete_v1.json')
    require(w['failure'] is None and w['actual_fields']==5600 and w['model_VJPs']==5 and w['label_payload_reads']==1 and w['all_states_unchanged'],'Full immutable worker before readback')
    for k in ('derivatives_binding','endpoint_binding'):require(file_binding(w[k]['path'])==w[k],'Exact worker arrays')
    with np.load(w['derivatives_binding']['path'],allow_pickle=False) as z:grad={name:[z[name+'_'+b].astype(np.float64) for b in ('DC','AC')] for name in OBS}
    require(all(a.shape==(24,65 if b==0 else 64) and np.isfinite(a).all() for gg in grad.values() for b,a in enumerate(gg)),'All five full3096 parameter derivatives')
    with np.load(w['endpoint_binding']['path'],allow_pickle=False) as z:
        aa=[(z[k][0,:,:141].astype(np.float64)*np.maximum(z['std'].astype(np.float64),.01)+z['mean'].astype(np.float64)).reshape(60,47,3) for k in ('candidate','target')]
        # Canonical arm positions are taken from the same bound metadata source.
        import ast
        tree=ast.parse((ROOT/'datasets/beat_bvh_layout.py').read_text(encoding='utf-8'))
        names=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets)))
        ids=[i for i,n in enumerate(names) if n in ('RShoulder','RArm','RArm1','RHand','LShoulder','LArm','LArm1','LHand')]
        Rs=[Rotation.from_rotvec(a[:,ids].reshape(-1,3)).as_matrix().reshape(60,8,3,3) for a in aa]
        canonical=[names[i] for i in ids]
        R=Rs[0];v=Rotation.from_matrix((R[:-1].swapaxes(-1,-2)@R[1:]).reshape(-1,3,3)).as_rotvec().reshape(59,8,3)*15
        J=np.diff(v,n=2,axis=0)*225;mask=np.array([not any(t-3<s<=t for s in (30,40,50)) for t in range(3,60)])
        rms=lambda select:float(np.sqrt(np.mean(np.sum(J[mask][:,select]**2,axis=-1))))
        independent_range=[]
        for RR in Rs:
            rv=Rotation.from_matrix((RR[:,None].swapaxes(-1,-2)@RR[None,:]).reshape(-1,3,3)).as_rotvec().reshape(60,60,8,3)
            independent_range.append(range_features(np.sum(rv*rv,axis=-1),canonical))
        require(all(np.allclose(a,z[k],atol=2e-5,rtol=2e-5) for a,k in zip(independent_range,('predicted_features','target_features'))),'Actual new live features match independent SO3 CPU geometry')
        expected=dict(range=paired_training_discrepancy(*independent_range)['loss'],
            jerk_left=rms([i for i,n in enumerate(canonical) if n.startswith('L')]),jerk_right=rms([i for i,n in enumerate(canonical) if n.startswith('R')]),
            jerk_right_hand=rms([canonical.index('RHand')]),arm_pose=float(np.sqrt(np.mean(np.sum(Rotation.from_matrix((Rs[1].swapaxes(-1,-2)@Rs[0]).reshape(-1,3,3)).as_rotvec()**2,axis=-1)))))
    parity={k:dict(live=forward['scalar_values'][k],CPU=expected[k],absolute_error=abs(forward['scalar_values'][k]-expected[k])) for k in OBS}
    require(all(v['absolute_error']<=2e-4+2e-5*abs(v['CPU']) for v in parity.values()),'FP32 actual observables match CPU physical values')
    directions={}
    for label,blocks in (('all',(0,1)),('DC_only',(0,)),('AC_only',(1,))):
        norm=math.sqrt(math.fsum(float(a*a) for b in blocks for a in grad['range'][b].flat))
        directions[label]=dict(range_gradient_L2=norm,parameter_update_applied=False,
            metric_slopes_per_parameter_L2={k:None if norm==0 else -math.fsum(float(a)*float(b) for j in blocks for a,b in zip(grad[k][j].flat,grad['range'][j].flat))/norm for k in OBS})
    bounded_json(root/'CPU_readback_v1.json',dict(status='SAVED_REAL_DERIVATIVES_AND_OBSERVABLES_READBACK_PASS',observable_parity=parity,directions=directions,
        new_model_calls=0,new_label_payload_reads=0,updates=0,source_binding=file_binding(__file__)))
    return directions


def run(p,out,scope):
    admit(p,scope);require('torch' not in sys.modules,'CPU-only native owner')
    import psutil
    free=int(subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=10).stdout.strip())<<20
    require(free>=p['limits']['minimum_free_GPU_bytes'] and psutil.virtual_memory().available>=p['limits']['minimum_available_host_bytes'] and psutil.disk_usage(str(ROOT)).free>=1<<30,'Original zero-update resource floor')
    used=Path(scope['path']);bounded_json(used.with_name(used.name+'.used.json'),dict(scope=scope,automatic_retry=False))
    root=Path(out).resolve();root.mkdir(exist_ok=False);token=make_token(root,dict(protocol_sha256=digest(p),limits=p['limits']));token.update(protocol_file=p['protocol_file'],launch_scope=scope)
    path=root/'owner_token_v1.json';bounded_json(path,token);sha=file_binding(path)['sha256']
    def command(kind):return python_command(__file__,['--'+kind,'--protocol',p['protocol_file'],'--token',str(path),'--token-sha',sha],venv_root=ROOT/'.venv')
    job=WindowsJob(token['job_name']);guard=Guard(token,job);watch=None;failure=None;directions=None
    try:
        with (root/'watchdog_stdout.txt').open('x') as out,(root/'watchdog_stderr.txt').open('x') as err:watch=subprocess.Popen(command('watchdog'),cwd=ROOT,shell=False,stdin=subprocess.DEVNULL,stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        supervise_stage(command('worker'),'worker',token,path,job,cwd=ROOT,guard=guard)
        cpu_start=time.monotonic();directions=readback(p,root);require(time.monotonic()-cpu_start<p['limits']['CPU_scoring_seconds'],'CPU readback cap')
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc))
    finally:
        if job.members():job.terminate()
        remaining=sorted(job.members());(root/'OWNER_FINISHED').touch(exist_ok=False)
        if watch is not None:
            try:watch.wait(timeout=3)
            except subprocess.TimeoutExpired:watch.kill();watch.wait(timeout=5);failure=failure or dict(type='Cleanup',message='Watchdog timeout')
        job.close();bounded_json(root/'lifecycle_v1.json',dict(failure=failure,resources_closed=not remaining and watch is not None and watch.returncode==0,
            remaining_job_PIDs=remaining,owner_seconds=time.monotonic()-token['start'],peak_job_RSS_bytes=guard.peak_RSS,automatic_retry=False,queued_actions=[]))
    require(failure is None and read(root/'lifecycle_v1.json')['resources_closed'],'Fixed parameter diagnostic stopped; no automatic retry')
    require(time.monotonic()<token['owner_deadline'],'Original owner publication deadline')
    bounded_json(root/'completion_v1.json',dict(status='ONE_W544_TRAIN_SOURCE_RANGE_PARAMETER_DIRECTION_COMPLETE_NOT_QUALITY_OR_TRAINING',
        fields=5600,model_VJPs=5,updates=0,optimizer_instances=0,training_label_payload_reads=1,development_label_payload_reads=0,sealed_label_payload_reads=0,
        directions=directions,resources_closed=True,quality_evaluated=False,default_promotion=False,queued_actions=[],
        bindings=[file_binding(root/n) for n in ('worker_result_v1.json','CPU_readback_v1.json','lifecycle_v1.json','worker_owner_receipt_v1.json')]))
    print(dict(status='ONE_W544_TRAIN_SOURCE_RANGE_PARAMETER_DIRECTION_COMPLETE_NOT_QUALITY_OR_TRAINING',updates=0),flush=True)


def child(p,path,sha):
    require(all(p[k] is True for k in FLAGS),'Disabled before stage handshake');token=await_release(path,sha,'worker');admit(p,token['launch_scope'])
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
        DEFAULT.parent.mkdir(exist_ok=False);bounded_json(DEFAULT,build(DEFAULT));load();print('NEW_PARAMETER_DIAGNOSTIC_PREPARED_DISABLED')
    else:
        p=load(args.protocol)
        if args.run:run(p,args.out,file_binding(args.scope))
        elif args.worker:child(p,args.token,args.token_sha)
        else:bounded_json(Path(args.token).parent/'watchdog_receipt_v1.json',watchdog(args.token,args.token_sha))
