"""Three identical-point chains, two/two/one VJPs, original3200 chain cap intact.

Shared W544 parameters never change. Persist each completed derivative before
proceeding. A single opened TRAIN label is reused only in post-generation loss.
"""
import hashlib
import json
import os
from pathlib import Path
import time
from utils.c010_es_owned_process import require,bounded_json,file_binding

ROOT=Path(__file__).resolve().parents[1]
read=lambda path:json.loads(Path(path).read_text(encoding='utf-8'))
digest=lambda p:hashlib.sha256(json.dumps(p,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def run(p,token,check):
    import numpy as np
    import torch
    from unittest.mock import patch
    from utils import c010_W544_quality_contract_v1 as Q
    from utils.c010_W544_quality_capture_v1 import restore_real_endpoint
    from utils.c010_es_bound_inputs import BoundInputs
    from utils.c010_arm_dual_executor import make_noise_schedule
    from utils.c010_arm_zero_update_pipeline import _tree_hash
    from utils.c010_conditional_endpoint_pair import _verify_rollout
    from utils.c010_forearm_range_label_contract_v1 import checked_training_binding
    from utils import c010_forearm_cross_range_torch_v1 as L
    from assets.measure_c010_e095_fixed_risk_v1 import model_hash
    root=Path(token['output_dir']);phase='uninitialized';fields=0;vjp=0;completed=0;labels=0;forbidden=0
    counts={};gradients={};gradient_rows=[];chains=[];target=mean=std=None;first_values=None
    require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=p['limits']['minimum_free_GPU_bytes'],'Original zero-update GPU floor')
    torch.cuda.reset_peak_memory_stats()
    def deny(*a,**kw):
        nonlocal forbidden
        forbidden+=1;raise ValueError('No optimizer or backward-buffer API')
    def tick(track):
        nonlocal fields
        check();require(fields<p['field_cap'],'Split protocol global field cap');fields+=1
        c=counts.setdefault(phase,dict(reference=0,candidate=0));c[track]+=1
        cap=800 if phase.endswith('_forward') or track=='candidate' else 0
        require(c[track]<=cap,'Original fixed phase count')
    try:
        with patch.object(torch.optim.Optimizer,'__init__',deny),patch.object(torch.autograd,'backward',deny),patch.object(torch.Tensor,'backward',deny):
            q=Q.load(p['quality_protocol_binding']['path']);e,param_hash=restore_real_endpoint(q,Q.W,check)
            loader_grad_mode=torch.is_grad_enabled();before=_tree_hash(e.adapter.state_dict());base_before=_tree_hash(e.base_head.state_dict())
            params=e.adapter_parameters();require([n for n,_ in e.adapter.named_parameters()]==['V_DC','V_AC'],'Exact two derivative blocks')
            inputs=BoundInputs({},check_budget=check,read_receipt=lambda r:None);features,identity=inputs.conditions(p['source'],device=e._engine.device)
            require(tuple(x for c in p['chains'] for x in c['observables'])==L.OBSERVABLES,'Ordered complete disjoint observable schedule')
            for chain in p['chains']:
                ci=chain['index'];folder=root/f'chain_{ci:02d}';folder.mkdir(exist_ok=False)
                phase=f'chain_{ci:02d}_forward';chain_start=fields;chain_time=time.monotonic()
                deadline=min(token['worker_deadline'],chain_time+p['per_chain_seconds']);hooks=[]
                noise=make_noise_schedule(1,p['noise_seed'],device=e._engine.device)
                with torch.enable_grad(),e.graph_session(deadline_monotonic=deadline,cancelled=lambda:(check() or False)) as session:
                    hooks=[e.reference.register_forward_pre_hook(lambda m,a:tick('reference')),e.candidate.register_forward_pre_hook(lambda m,a:tick('candidate'))]
                    try:
                        result=session.run(features,noise,build_graph=True)
                        require(fields-chain_start==1600 and counts[phase]==dict(reference=800,candidate=800),'Complete chain before target loss')
                        _verify_rollout(result,e._engine.arm,e._engine.protected)
                        binding=p['same_point_generation_binding'];require(file_binding(binding['path'])==binding,'Frozen same-point output')
                        with np.load(binding['path'],allow_pickle=False) as previous:
                            require(np.array_equal(previous['candidate'],result['candidate_committed'].detach().cpu().numpy()) and np.array_equal(previous['reference'],result['reference_committed'].cpu().numpy()),'Each chain exact same W544 point/noise/history output')
                        generated=folder/'generated_endpoints_v1.npz'
                        with generated.open('xb') as f:np.savez_compressed(f,candidate=result['candidate_committed'].detach().cpu().numpy(),reference=result['reference_committed'].cpu().numpy())
                        bounded_json(folder/'generation_receipt_v1.json',dict(chain=ci,fields=1600,global_fields=fields,label_file_reads=labels,
                            label_used_in_generation=False,identity=identity,parameter_hash=param_hash,same_point_forward_exact=True,own_history_verified=True,generated_binding=file_binding(generated),updates=0))
                        if target is None:
                            checked_training_binding(p['label_binding'],p['source'],actual_identity=identity,verify_file=True)
                            label=read(p['label_binding']['path']);labels+=1
                            require(label['identity']==identity and label['schema']=='c010_arm_zero_update_labels_v1','One opened training target')
                            target=torch.tensor(label['target'],dtype=torch.float32,device=e._engine.device)[None]
                            mean=torch.tensor(label['statistics']['aa_mean'],dtype=torch.float32,device=e._engine.device)
                            std=torch.tensor(label['statistics']['aa_std'],dtype=torch.float32,device=e._engine.device)
                        x=result['candidate_committed'];scalars,aux=L.observables(x,target,mean,std)
                        require(torch.is_grad_enabled() and x.requires_grad and all(v.requires_grad and v.grad_fn is not None for v in scalars.values()),'Connected live scalars before VJP')
                        require(float(aux['range_branch_margin'])>1e-4,'Original branch-cut numerical margin')
                        values={k:float(v.detach()) for k,v in scalars.items()}
                        if first_values is None:first_values=values
                        else:require(values==first_values,'Exact same scalar point across split chains')
                        obs=folder/'endpoint_observations_v1.npz'
                        with obs.open('xb') as f:np.savez_compressed(f,candidate=x.detach().cpu().numpy(),reference=result['reference_committed'].cpu().numpy(),target=target.cpu().numpy(),
                            mean=mean.cpu().numpy(),std=std.cpu().numpy(),predicted_features=aux['predicted_features'].detach().cpu().numpy(),target_features=aux['target_features'].cpu().numpy())
                        forward=dict(fields=1600,global_fields=fields,chain=ci,label_payload_reads=labels,identity=identity,range_branch_margin=float(aux['range_branch_margin']),scalar_values=values,
                            endpoint_binding=file_binding(obs),updates=0,loader_grad_mode=loader_grad_mode,explicit_grad_mode=True,all_scalars_require_grad=True,same_point_forward_exact=True)
                        bounded_json(folder/'forward_complete_v1.json',forward)
                        if ci==0:bounded_json(root/'forward_complete_v1.json',forward)
                        for local,name in enumerate(chain['observables']):
                            phase=name;check();require(vjp<5,'Exactly five VJP attempts maximum');vjp+=1
                            g=torch.autograd.grad(scalars[name],params,retain_graph=local+1<len(chain['observables']),allow_unused=False)
                            require(all(torch.isfinite(a).all() for a in g) and all(a.grad is None for a in params),'Finite no-buffer parameter derivatives')
                            require(counts[name]==dict(reference=0,candidate=800),'One800-field rematerialization per derivative')
                            completed+=1;arrays=tuple(a.detach().cpu().numpy().copy() for a in g);gradients[name]=arrays
                            vector=root/f'derivative_{completed-1:02d}.npz'
                            with vector.open('xb') as f:
                                np.savez_compressed(f,DC=arrays[0],AC=arrays[1]);f.flush();os.fsync(f.fileno())
                            receipt=dict(observable=name,chain=ci,VJP=completed,fields=fields,phase_fields=counts[name],vector_binding=file_binding(vector),
                                gradient_block_L2=[float(np.linalg.norm(a.astype(np.float64))) for a in arrays],updates=0)
                            bounded_json(root/f'derivative_{completed-1:02d}.json',receipt);gradient_rows.append(receipt)
                        require(fields-chain_start==chain['field_cap'] and fields-chain_start<=3200,'Original per-chain cap retained')
                    finally:
                        for h in hooks:h.remove()
                e._guard_fixed(values=True);require(before==_tree_hash(e.adapter.state_dict()),'Same parameters across chains')
                receipt=dict(index=ci,fields=fields-chain_start,global_fields=fields,observables=chain['observables'],seconds=time.monotonic()-chain_time,
                    same_point_forward_exact=True,parameters_unchanged=True,forward_binding=file_binding(folder/'forward_complete_v1.json'))
                bounded_json(folder/'chain_complete_v1.json',receipt);chains.append(receipt)
                del result,x,scalars,aux,session,g,noise
            e._guard_fixed(values=True);check()
            require(fields==8800 and vjp==completed==5 and labels==1 and forbidden==0 and len(chains)==3 and before==_tree_hash(e.adapter.state_dict()) and base_before==_tree_hash(e.base_head.state_dict())
                and all(a.grad is None for m in (e.reference,e.candidate,e.base_head,e.adapter) for a in m.parameters())
                and model_hash(e.reference)==model_hash(e.candidate)==q['parent']['expected_model_state_sha256_from_archive'],'Complete immutable split diagnostic')
            path=root/'parameter_derivatives_v1.npz'
            with path.open('xb') as f:np.savez_compressed(f,**{name+'_'+block:a for name,gg in gradients.items() for block,a in zip(('DC','AC'),gg)})
            torch.cuda.synchronize();bounded_json(root/'worker_result_v1.json',dict(schema='c010_forearm_range_split_worker_v1',protocol_sha256=digest(p),attempt_nonce=token['nonce'],failure=None,
                actual_fields=fields,model_VJPs=completed,model_VJP_attempts=vjp,label_payload_reads=labels,updates=0,optimizer_instances=0,all_states_unchanged=True,
                restored_parameter_hash=param_hash,counts=counts,chains=chains,gradient_receipts=gradient_rows,derivatives_binding=file_binding(path),
                endpoint_binding=read(chains[0]['forward_binding']['path'])['endpoint_binding'],
                peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),queued_actions=[]))
    except BaseException as exc:
        bounded_json(root/'worker_failure_v1.json',dict(failure=dict(type=type(exc).__name__,message=str(exc)),attempted_fields=fields,model_VJP_attempts=vjp,
            model_VJPs_completed=completed,archived_gradient_receipts=gradient_rows,chains_completed=chains,label_payload_reads=labels,updates=0,counts=counts,queued_actions=[]));raise
