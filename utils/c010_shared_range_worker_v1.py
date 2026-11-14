"""Three new range parameter VJPs at the same W544 point, no parameter writes."""
import os
from pathlib import Path
from utils.c010_es_owned_process import require,file_binding,bounded_json


def run(p,token,check):
    import numpy as np
    import torch
    from unittest.mock import patch
    from utils import c010_W544_quality_contract_v1 as Q
    from utils.c010_W544_quality_capture_v1 import restore_real_endpoint
    from utils.c010_es_bound_inputs import BoundInputs
    from utils.c010_arm_dual_executor import make_noise_schedule
    from utils.c010_arm_zero_update_pipeline import _tree_hash,_verify_arrays
    from utils.c010_conditional_endpoint_pair import _verify_rollout,physical_arm_rotations
    from utils.c010_graph_free_rollout_v1 import arrays_from_rollout
    from utils.c010_forearm_cross_range_torch_v1 import range_loss,features_from_rotations
    from assets.measure_c010_e095_fixed_risk_v1 import model_hash
    root=Path(token['output_dir']);fields=0;attempts=0;completed=0;targets=0;forbidden=0;records=[];counts={};phase='';index=None;chain_start=0
    def deny(*a,**kw):
        nonlocal forbidden
        forbidden+=1;raise ValueError('No optimizer or backward-buffer API in range VJPs')
    def tick(track):
        nonlocal fields
        check();require(fields<7200 and fields-chain_start<2400,'Three bounded2400-field chains')
        fields+=1;c=counts.setdefault(phase,dict(reference=0,candidate=0));c[track]+=1
        require(c[track]<=(800 if phase.endswith('_forward') or track=='candidate' else 0),'Exact phase/track cap')
    try:
        require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=p['limits']['minimum_free_GPU_bytes'],'Original GPU floor')
        torch.cuda.reset_peak_memory_stats()
        with patch.object(torch.optim.Optimizer,'__init__',deny),patch.object(torch.autograd,'backward',deny),patch.object(torch.Tensor,'backward',deny):
            q=Q.load(p['quality_protocol_binding']['path']);e,parameter_hash=restore_real_endpoint(q,Q.W,check)
            require(parameter_hash==p['expected_original_parameter_hash'],'Same W544 immutable point')
            before=_tree_hash(e.adapter.state_dict());base=_tree_hash(e.base_head.state_dict());params=e.adapter_parameters()
            require(tuple(n for n,_ in e.adapter.named_parameters())==('V_DC','V_AC'),'Exact3096 parameter order')
            inputs=BoundInputs({},check_budget=check,read_receipt=lambda r:None)
            for row in p['cohort']:
                index=row['index'];chain_start=fields;phase=f'source_{index:02d}_forward';folder=root/f'source_{index:02d}';folder.mkdir(exist_ok=False)
                features,identity=inputs.conditions(row['source'],device=e._engine.device);require(identity==row['identity'],'Fixed original source/windows/noise')
                noise=make_noise_schedule(1,identity['seed'],device=e._engine.device)
                with torch.enable_grad(),e.graph_session(deadline_monotonic=token['worker_deadline'],cancelled=lambda:(check() or False)) as session:
                    hooks=[]
                    try:
                        hooks=[e.reference.register_forward_pre_hook(lambda m,a:tick('reference')),e.candidate.register_forward_pre_hook(lambda m,a:tick('candidate'))]
                        result=session.run(features,noise,build_graph=True)
                        require(fields-chain_start==1600 and counts[phase]==dict(reference=800,candidate=800),'Full forward before target')
                        arrays=arrays_from_rollout(result,noise);raw=folder/'generation_arrays_v1.npz'
                        with raw.open('xb') as f:np.savez_compressed(f,**arrays)
                        bounded_json(folder/'raw_generation_v1.json',dict(fields=1600,global_fields=fields,current_source_label_payload_reads=0,prior_source_label_payload_reads=targets,arrays_binding=file_binding(raw),validation='PENDING_NOT_SCOREABLE'))
                        _verify_rollout(result,e._engine.arm,e._engine.protected);protection=_verify_arrays(arrays,np)
                        binding=row['baseline_generation_binding'];require(file_binding(binding['path'])==binding,'Saved same-point baseline intact')
                        with np.load(binding['path'],allow_pickle=False) as z:
                            require(set(z.files)==set(arrays) and all(np.array_equal(z[k],v) for k,v in arrays.items()),'All34 saved arrays equal gradient-mode baseline')
                        bounded_json(folder/'generation_receipt_v1.json',dict(identity=identity,fields=1600,global_fields=fields,source_parameter_hash=parameter_hash,
                            same_point_all_arrays_exact=True,graph_mode=True,candidate_history_graph_verified=True,opened_TRAIN_label_payload_reads_before_generation=inputs.payload_reads,
                            protection=protection,arrays_binding=file_binding(raw),baseline_binding=binding))
                        label=inputs._label(row['source'],identity);targets+=1
                        target=torch.tensor(label['target'],dtype=result['candidate_committed'].dtype,device=e._engine.device)[None]
                        mean=torch.tensor(label['statistics']['aa_mean'],dtype=target.dtype,device=target.device);std=torch.tensor(label['statistics']['aa_std'],dtype=target.dtype,device=target.device)
                        with torch.no_grad():target_features,_=features_from_rotations(physical_arm_rotations(target,mean,std))
                        scalar,predicted,margin=range_loss(result['candidate_committed'],mean,std,target_features)
                        require(scalar.requires_grad and scalar.grad_fn is not None and torch.isfinite(scalar) and float(margin)>1e-4,'Connected original range scalar away from pi branch')
                        require(abs(float(scalar.detach())-row['baseline_range_CPU'])<=2e-6*max(1.,row['baseline_range_CPU']),'Same original baseline scalar')
                        obs=folder/'endpoint_observations_v1.npz'
                        with obs.open('xb') as f:np.savez_compressed(f,target=target.cpu().numpy(),mean=mean.cpu().numpy(),std=std.cpu().numpy(),target_features=target_features.cpu().numpy())
                        bounded_json(folder/'before_VJP_v1.json',dict(identity=identity,scalar=float(scalar.detach()),range_branch_margin=float(margin),
                            opened_TRAIN_label_payload_reads=inputs.payload_reads,global_fields=fields,endpoint_binding=file_binding(obs)))
                        phase=f'source_{index:02d}_range';require(attempts==index,'One VJP per fixed source');attempts+=1
                        gradient=torch.autograd.grad(scalar,params,allow_unused=False,retain_graph=False)
                        require(all(torch.isfinite(g).all() for g in gradient) and all(a.grad is None for a in params),'Finite complete derivative without buffers')
                        completed+=1;g=[a.detach().cpu().numpy().copy() for a in gradient];path=folder/'range_parameter_gradient_v1.npz'
                        with path.open('xb') as f:np.savez_compressed(f,DC=g[0],AC=g[1]);f.flush();os.fsync(f.fileno())
                        receipt=dict(identity=identity,observable='range',fields=fields-chain_start,global_fields=fields,parameter_VJP=1,
                            gradient_binding=file_binding(path),generation_binding=file_binding(folder/'generation_receipt_v1.json'),endpoint_binding=file_binding(obs),scalar=float(scalar.detach()),committed_updates=0)
                        bounded_json(folder/'derivative_receipt_v1.json',receipt);records.append(receipt)
                    finally:
                        for hook in hooks:hook.remove()
                e._guard_fixed(values=True);check()
                require(fields-chain_start==2400 and counts[phase]==dict(reference=0,candidate=800)
                    and _tree_hash(e.adapter.state_dict())==before and _tree_hash(e.base_head.state_dict())==base,'Immutable exact per-chain budget')
                del features,noise,session,result,arrays,target,mean,std,target_features,predicted,scalar,gradient,g,label
            require(fields==7200 and attempts==completed==targets==inputs.payload_reads==3 and forbidden==0 and _tree_hash(e.adapter.state_dict())==before
                and _tree_hash(e.base_head.state_dict())==base and all(a.grad is None for m in (e.reference,e.candidate,e.base_head,e.adapter) for a in m.parameters())
                and model_hash(e.reference)==model_hash(e.candidate)==q['parent']['expected_model_state_sha256_from_archive'],'Three immutable new range derivatives only')
            torch.cuda.synchronize()
            bounded_json(root/'worker_result_v1.json',dict(schema='c010_shared_range_worker_v1',protocol_sha256=token['protocol_sha256'],attempt_nonce=token['nonce'],failure=None,
                fields=fields,model_parameter_VJPs=completed,counts=counts,all_states_unchanged=True,parameter_hash=parameter_hash,derivatives=records,
                opened_TRAIN_label_payload_reads=3,development_label_payload_reads=0,sealed_label_payload_reads=0,optimizer_instances=0,committed_updates=0,parameter_perturbations=0,
                peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),queued_actions=[]))
    except BaseException as exc:
        bounded_json(root/'worker_failure_v1.json',dict(failure=dict(type=type(exc).__name__,message=str(exc)),cohort_index=index,attempted_fields=fields,VJP_attempts=attempts,
            VJPs_completed=completed,completed_derivatives=records,counts=counts,opened_TRAIN_label_payload_reads=targets,forbidden_API_attempts=forbidden,committed_updates=0,queued_actions=[]));raise
