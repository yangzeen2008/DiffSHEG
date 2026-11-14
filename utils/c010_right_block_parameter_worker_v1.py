"""One full W544 graph and one new local amplitude parameter VJP; zero updates."""
import os
from pathlib import Path
from utils.c010_es_owned_process import require,bounded_json,file_binding


def run(p,token,check):
    import numpy as np
    import torch
    from unittest.mock import patch
    from utils import c010_W544_quality_contract_v1 as Q
    from utils.c010_W544_quality_capture_v1 import restore_real_endpoint
    from utils.c010_es_bound_inputs import BoundInputs
    from utils.c010_arm_dual_executor import make_noise_schedule
    from utils.c010_arm_zero_update_pipeline import _tree_hash,_verify_arrays
    from utils.c010_conditional_endpoint_pair import _verify_rollout
    from utils.c010_graph_free_rollout_v1 import arrays_from_rollout
    from utils.c010_right_block_amplitude_v1 import cost
    from assets.measure_c010_e095_fixed_risk_v1 import model_hash
    root=Path(token['output_dir']);fields=0;attempts=0;completed=0;targets=0;forbidden=0;phase='forward';counts={}
    def deny(*a,**kw):
        nonlocal forbidden
        forbidden+=1;raise ValueError('No optimizer or backward-buffer API in single-cost VJP')
    def tick(track):
        nonlocal fields
        check();require(fields<2400,'One2400-field measurement');fields+=1
        c=counts.setdefault(phase,dict(reference=0,candidate=0));c[track]+=1
        require(c[track]<=(800 if phase=='forward' or track=='candidate' else 0),'Exact per-track phase cap')
    try:
        require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=p['limits']['minimum_free_GPU_bytes'],'Original zero-update GPU floor')
        torch.cuda.reset_peak_memory_stats()
        with patch.object(torch.optim.Optimizer,'__init__',deny),patch.object(torch.autograd,'backward',deny),patch.object(torch.Tensor,'backward',deny):
            q=Q.load(p['quality_protocol_binding']['path']);e,param_hash=restore_real_endpoint(q,Q.W,check)
            require(param_hash==p['expected_original_parameter_hash'],'Exact original W544 parameter point')
            before=_tree_hash(e.adapter.state_dict());base_before=_tree_hash(e.base_head.state_dict());params=e.adapter_parameters()
            require(tuple(n for n,_ in e.adapter.named_parameters())==('V_DC','V_AC'),'Original parameter derivative block order')
            inputs=BoundInputs({},check_budget=check,read_receipt=lambda r:None);features,identity=inputs.conditions(p['source'],device=e._engine.device)
            require(identity==p['identity'],'Same fixed original TRAIN identity')
            noise=make_noise_schedule(1,p['noise_seed'],device=e._engine.device)
            with torch.enable_grad(),e.graph_session(deadline_monotonic=token['worker_deadline'],cancelled=lambda:(check() or False)) as session:
                hooks=[]
                try:
                    hooks=[e.reference.register_forward_pre_hook(lambda m,a:tick('reference')),e.candidate.register_forward_pre_hook(lambda m,a:tick('candidate'))]
                    result=session.run(features,noise,build_graph=True)
                    require(fields==1600 and counts['forward']==dict(reference=800,candidate=800),'Full own-history graph before target')
                    arrays=arrays_from_rollout(result,noise);raw=root/'generation_arrays_v1.npz'
                    with raw.open('xb') as f:np.savez_compressed(f,**arrays)
                    bounded_json(root/'raw_generation_v1.json',dict(fields=1600,target_archive_parses=0,arrays_binding=file_binding(raw),validation='PENDING_NOT_SCOREABLE'))
                    # Training graph verification is intentional here: this
                    # measurement needs connected candidate histories and output.
                    _verify_rollout(result,e._engine.arm,e._engine.protected);protection=_verify_arrays(arrays,np)
                    b=p['baseline_generation_binding'];require(file_binding(b['path'])==b,'Same frozen target-free baseline')
                    with np.load(b['path'],allow_pickle=False) as z:
                        require(np.array_equal(z['candidate'],arrays['candidate_committed']) and np.array_equal(z['reference'],arrays['reference_committed']),'Fresh gradient-mode output exact saved finite baseline')
                    bounded_json(root/'generation_receipt_v1.json',dict(identity=identity,fields=1600,graph_mode=True,candidate_history_graph_verified=True,same_point_forward_exact=True,
                        target_archive_parses=0,source_parameter_hash=param_hash,protection=protection,arrays_binding=file_binding(raw)))
                    b=p['target_archive_binding'];require(file_binding(b['path'])==b,'Bound saved TRAIN target/statistics after generation')
                    with np.load(b['path'],allow_pickle=False) as z:
                        require(np.array_equal(z['candidate'],arrays['candidate_committed']),'Same completed baseline/target archive')
                        target=torch.tensor(z['target'],device=e._engine.device);mean=torch.tensor(z['mean'],device=e._engine.device);std=torch.tensor(z['std'],device=e._engine.device)
                    targets+=1
                    scalar,aux=cost(result['candidate_committed'],target,mean,std)
                    require(scalar.requires_grad and scalar.grad_fn is not None and float(aux['absolute_gap'])>1e-4 and float(aux['pi_margin'])>1e-4
                        and float(aux['predicted_amplitude'])>1e-4,'Connected new cost away from sqrt/abs/pi singularities')
                    bounded_json(root/'cost_before_VJP_v1.json',dict(scalar=float(scalar.detach()),predicted_amplitude=float(aux['predicted_amplitude'].detach()),
                        target_amplitude=float(aux['target_amplitude']),pi_margin=float(aux['pi_margin']),abs_gap=float(aux['absolute_gap']),target_archive_parses=targets))
                    phase='right_arm40_50_amplitude_error';require(attempts==0,'One new VJP only');attempts+=1
                    gradient=torch.autograd.grad(scalar,params,allow_unused=False,retain_graph=False)
                    require(all(torch.isfinite(g).all() for g in gradient) and all(q.grad is None for q in params),'Finite new full parameter gradient without buffers')
                    completed+=1;g=[a.detach().cpu().numpy().copy() for a in gradient]
                    path=root/'block_parameter_gradient_v1.npz'
                    with path.open('xb') as f:np.savez_compressed(f,DC=g[0],AC=g[1]);f.flush();os.fsync(f.fileno())
                    bounded_json(root/'derivative_receipt_v1.json',dict(observable=phase,parameter_VJP=1,fields=fields,counts=counts,
                        gradient_block_L2=[float(np.linalg.norm(a.astype(np.float64))) for a in g],gradient_binding=file_binding(path),committed_updates=0))
                finally:
                    for hook in hooks:hook.remove()
            e._guard_fixed(values=True);check()
            require(1600<fields<=2400 and attempts==completed==targets==1 and forbidden==0 and counts[phase]['reference']==0 and 0<counts[phase]['candidate']<=800
                and before==_tree_hash(e.adapter.state_dict()) and base_before==_tree_hash(e.base_head.state_dict())
                and all(a.grad is None for m in (e.reference,e.candidate,e.base_head,e.adapter) for a in m.parameters())
                and model_hash(e.reference)==model_hash(e.candidate)==q['parent']['expected_model_state_sha256_from_archive'],'Exact single VJP and complete immutable final state')
            torch.cuda.synchronize()
            bounded_json(root/'worker_result_v1.json',dict(schema='c010_right_block_parameter_worker_v1',protocol_sha256=token['protocol_sha256'],attempt_nonce=token['nonce'],failure=None,
                fields=fields,field_cap=2400,counts=counts,model_parameter_VJPs=1,all_states_unchanged=True,target_archive_parses=1,original_label_payload_reads=0,development_label_payload_reads=0,sealed_label_payload_reads=0,
                optimizer_instances=0,committed_updates=0,parameter_perturbations=0,gradient_binding=file_binding(path),generation_binding=file_binding(root/'generation_receipt_v1.json'),
                peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),queued_actions=[]))
    except BaseException as exc:
        bounded_json(root/'worker_failure_v1.json',dict(failure=dict(type=type(exc).__name__,message=str(exc)),attempted_fields=fields,VJP_attempts=attempts,VJPs_completed=completed,
            counts=counts,target_archive_parses=targets,forbidden_API_attempts=forbidden,committed_updates=0,
            gradient_receipt_binding=file_binding(root/'derivative_receipt_v1.json') if (root/'derivative_receipt_v1.json').exists() else None,queued_actions=[]));raise
