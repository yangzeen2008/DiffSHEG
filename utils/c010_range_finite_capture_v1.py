"""Serial graph-free finite inference copies; original adapter is never written."""
import copy
import hashlib
import json
from pathlib import Path
import time
from utils.c010_es_owned_process import require,file_binding,bounded_json


def clone_point_adapter(source,blocks):
    import numpy as np
    import torch
    from utils.c010_arm_zero_update_pipeline import _tree_hash
    require(len(blocks)==2,'Exactly two finite parameter-copy blocks')
    require(tuple(n for n,_ in source.named_parameters())==('V_DC','V_AC'),'Only two original V blocks')
    before=_tree_hash(source.state_dict());result=copy.deepcopy(source)
    with torch.no_grad():
        for (name,q),a,shape in zip(result.named_parameters(),blocks,((24,65),(24,64))):
            require(a.shape==shape and a.dtype==np.float32 and np.isfinite(a).all(),'One exact FP32 parameter-copy point')
            q.copy_(torch.from_numpy(a.copy()).to(q.device))
    original=list(source.parameters())+list(source.buffers());new=list(result.parameters())+list(result.buffers())
    require(len(original)==len(new) and all(a.data_ptr()!=b.data_ptr() for a,b in zip(original,new)),'No source/copy parameter or buffer storage alias')
    require(all(q.requires_grad and q.grad is None for q in result.parameters()) and _tree_hash(source.state_dict())==before,'Source unchanged and no gradient buffers')
    require(all(torch.equal(a,b) for a,b in zip(source.buffers(),result.buffers())),'Frozen feature and geometry copies exact')
    result.eval();return result


def run(p,token,check):
    import numpy as np
    import torch
    from unittest.mock import patch
    from utils import c010_W544_quality_contract_v1 as Q
    from utils.c010_W544_quality_capture_v1 import restore_real_endpoint
    from utils.c010_es_bound_inputs import BoundInputs
    from utils.c010_arm_dual_executor import make_noise_schedule
    from utils.c010_whitened_arm_executor_v3 import WhitenedArmExecutor
    from utils.c010_arm_zero_update_pipeline import _tree_hash,_verify_arrays
    from utils.c010_conditional_endpoint_pair import _verify_rollout
    from assets.measure_c010_e095_fixed_risk_v1 import model_hash
    root=Path(token['output_dir']);fields=0;forbidden=0;counts={};records=[];point=None
    def deny(*args,**kwargs):
        nonlocal forbidden
        forbidden+=1;raise ValueError('No optimizer, parameter AD or backward buffer API in finite inference')
    def tick(track):
        nonlocal fields
        check();require(fields<4800,'Exact three-case total field cap');fields+=1
        counts[point][track]+=1;require(counts[point][track]<=800,'Exact per-point track cap')
    try:
        require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=p['limits']['minimum_free_GPU_bytes'],'Original zero-update GPU floor')
        torch.cuda.reset_peak_memory_stats()
        with patch.object(torch.optim.Optimizer,'__init__',deny),patch.object(torch.autograd,'grad',deny),patch.object(torch.autograd,'backward',deny),patch.object(torch.Tensor,'backward',deny),torch.no_grad():
            q=Q.load(p['quality_protocol_binding']['path']);source,parameter_hash=restore_real_endpoint(q,Q.W,check)
            require(parameter_hash==p['expected_original_parameter_hash'],'Original immutable W544 source')
            original=_tree_hash(source.adapter.state_dict());base=_tree_hash(source.base_head.state_dict())
            inputs=BoundInputs({},check_budget=check,read_receipt=lambda r:None)
            features,identity=inputs.conditions(p['source'],device=source._engine.device)
            require(identity==p['identity'],'Fixed same TRAIN source and noise identity')
            conditions_hash=_tree_hash(features)
            b=p['point_package_binding'];require(file_binding(b['path'])==b,'Frozen parameter-only point package')
            with np.load(b['path'],allow_pickle=False) as z:points={name:tuple(z[name+'_'+block].copy() for block in ('DC','AC')) for name in p['points']}
            b=p['baseline_generation_binding'];require(file_binding(b['path'])==b,'Frozen target-free baseline outputs')
            with np.load(b['path'],allow_pickle=False) as z:baseline={k:z[k].copy() for k in ('candidate','reference')}
            for point in p['points']:
                start=time.monotonic();folder=root/point;folder.mkdir(exist_ok=False);counts[point]=dict(reference=0,candidate=0)
                adapter=clone_point_adapter(source.adapter,points[point])
                require(all(a.data_ptr()!=b.data_ptr() for a,b in zip(source.adapter.parameters(),adapter.parameters())),'Distinct point leaf storage')
                e=WhitenedArmExecutor(source.reference,source.candidate,base_head=source.base_head,adapter=adapter,origin='prospective_component')
                before=_tree_hash(adapter.state_dict());actual_parameter_hash=_tree_hash(dict(adapter.named_parameters()))
                require(actual_parameter_hash==p['point_parameter_hashes'][point],'Actual installed finite parameter bytes')
                noise=make_noise_schedule(1,p['noise_seed'],device=e._engine.device);noise_hash=_tree_hash([dict(initial=n.initial,prefix=n.prefix) for n in noise])
                hooks=[]
                with e.graph_session(deadline_monotonic=token['worker_deadline'],cancelled=lambda:(check() or False)) as session:
                    try:
                        hooks=[e.reference.register_forward_pre_hook(lambda m,a:tick('reference')),e.candidate.register_forward_pre_hook(lambda m,a:tick('candidate'))]
                        result=session.run(features,noise,build_graph=False)
                    finally:
                        for hook in hooks:hook.remove()
                _verify_rollout(result,e._engine.arm,e._engine.protected)
                require(counts[point]==dict(reference=800,candidate=800) and not result['build_graph'] and all(not result[k].requires_grad for k in ('candidate_committed','reference_committed')),'Complete graph-free own-history finite case')
                arrays={k:result[k].detach().cpu().numpy().copy() for k in ('reference_committed','candidate_committed')}
                for i in range(4):
                    for track in ('reference','candidate'):
                        arrays[f'{track}_window_{i}']=result[track+'_windows'][i].cpu().numpy().copy()
                        arrays[f'{track}_prefix_{i}']=result[track+'_prefix_history'][i]['gt'].cpu().numpy().copy()
                        arrays[f'{track}_mask_{i}']=result[track+'_prefix_history'][i]['outpainting_mask'].cpu().numpy().copy()
                    arrays[f'noise_initial_{i}']=noise[i].initial.cpu().numpy().copy();arrays[f'noise_prefix_{i}']=noise[i].prefix.cpu().numpy().copy()
                protection=_verify_arrays(arrays,np)
                require(np.array_equal(arrays['reference_committed'],baseline['reference']),'Independent reference exact at every point')
                if point=='baseline':require(np.array_equal(arrays['candidate_committed'],baseline['candidate']),'Fresh unperturbed baseline exact old archive')
                e._guard_fixed(values=True);source._guard_fixed(values=True);check()
                require(_tree_hash(adapter.state_dict())==before and _tree_hash(source.adapter.state_dict())==original and _tree_hash(source.base_head.state_dict())==base
                    and _tree_hash(features)==conditions_hash and _tree_hash([dict(initial=n.initial,prefix=n.prefix) for n in noise])==noise_hash,'Immutable point, original source, input and noise')
                arrayfile=folder/'capture_arrays_v1.npz'
                with arrayfile.open('xb') as f:np.savez_compressed(f,**arrays)
                receipt=dict(schema='c010_range_finite_capture_v1',point=point,identity=identity,fields=1600,counts=counts[point],global_fields=fields,
                    parameters_hash=actual_parameter_hash,source_parameters_hash=parameter_hash,copy_unchanged=True,source_unchanged=True,
                    conditions_sha256=conditions_hash,noise_sha256=noise_hash,protection=protection,own_history_verified=True,
                    reference_exact_old=True,baseline_candidate_exact_old=point=='baseline',build_graph=False,AD=0,optimizer_instances=0,committed_updates=0,
                    target_archive_payload_reads=0,temporary_finite_point=point!='baseline',seconds=time.monotonic()-start,arrays_binding=file_binding(arrayfile))
                bounded_json(folder/'capture_manifest_v1.json',receipt)
                records.append(dict(point=point,manifest_binding=file_binding(folder/'capture_manifest_v1.json')))
                del e,adapter,session,result,arrays,noise
            source._guard_fixed(values=True);check()
            require(fields==4800 and len(records)==3 and forbidden==0 and _tree_hash(source.adapter.state_dict())==original and _tree_hash(source.base_head.state_dict())==base
                and model_hash(source.reference)==model_hash(source.candidate)==q['parent']['expected_model_state_sha256_from_archive']
                and all(a.grad is None for m in (source.reference,source.candidate,source.base_head,source.adapter) for a in m.parameters()),'Complete original source and parent final state')
            torch.cuda.synchronize()
            bounded_json(root/'worker_result_v1.json',dict(schema='c010_range_finite_worker_v1',protocol_sha256=token['protocol_sha256'],attempt_nonce=token['nonce'],failure=None,
                actual_fields=fields,points=records,all_original_states_unchanged=True,all_point_copies_unchanged=True,AD=0,optimizer_instances=0,committed_updates=0,
                target_archive_payload_reads=0,original_label_payload_reads=0,development_label_payload_reads=0,sealed_label_payload_reads=0,
                temporary_finite_parameter_points=2,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),queued_actions=[]))
    except BaseException as exc:
        bounded_json(root/'worker_failure_v1.json',dict(failure=dict(type=type(exc).__name__,message=str(exc)),point=point,attempted_fields=fields,counts=counts,
            completed_points=records,forbidden_API_attempts=forbidden,committed_updates=0,target_archive_payload_reads=0,queued_actions=[]));raise
