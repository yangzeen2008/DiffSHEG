"""Four new fixed candidates with independent histories and cached-baseline checks."""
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
    from utils.c010_whitened_arm_executor_v3 import WhitenedArmExecutor
    from utils.c010_arm_zero_update_pipeline import _tree_hash
    from utils.c010_graph_free_rollout_v1 import arrays_from_rollout,verify_inference_rollout
    from utils.c010_range_finite_capture_v2 import clone_point_adapter
    from utils.c010_cached_baseline_pair_v1 import verify_pair_arrays,verify_baseline_manifest
    from utils.c010_range_finite_readback_v1 import read
    from assets.measure_c010_e095_fixed_risk_v1 import model_hash
    root=Path(token['output_dir']);fields=0;forbidden=0;counts={};records=[];case=None
    def deny(*a,**kw):
        nonlocal forbidden
        forbidden+=1;raise ValueError('No optimizer or AD in common-direction finite validation')
    def tick(track):
        nonlocal fields
        check();require(fields<6400,'Four-case total6400 cap');fields+=1
        counts[case][track]+=1;require(counts[case][track]<=800,'Exact per-track cap')
    try:
        require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=p['limits']['minimum_free_GPU_bytes'],'Original GPU floor')
        torch.cuda.reset_peak_memory_stats()
        with patch.object(torch.optim.Optimizer,'__init__',deny),patch.object(torch.autograd,'grad',deny),patch.object(torch.autograd,'backward',deny),patch.object(torch.Tensor,'backward',deny),torch.no_grad():
            q=Q.load(p['quality_protocol_binding']['path']);source,param_hash=restore_real_endpoint(q,Q.W,check)
            require(param_hash==p['expected_original_parameter_hash'],'Same immutable W544 point')
            original=_tree_hash(source.adapter.state_dict());base=_tree_hash(source.base_head.state_dict())
            inputs=BoundInputs({},check_budget=check,read_receipt=lambda r:None)
            b=p['point_package_binding'];require(file_binding(b['path'])==b,'One frozen common FP32 candidate')
            with np.load(b['path'],allow_pickle=False) as z:point=tuple(z['plus_'+k].copy() for k in ('DC','AC'))
            for row in p['cohort']:
                case=f"source_{row['index']:02d}_plus";folder=root/case;folder.mkdir(exist_ok=False);counts[case]=dict(reference=0,candidate=0)
                mb=row['baseline_manifest_binding'];ab=row['baseline_arrays_binding']
                require(file_binding(mb['path'])==mb and file_binding(ab['path'])==ab,'Bound saved baseline bytes')
                verify_baseline_manifest(read(mb['path']),row,param_hash)
                with np.load(ab['path'],allow_pickle=False) as z:baseline={k:z[k].copy() for k in z.files}
                features,identity=inputs.conditions(row['source'],device=source._engine.device)
                conditions_hash=_tree_hash(features);require(identity==row['identity'] and conditions_hash==row['baseline_conditions_sha256'],'Same source conditions as cache')
                adapter=clone_point_adapter(source.adapter,point)
                e=WhitenedArmExecutor(source.reference,source.candidate,base_head=source.base_head,adapter=adapter,origin='prospective_component')
                before=_tree_hash(adapter.state_dict());actual_hash=_tree_hash(dict(adapter.named_parameters()))
                require(actual_hash==p['candidate_parameter_hash'],'Exact installed common candidate bytes')
                noise=make_noise_schedule(1,identity['seed'],device=e._engine.device);noise_hash=_tree_hash([dict(initial=n.initial,prefix=n.prefix) for n in noise])
                require(noise_hash==row['baseline_noise_sha256'],'Original cached noise identity')
                with e.graph_session(deadline_monotonic=token['worker_deadline'],cancelled=lambda:(check() or False)) as session:
                    hooks=[]
                    try:
                        hooks=[e.reference.register_forward_pre_hook(lambda m,a:tick('reference')),e.candidate.register_forward_pre_hook(lambda m,a:tick('candidate'))]
                        result=session.run(features,noise,build_graph=False)
                    finally:
                        for hook in hooks:hook.remove()
                require(counts[case]==dict(reference=800,candidate=800) and not result['build_graph'],'Complete independent graph-free own history')
                arrays=arrays_from_rollout(result,noise);path=folder/'capture_arrays_v1.npz'
                with path.open('xb') as f:np.savez_compressed(f,**arrays)
                bounded_json(folder/'raw_capture_receipt_v1.json',dict(case=case,fields=1600,global_fields=fields,semantic_validation='PENDING_NOT_SCOREABLE',arrays_binding=file_binding(path)))
                protection=verify_inference_rollout(result,arrays);pair=verify_pair_arrays(baseline,arrays)
                e._guard_fixed(values=True);source._guard_fixed(values=True);check()
                require(_tree_hash(adapter.state_dict())==before and _tree_hash(source.adapter.state_dict())==original
                    and _tree_hash(source.base_head.state_dict())==base and _tree_hash(features)==conditions_hash,'Immutable copy/source/input')
                m=dict(case=case,cohort_index=row['index'],point='plus',identity=identity,fields=1600,global_fields=fields,counts=counts[case],
                    parameters_hash=actual_hash,source_parameters_hash=param_hash,conditions_sha256=conditions_hash,noise_sha256=noise_hash,
                    copy_unchanged=True,source_unchanged=True,own_history_verified=True,protection=protection,pair_protection=pair,
                    baseline_manifest_binding=mb,baseline_arrays_binding=ab,build_graph=False,AD=0,optimizer_instances=0,committed_updates=0,
                    target_archive_parses=0,arrays_binding=file_binding(path))
                bounded_json(folder/'capture_manifest_v1.json',m);records.append(dict(case=case,manifest_binding=file_binding(folder/'capture_manifest_v1.json')))
                del e,adapter,result,session,arrays,baseline,features,noise
            source._guard_fixed(values=True);check()
            require(fields==6400 and len(records)==4 and forbidden==0 and _tree_hash(source.adapter.state_dict())==original
                and _tree_hash(source.base_head.state_dict())==base and model_hash(source.reference)==model_hash(source.candidate)==q['parent']['expected_model_state_sha256_from_archive']
                and all(a.grad is None for m in (source.reference,source.candidate,source.base_head,source.adapter) for a in m.parameters()),'Four immutable new candidates only')
            torch.cuda.synchronize()
            bounded_json(root/'worker_result_v1.json',dict(schema='c010_common_finite_worker_v1',protocol_sha256=token['protocol_sha256'],attempt_nonce=token['nonce'],failure=None,
                actual_fields=fields,cases=records,saved_baselines_reused=4,all_original_states_unchanged=True,all_point_copies_unchanged=True,
                AD=0,optimizer_instances=0,committed_updates=0,target_archive_parses=0,new_direct_label_payload_reads=0,
                unique_nonbaseline_parameter_points=1,nonbaseline_copy_instances=4,
                peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),queued_actions=[]))
    except BaseException as exc:
        bounded_json(root/'worker_failure_v1.json',dict(failure=dict(type=type(exc).__name__,message=str(exc)),case=case,attempted_fields=fields,completed_cases=records,
            counts=counts,forbidden_API_attempts=forbidden,target_archive_parses=0,committed_updates=0,queued_actions=[]));raise
