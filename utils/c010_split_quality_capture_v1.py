"""Explicit new-parameter step32 restoration and condition-only capture.

No training/optimizer/gradient API. Old generic34392 capture metadata is not
relabelled: only its immutable raw-array/protection format is reused.
"""
from pathlib import Path
import time
from utils.c010_es_owned_process import bounded_json,file_binding,require


def validate_snapshot(bundle,scheme,lineage,expected_origin):
    import torch
    from utils.c010_arm_zero_update_pipeline import _tree_hash
    require(bundle['schema']=='c010_new_V_Adam_snapshot_v1' and bundle['origin']==expected_origin
        and bundle['scheme']==scheme and type(bundle['step']) is int and bundle['step']==32,'Exact step32 snapshot origin/scheme')
    require(bundle['lineage']==lineage and set(bundle['new_parameters'])=={'V_DC','V_AC'},'Exact geometry/base/new-parameter lineage')
    for name,shape in (('V_DC',(24,65)),('V_AC',(24,64))):
        q=bundle['new_parameters'][name]
        require(q.device.type=='cpu' and q.dtype==torch.float32 and tuple(q.shape)==shape and torch.isfinite(q).all(),'Finite two-block FP32 snapshot')
    return _tree_hash(bundle['new_parameters'])


def restore_real_endpoint(p,scheme,check):
    import torch
    from utils.c010_split_V_optimizer_v1 import load_scheme_components
    from utils.c010_es_bound_inputs import load_original_parents
    from utils.c010_whitened_arm_executor_v3 import WhitenedArmExecutor
    from utils.c010_split_quality_contract_v1 import validate_bound_learning
    validate_bound_learning(p);row=p['endpoints'][scheme];check()
    require(file_binding(row['snapshot']['binding']['path'])==row['snapshot']['binding'],'Actual endpoint bytes')
    bundle=torch.load(row['snapshot']['binding']['path'],map_location='cpu',weights_only=True)
    sha=validate_snapshot(bundle,scheme,row['lineage'],'prospective_learning')
    require(sha==row['snapshot']['new_parameter_sha256'],'New parameter tree hash')
    base,adapter,lineage=load_scheme_components(scheme,p['factory_handoff_binding'])
    lineage['actual_parent_checkpoint_verified']=True;require(lineage==row['lineage'],'Restore own U/W geometry and frozen C32 base')
    # This is loading an already learned inference copy, never a learning step.
    with torch.no_grad():
        adapter.V_DC.copy_(bundle['new_parameters']['V_DC']);adapter.V_AC.copy_(bundle['new_parameters']['V_AC'])
    del bundle
    old=load_original_parents(dict(common=dict(parent=p['parent']),source_bindings=p['parent_loader_source_bindings']),check_budget=check)
    e=WhitenedArmExecutor(old.reference,old.candidate,base_head=base,adapter=adapter,origin='prospective_component');del old
    return e,sha


def capture(e,features,noises,task,p,folder,deadline,check,on_field=None):
    import numpy as np
    import torch
    from utils.c010_arm_dual_executor import make_noise_schedule
    from utils.c010_arm_zero_update_pipeline import _tree_hash,_verify_arrays
    from utils.c010_split_quality_contract_v1 import case_check
    folder=Path(folder);folder.mkdir(exist_ok=False);calls=dict(reference=0,candidate=0);hooks=[]
    expected=make_noise_schedule(1,task['identity']['seed'],device=e._engine.device)
    require(all(torch.equal(a.initial,b.initial) and torch.equal(a.prefix,b.prefix) for a,b in zip(noises,expected)) and len(noises)==4,'Original declared seed/noise schedule')
    before_features=_tree_hash(features);before_noise=_tree_hash([dict(initial=n.initial,prefix=n.prefix) for n in noises])
    before_base=_tree_hash(e.base_head.state_dict());before_new=_tree_hash(e.adapter.state_dict())
    def tick(track):
        check();require(calls[track]<800 and sum(calls.values())<1600,'No extra fields per complete case')
        if on_field is not None:on_field()
        calls[track]+=1
    try:
        with e.graph_session(deadline_monotonic=deadline,cancelled=lambda:(check() or False)) as session:
            hooks=[e.reference.register_forward_pre_hook(lambda m,a:tick('reference')),e.candidate.register_forward_pre_hook(lambda m,a:tick('candidate'))]
            try:result=session.run(features,noises,build_graph=False)
            finally:
                for h in hooks:h.remove()
                hooks=[]
        require(calls==dict(reference=800,candidate=800) and not result['build_graph']
            and all(not result[name].requires_grad for name in ('reference_committed','candidate_committed')),'Complete graph-free generation')
        require(before_features==_tree_hash(features) and before_noise==_tree_hash([dict(initial=n.initial,prefix=n.prefix) for n in noises])
            and before_base==_tree_hash(e.base_head.state_dict()) and before_new==_tree_hash(e.adapter.state_dict()),'Frozen inference state/input')
        arrays={name:result[name].detach().cpu().numpy().copy() for name in ('reference_committed','candidate_committed')}
        for i in range(4):
            for track in ('reference','candidate'):
                arrays[f'{track}_window_{i}']=result[track+'_windows'][i].detach().cpu().numpy().copy()
                arrays[f'{track}_prefix_{i}']=result[track+'_prefix_history'][i]['gt'].detach().cpu().numpy().copy()
                arrays[f'{track}_mask_{i}']=result[track+'_prefix_history'][i]['outpainting_mask'].detach().cpu().numpy().copy()
            arrays[f'noise_initial_{i}']=noises[i].initial.detach().cpu().numpy().copy();arrays[f'noise_prefix_{i}']=noises[i].prefix.detach().cpu().numpy().copy()
        protection=_verify_arrays(arrays,np);check()
        path=folder/'capture_arrays_v1.npz'
        with path.open('xb') as stream:np.savez(stream,**arrays)
        m=dict(schema='c010_split_quality_capture_v1',index=task['index'],scheme=task['scheme'],identity=task['identity'],endpoint_update=32,
            endpoint_snapshot=p['endpoints'][task['scheme']]['snapshot'],fields=1600,updates=0,AD=0,label_payload_reads=0,
            counts=dict(result['counts']),protection=protection,build_graph=False,temporary_hooks_removed=True,
            conditions_sha256=before_features,noise_sha256=before_noise,base_sha256=before_base,adapter_sha256=before_new,arrays_binding=file_binding(path))
        case_check(p,m);bounded_json(folder/'capture_manifest_v1.json',m)
        return dict(**m,manifest=m,manifest_binding=file_binding(folder/'capture_manifest_v1.json'))
    except BaseException as exc:
        bounded_json(folder/'capture_failure_v1.json',dict(status='NEW_CAPTURE_STOP',attempted_fields=calls,error=str(exc),updates=0,AD=0,partial_outputs_scoreable=False));raise
    finally:
        for h in hooks:h.remove()


def measure_capture(m,arrays,label):
    """Original metric producer, unchanged; callable with explicit CPU fixtures."""
    import hashlib
    import json
    import numpy as np
    from utils.c010_arm_zero_update_pipeline import _verify_arrays,_numpy_hash
    from utils.c010_arm_screen_metrics import produce
    require(_verify_arrays(arrays,np)==m['protection'],'Raw arrays preserve expected independent histories/protected values')
    noise=[{key:_numpy_hash(arrays[f'noise_{key}_{i}']) for key in ('initial','prefix')} for i in range(4)]
    require(hashlib.sha256(json.dumps(noise,sort_keys=True,separators=(',',':')).encode()).hexdigest()==m['noise_sha256'],'Exact raw noise digest')
    return {name:produce(arrays[track+'_committed'][0],np.asarray(label['target']),{k:np.asarray(v) for k,v in label['statistics'].items()},label['source'],
        conditions_sha256=m['conditions_sha256'],noise_sha256=m['noise_sha256']) for name,track in (('baseline','reference'),('candidate','candidate'))}
