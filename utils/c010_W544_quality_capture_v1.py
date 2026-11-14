"""W544-only inference restore and original protected capture/metric producer."""
from pathlib import Path
from utils.c010_es_owned_process import bounded_json,file_binding,require


def restore_real_endpoint(p,scheme,check):
    from utils import c010_W544_quality_contract_v1 as C
    C.validate_bound_learning(p);require(scheme==C.W,'W544 only');check()
    import torch
    from utils.c010_W32_continuation_readback_v2 import read_snapshot
    from utils.c010_split_V_optimizer_v1 import load_scheme_components
    from utils.c010_repeat_parent_loader_v1 import load_original_parents
    from utils.c010_whitened_arm_executor_v3 import WhitenedArmExecutor
    train=C.T.load(p['endpoint']['training_protocol_binding']['path']);row=p['endpoint']['snapshot']
    bundle=read_snapshot(train,row,544,'prospective_learning',Path(p['learning_completion_binding']['path']).parent)
    base,adapter,lineage=load_scheme_components(scheme,p['factory_handoff_binding'])
    lineage['actual_parent_checkpoint_verified']=True
    require(lineage==p['endpoint']['lineage'],'Same own geometry/base lineage')
    with torch.no_grad():
        adapter.V_DC.copy_(bundle['new_parameters']['V_DC']);adapter.V_AC.copy_(bundle['new_parameters']['V_AC'])
    del bundle
    old=load_original_parents(dict(common=dict(parent=p['parent']),source_bindings=p['parent_loader_source_bindings']),check_budget=check)
    e=WhitenedArmExecutor(old.reference,old.candidate,base_head=base,adapter=adapter,origin='prospective_component')
    return e,row['new_parameter_sha256']


def capture(e,features,noises,task,p,folder,deadline,check,on_field=None):
    import numpy as np
    import torch
    from utils.c010_arm_dual_executor import make_noise_schedule
    from utils.c010_arm_zero_update_pipeline import _tree_hash,_verify_arrays
    from utils.c010_W544_quality_contract_v1 import case_check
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
        m=dict(schema='c010_W544_quality_capture_v1',origin='prospective_quality',index=task['index'],scheme=task['scheme'],identity=task['identity'],endpoint_absolute_step=544,restored_absolute_step=32,updates_since_resume=512,
            endpoint_snapshot=p['endpoint']['snapshot'],fields=1600,updates=0,AD=0,label_payload_reads=0,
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
