"""Dedicated parameter-block restoration and same independent-history capture."""
from pathlib import Path
from utils import c010_branch_intervention_contract_v3 as C
from utils.c010_es_owned_process import bounded_json,file_binding,require


def load_into_adapter(p,variant,adapter,check):
    """Only substitute two fixed arrays; no optimizer or trained-step semantics."""
    import numpy as np
    import torch
    from utils.c010_arm_zero_update_pipeline import _tree_hash
    descriptor=C.component_identity(p,variant);v=p['variants'][variant];check()
    require(file_binding(v['manifest_binding']['path'])==v['manifest_binding'] and file_binding(v['arrays_binding']['path'])==v['arrays_binding'],'Exact prepared component files')
    m=C.read(v['manifest_binding']['path'])
    require(m['schema']=='c010_diagnostic_parameter_block_intervention_v1' and m['variant']==variant and m['trained_endpoint'] is False
        and m['contains_optimizer'] is m['contains_global_training_step'] is False and m['components']==descriptor['components']
        and m['source_lineage']==v['source_lineage'] and m['parameter_sha256']==v['parameter_sha256'],'Exact dedicated mixed-component provenance')
    values={}
    with np.load(v['arrays_binding']['path'],allow_pickle=False) as z:
        require(set(z.files)=={'V_DC','V_AC'},'No optimizer/counters in component payload')
        for name,shape in (('V_DC',(24,65)),('V_AC',(24,64))):
            a=z[name];q=getattr(adapter,name);require(a.shape==tuple(q.shape)==shape and a.dtype==np.float32 and np.isfinite(a).all() and q.dtype==torch.float32,'Exact finite branch shapes and precision')
            values[name]=torch.from_numpy(a.copy())
    require(_tree_hash(values)==v['parameter_sha256'],'Prepared mixed parameter content')
    with torch.no_grad():
        for name,value in values.items():getattr(adapter,name).copy_(value)
    require(_tree_hash({n:getattr(adapter,n) for n in values})==v['parameter_sha256'],'Actual installed mixed parameter content')
    check();return descriptor


def restore_component_variant(p,variant,check):
    C.component_identity(p,variant);check()
    from utils.c010_split_V_optimizer_v1 import load_scheme_components
    from utils.c010_repeat_parent_loader_v1 import load_original_parents
    from utils.c010_whitened_arm_executor_v3 import WhitenedArmExecutor
    base,adapter,lineage=load_scheme_components('fresh_symmetric_whitened',p['factory_handoff_binding'])
    lineage['actual_parent_checkpoint_verified']=True
    require(lineage==p['variants'][variant]['source_lineage'],'Original C32 geometry/base and parent lineage')
    descriptor=load_into_adapter(p,variant,adapter,check)
    old=load_original_parents(dict(common=dict(parent=p['parent']),source_bindings=p['parent_loader_source_bindings']),check_budget=check)
    e=WhitenedArmExecutor(old.reference,old.candidate,base_head=base,adapter=adapter,origin='prospective_component')
    return e,descriptor


def capture(e,features,noises,task,p,folder,deadline,check,on_field=None):
    import numpy as np
    import torch
    from utils.c010_arm_dual_executor import make_noise_schedule
    from utils.c010_arm_zero_update_pipeline import _tree_hash,_verify_arrays
    from utils.c010_branch_intervention_contract_v3 import case_check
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
        m=dict(schema='c010_branch_intervention_capture_v2',origin=C.ORIGIN,index=task['index'],case_index=task['case_index'],variant=task['variant'],identity=task['identity'],
            component_identity=C.component_identity(p,task['variant']),fields=1600,updates=0,AD=0,label_payload_reads=0,
            counts=dict(result['counts']),protection=protection,build_graph=False,temporary_hooks_removed=True,
            conditions_sha256=before_features,noise_sha256=before_noise,base_sha256=before_base,adapter_sha256=before_new,arrays_binding=file_binding(path))
        case_check(p,m);bounded_json(folder/'capture_manifest_v1.json',m)
        return dict(**m,manifest=m,manifest_binding=file_binding(folder/'capture_manifest_v1.json'))
    except BaseException as exc:
        bounded_json(folder/'capture_failure_v1.json',dict(status='NEW_CAPTURE_STOP',attempted_fields=calls,error=str(exc),updates=0,AD=0,partial_outputs_scoreable=False));raise
    finally:
        for h in hooks:h.remove()



# The frozen original raw metric producer has no trained-endpoint identity dependency.
from utils.c010_W544_quality_capture_v1 import measure_capture
