"""Same snapshot restore with process-owned repeat loading; raw metrics unchanged."""
from utils.c010_split_quality_capture_v1 import validate_snapshot,capture,measure_capture
from utils.c010_es_owned_process import file_binding,require


def restore_real_endpoint(p,scheme,check):
    import torch
    from utils.c010_split_V_optimizer_v1 import load_scheme_components
    from utils.c010_repeat_parent_loader_v1 import load_original_parents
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
