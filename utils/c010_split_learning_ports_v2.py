"""Same U/W ports with a process-owned repeat loader; no training at import."""
import gc
import torch
from utils.c010_split_learning_ports_v1 import RealPorts as OriginalPorts
from utils.c010_split_learning_ports_v1 import read,SCHEMES,bounded_json,file_binding,require,load_scheme_components,VAdam


class RealPorts(OriginalPorts):
    def initialize(self,scheme):
        self.check();require(scheme in SCHEMES and scheme not in self.lineages,'Each scheme initialized once')
        if self.e is not None:
            require(self.stepper.step==32,'Previous scheme complete before switching')
            self._parents();self.e=self.stepper=None;gc.collect();torch.cuda.empty_cache()
        from utils.c010_repeat_parent_loader_v1 import load_original_parents,checked_bytes
        from utils.c010_original_source_adapter import load_joined_training
        from utils.c010_whitened_arm_executor_v3 import WhitenedArmExecutor
        if self.source is None:
            original=read(self.p['original_candidate_binding']['path'])
            require(file_binding(self.p['original_candidate_binding']['path'])==self.p['original_candidate_binding'],'Exact joined training source plan')
            self.source,join=load_joined_training(original,check_budget=self.check)
            bounded_json(self.root/'original_training_join_v1.json',join)
        old=load_original_parents(dict(common=dict(parent=self.p['parent']),source_bindings=self.p['parent_loader_source_bindings']),check_budget=self.check)
        base,adapter,lineage=load_scheme_components(scheme,self.p['factory_handoff_binding'])
        self.e=WhitenedArmExecutor(old.reference,old.candidate,base_head=base,adapter=adapter,origin='prospective_component');del old
        lineage['actual_parent_checkpoint_verified']=True;self.lineages[scheme]=lineage;self.current_scheme=scheme
        self.stepper=VAdam(self.e,scheme,self.p['design']['optimizer']['LR_fixed_for_each_scheme'][scheme],lineage,origin=self.origin,check=self.check)
        self.optimizer_instances+=1
        (self.root/scheme).mkdir(exist_ok=False)
