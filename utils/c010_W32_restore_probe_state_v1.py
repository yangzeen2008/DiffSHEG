"""Restore the original own state in a read-only Adam wrapper. No step allowed."""
import copy
import torch
from utils import c010_W32_restore_probe_v1 as C
from utils.c010_W32_Adam_restore_v1 import validate_bundle
from utils.c010_split_V_optimizer_v1 import VAdam,NAMES,cpu
from utils.c010_arm_zero_update_pipeline import _tree_hash
from utils.c010_es_owned_process import require,file_binding


class ReadOnlyW32State(VAdam):
    def __init__(self,e,p,scope,check):
        C.admit(p,scope);C.sources(p);check()
        b=p['source_endpoint']['binding'];require(file_binding(b['path'])==b,'Own actual W32 checkpoint')
        saved=torch.load(b['path'],map_location='cpu',weights_only=True)
        proof=validate_bundle(saved,lineage=p['source_lineage'],rate=p['source_rate'],origin='prospective_learning',parameter_sha=p['source_endpoint']['new_parameter_sha256'])
        # Same VAdam construction + exact parameter/moment restoration as W32Adam.
        # Dedicated diagnostic admission above does not enable any training gate.
        super().__init__(e,C.W,p['source_rate'],p['source_lineage'],origin='prospective_learning',check=check)
        with torch.no_grad():
            for name,q in zip(NAMES,self.params):q.copy_(saved['new_parameters'][name].to(q.device))
        self.optimizer.load_state_dict(copy.deepcopy(saved['optimizer']));self.step=32;self.expected=self._snapshot_params()
        restored=self.state();require(_tree_hash(restored['new_parameters'])==proof['parameter_sha256'] and _tree_hash(restored['optimizer'])==proof['optimizer_sha256'],'Exact GPU parameter and Adam moment roundtrip')
        self.restoration=dict(schema='c010_W32_read_only_restoration_v1',origin='actual_zero_update_restore_probe',source_binding=b,
            absolute_step=32,parameters_exact=True,optimizer_state_exact=True,**proof)
        self.guard()

    def state(self):return dict(schema='c010_W32_read_only_state_v1',origin='actual_zero_update_restore_probe',absolute_step=self.step,new_parameters=cpu(dict(zip(NAMES,self.params))),optimizer=cpu(self.optimizer.state_dict()))
    def ticket(self,*a,**kw):raise ValueError('Restore probe has no update ticket')
    def apply(self,*a,**kw):raise ValueError('Restore probe cannot apply gradients')
    def save(self,*a,**kw):raise ValueError('Restore probe cannot publish a training snapshot')
