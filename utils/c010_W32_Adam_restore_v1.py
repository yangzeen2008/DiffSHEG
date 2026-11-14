"""Own W32 Adam restoration component. No parent loader or training launcher."""
import copy
from pathlib import Path
import torch
from utils import c010_W32_extension_contract_v1 as C
from utils.c010_split_V_optimizer_v1 import VAdam,NAMES,SHAPES,cpu
from utils.c010_arm_zero_update_pipeline import _tree_hash
from utils.c010_es_owned_process import file_binding,require


def validate_bundle(bundle,*,lineage,rate,origin,parameter_sha=None):
    require(bundle['schema']=='c010_new_V_Adam_snapshot_v1' and bundle['origin']==origin and bundle['scheme']==C.W
        and type(bundle['step']) is int and bundle['step']==32 and bundle['lineage']==lineage and set(bundle['new_parameters'])==set(NAMES),'Only exact own W32 source, not U or fresh state')
    opt=bundle['optimizer'];require(set(opt['state'])=={0,1} and len(opt['param_groups'])==1,'Two complete moment states')
    group=opt['param_groups'][0]
    require(group['params']==[0,1] and group['lr']==rate and tuple(group['betas'])==(.9,.999) and group['eps']==1e-8
        and group['weight_decay']==0 and group['foreach'] is False and group['amsgrad'] is group['maximize'] is False,'Unchanged actual Adam configuration')
    for i,(name,shape) in enumerate(zip(NAMES,SHAPES)):
        q=bundle['new_parameters'][name];state=opt['state'][i]
        require(torch.is_tensor(q) and q.dtype==torch.float32 and q.device.type=='cpu' and tuple(q.shape)==shape and torch.isfinite(q).all(),'Finite CPU saved parameter')
        require(set(state)=={'step','exp_avg','exp_avg_sq'} and torch.is_tensor(state['step']) and state['step'].numel()==1 and float(state['step'])==32,'Exact own step32 moments')
        for key in ('exp_avg','exp_avg_sq'):
            v=state[key];require(torch.is_tensor(v) and v.dtype==q.dtype and v.shape==q.shape and v.device.type=='cpu' and torch.isfinite(v).all(),'Finite matching moment tensor')
        require(torch.all(state['exp_avg_sq']>=0),'Nonnegative own second moment')
    sha=_tree_hash(bundle['new_parameters'])
    if parameter_sha is not None:require(sha==parameter_sha,'Exact learned parameter content')
    return dict(parameter_sha256=sha,optimizer_sha256=_tree_hash(opt))


def inspect_actual_source(p):
    """Read small checkpoint only; no optimizer/component instantiation."""
    b=p['source_endpoint']['binding'];require(file_binding(b['path'])==b,'Own source bytes')
    value=torch.load(b['path'],map_location='cpu',weights_only=True)
    proof=validate_bundle(value,lineage=p['source_lineage'],rate=p['design']['learning_rate'],origin='prospective_learning',parameter_sha=p['source_endpoint']['new_parameter_sha256'])
    require(file_binding(b['path'])==b and not torch.cuda.is_initialized(),'CPU read-only source validation')
    return proof


class W32Adam(VAdam):
    def __init__(self,component,*,origin,check,p=None,scope=None,fixture_bundle=None,fixture_lineage=None,fixture_rate=None):
        if origin=='prospective_learning':
            C.admit(p,scope);C.sources(p)  # before checkpoint read and optimizer
            require(fixture_bundle is fixture_lineage is fixture_rate is None,'No injected real state')
            b=p['source_endpoint']['binding'];require(file_binding(b['path'])==b,'Exact own actual state')
            bundle=torch.load(b['path'],map_location='cpu',weights_only=True);lineage=p['source_lineage'];rate=p['design']['learning_rate'];parameter_sha=p['source_endpoint']['new_parameter_sha256']
        else:
            require(origin=='synthetic_fixture' and getattr(component,'origin',None)=='synthetic_fixture' and p is scope is None,'Disposable CPU fixture component only')
            bundle=fixture_bundle;lineage=fixture_lineage;rate=fixture_rate;b=dict(origin='synthetic_fixture');parameter_sha=None
        proof=validate_bundle(bundle,lineage=lineage,rate=rate,origin=origin,parameter_sha=parameter_sha)
        super().__init__(component,C.W,rate,lineage,origin=origin,check=check)
        with torch.no_grad():
            for name,q in zip(NAMES,self.params):q.copy_(bundle['new_parameters'][name].to(q.device))
        self.optimizer.load_state_dict(copy.deepcopy(bundle['optimizer']));self.step=32;self.expected=self._snapshot_params();self.source_binding=copy.deepcopy(b)
        actual_params=cpu(dict(zip(NAMES,self.params)));actual_opt=cpu(self.optimizer.state_dict())
        require(_tree_hash(actual_params)==proof['parameter_sha256'] and _tree_hash(actual_opt)==proof['optimizer_sha256'],'Exact restored parameters AND moments, not fresh Adam')
        self.restoration=dict(schema='c010_W32_Adam_restore_receipt_v1',origin=origin,scheme=C.W,absolute_step=32,source_binding=copy.deepcopy(b),
            **proof,optimizer_state_exact=True,parameters_exact=True,fields_before_restore=0,updates_since_resume=0)
        self.guard()

    def ticket(self,task):
        require(type(task['absolute_step']) is int and type(task['relative_step']) is int and task['absolute_step']==self.step+1 and task['relative_step']==task['absolute_step']-32
            and 33<=task['absolute_step']<=544,'Strict absolute continuation index')
        return super().ticket(dict(task,scheme=C.W,step=task['absolute_step']))

    def _save(self,folder):
        self.guard();require(self.pending is None and 32<=self.step<=544,'Owned continuation snapshot boundary')
        opt=cpu(self.optimizer.state_dict());require(set(opt['state'])=={0,1} and all(float(s['step'])==self.step for s in opt['state'].values()),'Absolute Adam bias-correction step retained')
        bundle=dict(schema='c010_W32_extension_Adam_snapshot_v1',origin=self.origin,scheme=C.W,absolute_step=self.step,relative_step=self.step-32,
            source_endpoint_binding=self.source_binding,new_parameters=cpu(dict(zip(NAMES,self.params))),optimizer=opt,lineage=self.lineage)
        path=Path(folder)/f'absolute_{self.step:06d}.pt'
        with path.open('xb') as stream:torch.save(bundle,stream)
        return dict(schema='c010_W32_extension_snapshot_row_v1',origin=self.origin,scheme=C.W,absolute_step=self.step,relative_step=self.step-32,
            binding=file_binding(path),new_parameter_sha256=_tree_hash(bundle['new_parameters']),source_endpoint_binding=self.source_binding)
