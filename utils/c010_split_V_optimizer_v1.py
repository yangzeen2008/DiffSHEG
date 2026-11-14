"""New3096-coordinate Adam/snapshot component; no parent or training launcher.

Only explicit callers can instantiate an optimizer. Tests use disposable tensor
fixtures, never learned candidate weights. U and W geometry lineage is distinct.
"""
import copy
import math
from pathlib import Path

import torch

from utils.c010_es_owned_process import require,file_binding
from utils.c010_arm_zero_update_pipeline import _tree_hash

SHAPES=((24,65),(24,64))
NAMES=('V_DC','V_AC')
U='fresh_unwhitened'
W='fresh_symmetric_whitened'


def load_scheme_components(scheme,handoff_binding):
    from utils.c010_whitened_arm_executor_v3 import load_bound_components,WhitenedArmAdapter
    require(scheme in (U,W),'One explicit new-coordinate scheme')
    base,adapter,source=load_bound_components(handoff_binding)
    if scheme==U:
        adapter=WhitenedArmAdapter(base,torch.eye(65),torch.eye(64));adapter.eval()
    geometry=dict(kind='fixed_identity_roots',sizes=[65,64]) if scheme==U else dict(kind='fixed_symmetric_SPD_roots',binding=source['geometry_binding'])
    lineage=dict(schema='c010_split_component_lineage_v1',scheme=scheme,new_parameter_count=3096,
        base_head=source['base_head'],base_factory_handoff=handoff_binding,geometry=geometry,
        fixed_adapter_buffers_sha256=_tree_hash(dict(adapter.named_buffers())),
        new_initial_parameters='zero',C32_moments_restored=False,parent_moments_restored=False,
        actual_parent_checkpoint_verified=False)
    return base,adapter,lineage


def cpu(value):
    if torch.is_tensor(value):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:cpu(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu(v) for v in value)
    return value


class VAdam:
    def __init__(self,component,scheme,learning_rate,lineage,*,origin,check):
        require(origin in ('synthetic_fixture','prospective_learning') and scheme in (U,W),'Explicit optimizer origin/scheme')
        if origin=='prospective_learning':
            from utils.c010_whitened_arm_executor_v3 import WhitenedArmExecutor
            require(type(component) is WhitenedArmExecutor,'Real component type')
        self.e,self.scheme,self.lineage,self.origin,self.check=component,scheme,copy.deepcopy(lineage),origin,check
        self.params=tuple(component.adapter_parameters());self.step=0;self.pending=None;self.poisoned=False;self.step_outcome_unknown=False
        require(len(self.params)==2 and tuple(tuple(q.shape) for q in self.params)==SHAPES
            and all(q.dtype==torch.float32 and q.requires_grad and q.grad is None and torch.count_nonzero(q)==0 for q in self.params),'Fresh zero3096 parameters only')
        require(math.isfinite(learning_rate) and learning_rate>0 and lineage['scheme']==scheme,'Fixed scheme rate and lineage')
        self._guard_component()
        self.optimizer=torch.optim.Adam(self.params,lr=learning_rate,betas=(.9,.999),eps=1e-8,weight_decay=0,foreach=False)
        require(not self.optimizer.state,'Fresh empty Adam, no restore')
        self.expected=self._snapshot_params()

    def _snapshot_params(self):return tuple((q,q._version,q.detach().clone()) for q in self.params)

    def _guard_component(self):
        self.check();require(self.e._session is None,'No Adam action inside graph session')
        self.e._guard_fixed(values=True)
        require(tuple(id(q) for q in self.e.adapter_parameters())==tuple(id(q) for q in self.params),'New parameters not replaced')

    def guard(self):
        self._guard_component();require(not self.poisoned,'Optimizer component failed')
        require(all(q._version==version and torch.equal(q,value) and q.grad is None for q,version,value in self.expected),'Unexpected new parameter write or stale grad')

    def ticket(self,task):
        self.guard();require(self.pending is None and task['scheme']==self.scheme and task['kind']=='update' and task['step']==self.step+1,'Exact next owned update')
        self.pending=dict(task=copy.deepcopy(task),snapshot=self._snapshot_params())
        return self.pending

    def apply(self,ticket,payload,committed):
        require(self.e._mutex.acquire(blocking=False),'No concurrent graph/update action')
        try:return self._apply(ticket,payload,committed)
        finally:self.e._mutex.release()

    def _apply(self,ticket,payload,committed):
        self.guard()
        require(ticket is self.pending and ticket is not None and ticket['task']['step']==self.step+1,'One own fresh gradient ticket')
        require(payload['graphs']==payload['field_calls']==8 and payload['vjp_calls']==1,'Complete8-graph mean VJP')
        raw=tuple(payload['gradients']);require(len(raw)==2,'Both new gradient blocks')
        for q,g in zip(self.params,raw):
            require(torch.is_tensor(g) and g.shape==q.shape and g.dtype==q.dtype and g.device==q.device
                and not g.requires_grad and torch.isfinite(g).all(),'Finite detached matching new-coordinate gradient')
        # Recompute clipping; do not trust a caller-supplied clipped buffer.
        raw=tuple(g.detach().clone() for g in raw)
        norm=torch.linalg.vector_norm(torch.stack(tuple(torch.linalg.vector_norm(g,2) for g in raw)),2)
        scale=torch.clamp(.5/(norm+1e-6),max=1.);clipped=tuple(g*scale for g in raw)
        before=tuple(q.detach().clone() for q in self.params);attempted=False;returned=False
        try:
            for q,g in zip(self.params,clipped):q.grad=g.clone()
            self.check();attempted=True;self.optimizer.step();returned=True
            self.step+=1;self.pending=None
            # Record the successful call before deadline or finite-state checks.
            committed()
            require(all(torch.isfinite(q).all() for q in self.params),'Finite updated V parameters')
        except BaseException:
            self.poisoned=True;self.step_outcome_unknown=attempted and not returned
            raise
        finally:
            self.optimizer.zero_grad(set_to_none=True)
            if returned:self.expected=self._snapshot_params()
        try:self.guard()
        except BaseException:
            self.poisoned=True
            raise
        return dict(step=self.step,scheme=self.scheme,raw=cpu(raw),clipped=cpu(clipped),
            delta=cpu(tuple(q.detach()-v for q,v in zip(self.params,before))),
            raw_gradient_L2=float(norm),clip_scale=float(scale),optimizer_step_returned=True)

    def save(self,folder):
        require(self.e._mutex.acquire(blocking=False),'No concurrent graph/snapshot action')
        try:return self._save(folder)
        finally:self.e._mutex.release()

    def _save(self,folder):
        self.guard();require(self.pending is None,'No pending update in snapshot')
        state=self.optimizer.state_dict();require(len(state['param_groups'])==1 and state['param_groups'][0]['params']==[0,1],'Only two V parameters in Adam')
        require((not state['state']) if self.step==0 else set(state['state'])=={0,1}
            and all(float(v['step'])==self.step for v in state['state'].values()),'Exact two-state Adam step')
        bundle=dict(schema='c010_new_V_Adam_snapshot_v1',origin=self.origin,scheme=self.scheme,step=self.step,
            new_parameters=cpu(dict(zip(NAMES,self.params))),optimizer=cpu(state),lineage=self.lineage)
        path=Path(folder)/f'step_{self.step:03d}.pt'
        with path.open('xb') as stream:torch.save(bundle,stream)
        return dict(scheme=self.scheme,step=self.step,binding=file_binding(path),new_parameter_sha256=_tree_hash(bundle['new_parameters']))


def finite_response_record(component,deltas,hidden_masks):
    """Small affine arithmetic on already observed hidden values; no parent AD."""
    import numpy as np
    adapter=component.adapter
    w=adapter.feature_weight.detach().cpu().numpy().astype(np.float64);b=adapter.feature_bias.detach().cpu().numpy().astype(np.float64)
    roots=[getattr(adapter,k).detach().cpu().numpy().astype(np.float64) for k in ('DC_root','AC_root')]
    delta=[q.detach().cpu().numpy().astype(np.float64) for q in deltas];energies=[]
    for hidden,mask in hidden_masks:
        h=np.asarray(hidden,dtype=np.float64);known=np.asarray(mask,dtype=bool)
        require(h.shape==(1,34,512) and known.shape==(1,34,192) and np.array_equal(known,known[:,:,:1].repeat(192,2)),'Observed hidden/mask')
        n=int(known[0,:,0].sum());require(n in (0,20) and np.array_equal(known[0,:,0],np.arange(34)<n),'Observed prefix mask')
        pre=h@w.T+b;a=pre/(1+np.exp(-pre));mean=a[:,n:].mean(1,keepdims=True);free=(np.arange(34)>=n)[None,:,None]
        fd=np.concatenate((np.broadcast_to(mean,a.shape),np.ones((1,34,1))),-1)*free;fa=(a-mean)*free
        response=fd@(delta[0]@roots[0]).T+fa@(delta[1]@roots[1]).T
        energies.append(float(np.mean(response[:,n:]**2)))
    require(len(energies)==8,'Eight actual preupdate hidden records')
    return dict(fixed_hidden_finite_response_RMS=math.sqrt(math.fsum(energies)/8),
        is_motion_quality=False,learning_rate_adjusted=False)


def audit_scheme(rows,trace_rows,scheme,rate,lineage,check):
    """CPU snapshot reads + independent NumPy one-step Adam recurrence."""
    import numpy as np
    require([r['step'] for r in rows]==list(range(33)) and len(trace_rows)==32,'All33 snapshots and32 gradient traces')
    previous=None;maximum=0.;audited=0
    for row in rows:
        check();require(file_binding(row['binding']['path'])==row['binding'],'Snapshot bytes')
        item=torch.load(row['binding']['path'],map_location='cpu',weights_only=True)
        step=row['step'];require(item['schema']=='c010_new_V_Adam_snapshot_v1' and item['scheme']==scheme and item['step']==step
            and item['lineage']==lineage and set(item['new_parameters'])==set(NAMES),'Snapshot scheme/lineage/parameter namespace')
        require(_tree_hash(item['new_parameters'])==row['new_parameter_sha256'],'New parameter content hash')
        opt=item['optimizer'];group=opt['param_groups']
        require(len(group)==1 and group[0]['params']==[0,1] and group[0]['lr']==rate and tuple(group[0]['betas'])==(.9,.999)
            and group[0]['eps']==1e-8 and group[0]['weight_decay']==0 and group[0]['foreach'] is False
            and group[0]['amsgrad'] is False and group[0]['maximize'] is False,'Exact fresh two-block Adam config')
        for name,shape in zip(NAMES,SHAPES):
            value=item['new_parameters'][name]
            require(value.dtype==torch.float32 and tuple(value.shape)==shape and value.device.type=='cpu' and torch.isfinite(value).all(),'Finite CPU new parameter snapshot')
        if step==0:
            require(opt['state']=={} and all(torch.count_nonzero(q)==0 for q in item['new_parameters'].values()),'Zero initial parameters and empty moments')
        else:
            trace=trace_rows[step-1];require(trace['step']==step and trace['scheme']==scheme and file_binding(trace['binding']['path'])==trace['binding'],'Own ordered update trace')
            require(set(opt['state'])=={0,1},'Only two Adam states')
            with np.load(trace['binding']['path'],allow_pickle=False) as z:
                raw=[z['raw_'+str(i)].astype(np.float64) for i in range(2)];clipped=[z['clipped_'+str(i)].astype(np.float64) for i in range(2)]
                norm=math.sqrt(sum(float(np.square(g).sum()) for g in raw));scale=min(1.,.5/(norm+1e-6))
                def compare(actual,expected,label):
                    nonlocal maximum
                    error=float(np.linalg.norm(actual-expected)/max(float(np.linalg.norm(expected)),1e-30));maximum=max(maximum,error)
                    require(np.isfinite(actual).all() and error<=math.sqrt(np.finfo(np.float32).eps),label)
                for i,(name,shape) in enumerate(zip(NAMES,SHAPES)):
                    require(z['raw_'+str(i)].dtype==z['clipped_'+str(i)].dtype==np.float32 and raw[i].shape==clipped[i].shape==shape,'Trace gradient types')
                    compare(clipped[i],raw[i]*scale,'Independent joint clipping')
                    old=previous['new_parameters'][name].numpy().astype(np.float64)
                    prior=previous['optimizer']['state'].get(i)
                    m0=np.zeros(shape) if prior is None else prior['exp_avg'].numpy().astype(np.float64)
                    v0=np.zeros(shape) if prior is None else prior['exp_avg_sq'].numpy().astype(np.float64)
                    m=.9*m0+.1*clipped[i];v=.999*v0+.001*clipped[i]**2
                    state=opt['state'][i];require(float(state['step'])==step,'Exact Adam step per block')
                    for key in ('exp_avg','exp_avg_sq'):
                        q=state[key];require(q.dtype==torch.float32 and tuple(q.shape)==shape and torch.isfinite(q).all(),'Finite moment snapshot')
                    require(torch.all(state['exp_avg_sq']>=0),'Nonnegative second moments')
                    compare(state['exp_avg'].numpy(),m,'Independent first moment')
                    compare(state['exp_avg_sq'].numpy(),v,'Independent second moment')
                    expected=old-rate*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
                    compare(item['new_parameters'][name].numpy(),expected,'Independent finite Adam update')
                    delta=(item['new_parameters'][name]-previous['new_parameters'][name]).numpy()
                    require(z['delta_'+str(i)].dtype==np.float32 and np.array_equal(z['delta_'+str(i)],delta),'Actual finite parameter difference')
                audited+=1
        previous=item
    return dict(scheme=scheme,snapshots=33,independent_Adam_steps=audited,maximum_relative_L2_error=maximum,
        origin=previous['origin'],new_parent_fields=0,new_AD=0,new_updates=0)
