"""Independent C32 + zero split-whitened adapter execution component.

No parent checkpoint loader, optimizer, training launcher or authorization is
provided. Two caller-owned parents feed the frozen original RK4 engine. Old
34392-head guards stay intact. Graph hooks live through an explicit session;
recomputation after session close, mutation or cancellation is rejected.
"""
from contextlib import contextmanager
import copy
import json
import math
from pathlib import Path
import threading
import time

import torch
from torch import nn
from torch.nn import functional as F

from utils.c010_arm_dual_executor import ArmDualTrajectoryExecutor,ArmVelocityResidual,_storage_key,_same_tree
from utils.c010_es_owned_process import file_binding,require

ROOT=Path(__file__).resolve().parents[1]
HANDOFF=ROOT/'logs/c010_C32_whitened_fresh_Adam_clipped_v2_20261025/implementation_handoff_v1.json'


class WhitenedArmAdapter(nn.Module):
    """3096 new V coordinates; frozen features and symmetric C buffers."""
    def __init__(self,base,DC_root,AC_root):
        super().__init__()
        require(isinstance(base,ArmVelocityResidual) and base.layers[0].in_features==512
                and sum(p.numel() for p in base.parameters())==34392,'Exact original512->64->24 base head')
        require(all(p.dtype==torch.float32 and not p.requires_grad and p.grad is None for p in base.parameters()),'Frozen FP32 base, no stale gradients')
        self.register_buffer('feature_weight',base.layers[0].weight.detach().clone())
        self.register_buffer('feature_bias',base.layers[0].bias.detach().clone())
        for name,value,size in (('DC_root',DC_root,65),('AC_root',AC_root,64)):
            value=torch.as_tensor(value,dtype=torch.float32,device='cpu').detach().clone()
            require(value.shape==(size,size) and torch.isfinite(value).all()
                    and torch.allclose(value,value.T,rtol=1e-5,atol=1e-6)
                    and torch.linalg.eigvalsh(value.double()).min()>0,'Fixed symmetric positive root')
            self.register_buffer(name,value)
        self.V_DC=nn.Parameter(torch.zeros((24,65),dtype=torch.float32,device='cpu'))
        self.V_AC=nn.Parameter(torch.zeros((24,64),dtype=torch.float32,device='cpu'))

    def components(self,hidden,known_mask):
        require(hidden.shape==(1,34,512) and hidden.dtype==torch.float32
                and hidden.device==self.V_DC.device and torch.isfinite(hidden).all(),'One live FP32 hidden window on adapter device')
        require(known_mask.shape==(1,34,192) and known_mask.dtype==torch.bool
                and known_mask.device==hidden.device,'Explicit whole-frame known mask')
        require(torch.equal(known_mask,known_mask[:,:,:1].expand_as(known_mask)),'Regional/partial masks forbidden')
        known=known_mask[0,:,0];n=int(known.sum())
        require(n in (0,20) and torch.equal(known,torch.arange(34,device=hidden.device)<n),'Actual cold or20-frame prefix mask')
        free=~known
        activation=F.silu(F.linear(hidden,self.feature_weight,self.feature_bias))
        mean=activation[:,free].mean(dim=1,keepdim=True)
        weight=free[None,:,None].to(torch.float32)
        dc=torch.cat((mean.expand_as(activation),torch.ones((1,34,1),device=hidden.device,dtype=torch.float32)),dim=-1)*weight
        ac=(activation-mean)*weight
        constant=F.linear(dc,self.V_DC@self.DC_root)
        variable=F.linear(ac,self.V_AC@self.AC_root)
        return constant,variable

    def forward(self,hidden,known_mask):
        a,b=self.components(hidden,known_mask)
        result=a+b
        require(result.shape==(1,34,24) and torch.isfinite(result).all(),'Finite arm-only adapter increment')
        return result


def load_bound_components(handoff_binding):
    """Explicit small CPU artifact load only. Never loads an E9 parent."""
    require(handoff_binding==file_binding(HANDOFF),'Explicit bound current implementation handoff')
    h=json.loads(HANDOFF.read_text('utf-8'))
    require(h['execution_enabled'] is h['training_authorized'] is False
            and h['geometry_only'] and not h['contains_learned_new_adapter_weights'],'Disabled geometry-only handoff')
    for b in h['bindings']+[h['geometry_binding'],h['base_head']['binding']]:
        require(file_binding(b['path'])==b,'Fixed component lineage/input bytes changed')
    from utils.c010_arm_zero_update_pipeline import _tree_hash
    bundle=torch.load(h['base_head']['binding']['path'],map_location='cpu',weights_only=True)
    require(bundle['step']==32 and _tree_hash(bundle['head'])==h['base_head']['head_sha256'],'Exact saved C32 base head')
    base=ArmVelocityResidual(512);base.load_state_dict(bundle['head'],strict=True);del bundle
    base.requires_grad_(False);base.eval()
    import numpy as np
    with np.load(h['geometry_binding']['path'],allow_pickle=False) as z:
        require(set(z.files)=={'DC_P','AC_P','DC_root','AC_root'},'Geometry package only, no adapter checkpoint')
        for key,size in (('DC',65),('AC',64)):
            c=z[key+'_root'];p=z[key+'_P']
            require(c.shape==p.shape==(size,size) and c.dtype==p.dtype==np.float64
                    and np.isfinite(c).all() and np.isfinite(p).all()
                    and np.allclose(c@c,p,rtol=1e-8,atol=1e-8),'Bound root/P artifact consistency')
        adapter=WhitenedArmAdapter(base,z['DC_root'].copy(),z['AC_root'].copy())
    adapter.eval()
    return base,adapter,dict(schema='c010_whitened_component_lineage_v1',handoff_binding=handoff_binding,
        base_head=h['base_head'],geometry_binding=h['geometry_binding'],new_parameters=3096,
        adapter_initialization='zero',actual_parent_checkpoint_verified=False,
        execution_authorization_created=False,training_authorized=False,quality_evaluated=False)


class _GraphSession:
    def __init__(self,owner,deadline,cancelled,versions):
        self.owner,self.deadline,self.cancelled,self.versions=owner,deadline,cancelled,versions
        self.active=True;self.used=False;self.mask=None;self.adapter_calls=0;self.adapter_attempts=0;self.result=None
        self.in_candidate=False

    def check(self):
        require(self.active and self.owner._session is self,'Whitened graph session closed')
        require(time.monotonic()<self.deadline,'Whitened external deadline')
        require(self.cancelled is None or not self.cancelled(),'Whitened session cancelled')
        self.owner._guard_fixed()
        require(all(q.requires_grad and q.grad is None and q._version==version and torch.equal(q,value)
                    for q,version,value in self.versions),'Adapter changed or accumulated .grad inside graph session')

    def run(self,features,noises,*,build_graph=True):
        require(not self.used and type(build_graph) is bool,'One full chain per session')
        self.used=True;self.check()
        self.owner._validate_features(features)
        def cancelled():self.check();return False
        result=self.owner._engine.run(features,noises,deadline_monotonic=self.deadline,
            cancelled=cancelled,build_graph=build_graph)
        self.check()
        result['receipt']=dict(schema='c010_C32_whitened_executor_receipt_v3',
            status='COMPONENT_OUTPUT_NOT_RUNTIME_TRAINING_OR_QUALITY_ADMISSION',
            origin=self.owner.origin,frozen_C32_base=True,new_trainable_parameters=3096,
            actual_parent_checkpoint_verified=False,reference_independent_by_construction=True,
            protected_values_equal=True,known_mask_source='actual candidate field prefix',
            graph_requires_open_session=build_graph,model_updates=0,optimizer_created=False,
            old_engine_guards_unchanged=True,default_changed=False)
        self.result=result
        return result


class WhitenedArmExecutor:
    """Supplied experimental parents/components only; no real launch path."""
    def __init__(self,reference,candidate,*,base_head,adapter,origin):
        require(origin in ('synthetic_fixture','prospective_component'),'Explicit component origin required')
        require(isinstance(adapter,WhitenedArmAdapter),'Independent3096-parameter adapter required')
        require(not reference._forward_pre_hooks and not candidate._forward_pre_hooks
                and not reference._forward_hooks and not candidate._forward_hooks,'Exclusive parent forward hook ownership')
        require(not base_head._forward_hooks and not base_head._forward_pre_hooks,'Exclusive base-head hook ownership')
        require(all(not p.requires_grad and p.grad is None for p in base_head.parameters()),'C32 base is frozen')
        # The old constructor still validates its own exact34392 residual architecture.
        self._engine=ArmDualTrajectoryExecutor(reference,candidate,residual=base_head)
        require(self._engine.residual is base_head and sum(p.numel() for p in base_head.parameters())==34392,'Old head guard remains intact')
        require(not bool(getattr(candidate.opt,'classifier_free',False))
                and float(getattr(candidate.opt,'cond_scale',1.))==1.,'This candidate binds original CFG-disabled E9 convention')
        self.base_head,self.adapter,self.origin=base_head,adapter,origin
        self.adapter.to(device=self._engine.device,dtype=torch.float32);self.adapter.eval()
        require(sum(p.numel() for p in adapter.parameters())==3096 and all(p.requires_grad and p.grad is None for p in adapter.parameters()),'Only new two blocks trainable')
        parent_tensors=list(reference.parameters())+list(candidate.parameters())+list(base_head.parameters())
        require(not ({_storage_key(q) for q in adapter.parameters()} & {_storage_key(q) for q in parent_tensors}),'No new parameter storage aliases')
        require(torch.equal(adapter.feature_weight,base_head.layers[0].weight)
                and torch.equal(adapter.feature_bias,base_head.layers[0].bias),'Adapter features equal frozen C32 first affine')
        self._fixed=[(q,q._version,q.detach().clone()) for q in list(base_head.parameters())+list(adapter.buffers())]
        self._objects=(reference,candidate,base_head,adapter)
        self._registries=[]
        for root in self._objects:
            for module in root.modules():
                tables=tuple((name,tuple(getattr(module,name).items())) for name in ('_modules','_parameters','_buffers'))
                self._registries.append((module,tables,getattr(module,'opt',None)))
        self._mutex=threading.Lock();self._session=None

    @property
    def reference(self):return self._engine.reference

    @property
    def candidate(self):return self._engine.candidate

    def adapter_parameters(self):return tuple(self.adapter.parameters())

    def _guard_fixed(self,*,values=False):
        reference,candidate,base,adapter=self._objects
        require(self.reference is reference and self.candidate is candidate and self.base_head is base
                and self._engine.residual is base and self.adapter is adapter,'Owned root component replaced')
        for module,tables,opt in self._registries:
            require(getattr(module,'opt',None) is opt,'Owned option object replaced')
            for name,expected in tables:
                current=getattr(module,name)
                require(tuple(current)==tuple(k for k,_ in expected)
                        and all(current[k] is value for k,value in expected),'Owned component registry changed')
        if self._session is not None and self._session.in_candidate:
            # This hook runs at the gesture output, inside UniDiffuser.forward.
            # The bound parent intentionally sets these route flags, restoring
            # them in finally. Do not rewrite live opt or relax the old engine.
            engine=self._engine
            require(all(not q.requires_grad and q.grad is None and q._version==version
                for q,version in engine._parent_versions),'Parent parameter state changed inside gesture stage')
            require(all(q._version==version for q,version in engine._state_versions),'Parent state changed inside gesture stage')
            require(all(not m.training for root in (self.reference,self.candidate) for m in root.modules()),'Parent eval mode changed inside gesture stage')
            for opt,saved in engine._options:
                expected=saved
                if opt is self.candidate.opt:
                    expected=copy.copy(saved)
                    expected.expression_only=False
                    expected.expCondition_gesture_only='pred'
                    expected.gesture_only=False
                require(_same_tree(opt,expected),'Unexpected option state inside bound gesture stage')
        else:
            self._engine._unchanged_parents()
        require(all(q._version==version and not q.requires_grad and q.grad is None for q,version,_ in self._fixed),'Frozen base or geometry changed')
        require(not any(m.training for m in self.base_head.modules()) and not any(m.training for m in self.adapter.modules()),'Owned head/component eval modes changed')
        if values:require(all(torch.equal(q,old) for q,_,old in self._fixed),'Fixed component contents changed')

    @staticmethod
    def _validate_features(features):
        require(len(features)==4,'Four explicit condition windows required')
        for row in features:
            require(set(row)=={'audio_emb','person_id','length','add_cond','pe_type'}
                    and row['pe_type']=='pe_sinu' and set(row['add_cond'])=={'pretrain_aud_feat'},'Condition-only original PE/HuBERT interface')

    @contextmanager
    def graph_session(self,*,deadline_monotonic,cancelled=None):
        require(type(deadline_monotonic) in (int,float) and math.isfinite(deadline_monotonic)
                and time.monotonic()<deadline_monotonic,'Live explicit session deadline')
        require(cancelled is None or callable(cancelled),'Explicit cancellation callback')
        require(self._mutex.acquire(blocking=False),'Whitened executor session already active')
        hooks=[];session=None
        try:
            self._guard_fixed(values=True)
            require(not self.base_head._forward_hooks and not self.candidate._forward_pre_hooks
                    and not self.candidate._forward_hooks,'No external session hooks')
            session=_GraphSession(self,deadline_monotonic,cancelled,[(q,q._version,q.detach().clone()) for q in self.adapter.parameters()]);self._session=session
            def before(module,args,kwargs):
                session.check();require(session.mask is None and not session.in_candidate,'Reentrant candidate field forbidden')
                y=kwargs.get('y');require(type(y) is dict and set(y)=={'gt','outpainting_mask'},'Actual prefix field context required')
                session.mask=y['outpainting_mask'].detach().clone()
                session.in_candidate=True
            def add(module,args,output):
                session.check();require(session.mask is not None,'No explicit current field mask')
                mask=session.mask;session.mask=None
                session.adapter_attempts+=1
                increment=self.adapter(args[0],mask);session.adapter_calls+=1
                require(output.shape==increment.shape,'Frozen C32/adapter output agreement')
                return output+increment
            def finish(module,args,kwargs,output):
                # Non-reentrant checkpoint may stop before the base/adapter hook
                # completes. Clear its field context on every parent exit.
                session.mask=None
                session.in_candidate=False
                if output is not None:session.check()
            hooks=[self.candidate.register_forward_pre_hook(before,with_kwargs=True),
                self.candidate.register_forward_hook(finish,with_kwargs=True,always_call=True),
                self.base_head.register_forward_hook(add)]
            yield session
            session.check();require(session.mask is None,'Candidate returned without exactly one base-head injection')
            self._guard_fixed(values=True)
        finally:
            for hook in hooks:hook.remove()
            if session is not None:session.active=False;session.mask=None;session.in_candidate=False
            self._session=None;self._mutex.release()

    def run(self,features,noises,*,deadline_monotonic,cancelled=None,build_graph=False):
        require(build_graph is False,'Use explicit graph_session through backward for graph mode')
        with self.graph_session(deadline_monotonic=deadline_monotonic,cancelled=cancelled) as session:
            return session.run(features,noises,build_graph=False)
