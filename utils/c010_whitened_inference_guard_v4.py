"""Inference-only guard scheduling with cached traversal and live identity checks.

No arithmetic/sampling/head change. Topology is checked before using cached
module lists; registries, state versions, modes, options and values remain live
predicates. Never enabled on the frozen training or quality executors.
"""
import copy
from contextlib import contextmanager
import types

import torch
from utils import c010_whitened_arm_executor_v3 as OLD
from utils.c010_arm_dual_executor import _same_tree
from utils.c010_es_owned_process import require


class RegistryPlan:
    """Strong references prevent id recycling; compare order and identity live."""
    def __init__(self,rows):
        self.rows=tuple((module,opt,tuple((name,tuple(k for k,_ in values),
            tuple(id(v) for _,v in values),tuple(v for _,v in values)) for name,values in tables))
            for module,tables,opt in rows)

    def check(self,*,topology_only=False):
        for module,opt,tables in self.rows:
            if not topology_only:require(getattr(module,'opt',None) is opt,'Owned option object replaced')
            for name,keys,ids,refs in tables:
                if topology_only and name!='_modules':continue
                current=getattr(module,name)
                if not keys:require(not current,'Owned component registry changed')
                else:require(tuple(current)==keys and tuple(map(id,current.values()))==ids,'Owned component registry changed')


class _InferenceSession:
    def __init__(self,original):self.original=original

    def run(self,*a,build_graph=False,**kw):
        require(build_graph is False,'This optimized executor is inference only')
        r=self.original.run(*a,build_graph=False,**kw)
        r['receipt'].update(schema='c010_whitened_inference_guard_receipt_v4',old_engine_guards_unchanged=False,
            live_topology_before_cached_modes=True,same_state_predicates=True,graph_mode_supported=False)
        return r


class WhitenedInferenceExecutor(OLD.WhitenedArmExecutor):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self._registry_plan=RegistryPlan(self._registries)
        parent_ids={id(m) for root in (self.reference,self.candidate) for m in root.modules()}
        self._parent_rows=tuple(row for row in self._registries if id(row[0]) in parent_ids)
        self._parent_plan=RegistryPlan(self._parent_rows)
        self._parent_modules=tuple(row[0] for row in self._parent_rows)
        self._head_modules=tuple(m for root in (self.base_head,self.adapter) for m in root.modules())
        # Only this newly constructed instance uses the equivalent guarded flat traversal.
        self._engine._unchanged_parents=types.MethodType(lambda engine:self._parents(topology_checked=False),self._engine)
        self._guard_fixed(values=True)

    def _parents(self,*,topology_checked):
        if not topology_checked:self._parent_plan.check(topology_only=True)
        engine=self._engine
        require(all(not p.requires_grad and p.grad is None and p._version==version for p,version in engine._parent_versions),'Parent parameter state changed')
        require(all(p._version==version for p,version in engine._state_versions),'Parent buffer/state changed')
        require(all(not m.training for m in self._parent_modules),'Owned frozen parents must remain in eval mode')
        require(all(_same_tree(opt,saved) for opt,saved in engine._options),'Parent inference options changed')

    def _guard_fixed(self,*,values=False):
        # Parent constructor may use the virtual method before plans exist.
        if not hasattr(self,'_registry_plan'):return super()._guard_fixed(values=values)
        reference,candidate,base,adapter=self._objects
        require(self.reference is reference and self.candidate is candidate and self.base_head is base
            and self._engine.residual is base and self.adapter is adapter,'Owned root component replaced')
        self._registry_plan.check()
        if self._session is not None and self._session.in_candidate:
            engine=self._engine
            require(all(not q.requires_grad and q.grad is None and q._version==v for q,v in engine._parent_versions),'Parent parameter state changed inside gesture stage')
            require(all(q._version==v for q,v in engine._state_versions),'Parent state changed inside gesture stage')
            require(all(not m.training for m in self._parent_modules),'Parent eval mode changed inside gesture stage')
            for opt,saved in engine._options:
                expected=saved
                if opt is self.candidate.opt:
                    expected=copy.copy(saved);expected.expression_only=False;expected.expCondition_gesture_only='pred';expected.gesture_only=False
                require(_same_tree(opt,expected),'Unexpected option state inside bound gesture stage')
        else:self._parents(topology_checked=True)
        require(all(q._version==v and not q.requires_grad and q.grad is None for q,v,_ in self._fixed),'Frozen base or geometry changed')
        require(not any(m.training for m in self._head_modules),'Owned head/component eval modes changed')
        if values:require(all(torch.equal(q,old) for q,_,old in self._fixed),'Fixed component contents changed')

    @contextmanager
    def graph_session(self,**kw):
        with super().graph_session(**kw) as original:yield _InferenceSession(original)


def from_existing(e):
    require(type(e) is OLD.WhitenedArmExecutor and e._session is None,'Unmodified inactive original executor required')
    return WhitenedInferenceExecutor(e.reference,e.candidate,base_head=e.base_head,adapter=e.adapter,origin=e.origin)
