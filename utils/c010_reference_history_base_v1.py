"""Experimental inference-only parent-history intervention, no loader or CLI.

The original executor still owns physical state, clamping, publication and both
histories. Only its candidate ARM velocity is replaced: a separate parent sees
reference known-state/history plus candidate free state, while the residual
continues to use its original own-history hidden input. This is a new field;
it is not an equivalent optimization or a certified motion-quality repair.
"""
import copy
import time

from utils.c010_es_owned_process import require


def clone_tree(v):
    import torch
    if torch.is_tensor(v):return v.detach().clone()
    if isinstance(v,dict):return {k:clone_tree(x) for k,x in v.items()}
    return copy.deepcopy(v)


class ReferenceHistoryBaseExecutor:
    """One zero-update four-window run, with exactly 800 additional fields."""
    def __init__(self, executor, query):
        from utils.c010_arm_dual_executor import _same_tree, _storage_key, _mutable_ids
        self.e,self.query=executor,query
        require(query is not executor.reference and query is not executor.candidate,'Exclusive third parent')
        require(_same_tree(query.state_dict(),executor.reference.state_dict()) and
                _same_tree(query.opt,executor.reference.opt),'Equal query weights and inference options')
        for parent in (executor.reference,executor.candidate):
            require(not ({_storage_key(v) for v in query.state_dict().values()} - {None}) &
                        ({_storage_key(v) for v in parent.state_dict().values()} - {None}),'No query storage alias')
            require(not _mutable_ids(query.opt) & _mutable_ids(parent.opt),'Independent query options')
            require(not parent._forward_hooks and not parent._forward_pre_hooks,'Exclusive parent observer slots')
        require(all(not m._forward_hooks and not m._forward_pre_hooks for m in query.modules()),'No query hooks')
        require(not executor.candidate.encoder_ges.out._forward_hooks and not executor.residual._forward_hooks,'Own-head observation slots empty')
        query.requires_grad_(False);query.eval()
        self.versions=[(v,v._version) for v in query.state_dict(keep_vars=True).values()]
        self.options=copy.deepcopy(query.opt)
        self.reference=executor.reference;self.candidate=executor.candidate;self.residual=executor.residual
        self.arm,self.device=executor.arm,executor.device
        self.used=False;self.handles=[];self.cache={};self.active=None;self.check=lambda:None
        self.counts=dict(reference=0,candidate_own=0,auxiliary_attempted=0,auxiliary_completed=0)
        self.own_base=self.own_residual=self.own_input=None

    def _reference_before(self,model,args,kwargs):
        self.check();n=self.counts['reference']
        require(self.active is None and n<800 and self.counts['candidate_own']==(n//4)*4,'Original R4/C4 stage order')
        self.active=('R',n);self.cache[n%4]=(args[0].detach().clone(),clone_tree(kwargs))

    def _reference_after(self,model,args,kwargs,output):
        require(self.active==('R',self.counts['reference']),'Matching reference return')
        self.counts['reference']+=1;self.active=None
        # Explicitly returns None: the reference field is never replaced.

    def _candidate_before(self,model,args,kwargs):
        self.check();n=self.counts['candidate_own']
        require(self.active is None and n<800 and self.counts['reference']==((n//4)+1)*4,'Matching candidate stage')
        self.active=('C',n);self.own_base=self.own_residual=None
        self.own_input=(args[0].detach().clone(),clone_tree(kwargs))

    def _base(self,module,args,output):
        require(self.active is not None and self.active[0]=='C' and self.own_base is None,'One original candidate base observation')
        self.own_base=output.detach().index_select(-1,self.arm).clone()

    def _residual(self,module,args,output):
        require(self.active is not None and self.active[0]=='C' and self.own_base is not None and self.own_residual is None,'One own-history head observation')
        self.own_residual=output.detach().clone()

    def _candidate_after(self,model,args,kwargs,output):
        import torch
        from utils.c010_arm_dual_executor import _same_tree,_stable_rng,_tensors
        self.check();n=self.counts['candidate_own']
        require(self.active==('C',n) and self.own_residual is not None,'Complete original candidate/head query')
        require(not torch.is_grad_enabled(),'Inference only; no graph construction')
        require(torch.equal(output.index_select(-1,self.arm),self.own_base+self.own_residual),'Unchanged original additive head semantics')
        cx,ck=self.own_input;rx,rk=self.cache[n%4]
        require(_same_tree({k:v for k,v in rk.items() if k!='y'},{k:v for k,v in ck.items() if k!='y'}),'Same actual RK4 stage/time/audio/features')
        mask=rk['y']['outpainting_mask'];require(torch.equal(mask,ck['y']['outpainting_mask']),'Same whole-frame known mask')
        require(torch.equal(rx.index_select(-1,self.e.protected),cx.index_select(-1,self.e.protected)) and
                torch.equal(rk['y']['gt'].index_select(-1,self.e.protected),ck['y']['gt'].index_select(-1,self.e.protected)),'Protected input and history ownership')
        # This separate model input is internally coherent. The physical own
        # state/history and the head's original hidden input remain untouched.
        view=torch.where(mask,rx,cx);kw=clone_tree(rk)
        versions=[(v,v._version) for v in (view,*_tensors(kw))]
        require(self.counts['auxiliary_attempted']<800,'One fixed additional field per candidate stage')
        self.counts['auxiliary_attempted']+=1
        with torch.no_grad(),_stable_rng(self.device):base=self.query(view,**kw)
        self.counts['auxiliary_completed']+=1
        require(base.shape==output.shape and base.dtype==output.dtype==torch.float32 and torch.isfinite(base).all(),'Finite full parent output')
        require(all(v._version==s for v,s in versions+self.versions) and _same_tree(self.options,self.query.opt),'Query did not mutate inputs/weights/options')
        require(all(not m.training for m in self.query.modules()) and all(p.grad is None for p in self.query.parameters()),'Frozen query remains eval/no-grad')
        replacement=base.index_select(-1,self.arm)+self.own_residual
        result=output.index_copy(-1,self.arm,replacement)
        require(torch.equal(result.index_select(-1,self.e.protected),output.index_select(-1,self.e.protected)),'Only candidate arm field replaced')
        self.counts['candidate_own']+=1;self.active=self.own_input=self.own_base=self.own_residual=None
        if n%4==3:self.cache.clear()
        self.check();return result

    def _install(self):
        require(not self.handles,'Single active attachment')
        self.handles=[self.reference.register_forward_pre_hook(self._reference_before,with_kwargs=True),
            self.reference.register_forward_hook(self._reference_after,with_kwargs=True),
            self.candidate.register_forward_pre_hook(self._candidate_before,with_kwargs=True),
            self.candidate.encoder_ges.out.register_forward_hook(self._base),
            self.residual.register_forward_hook(self._residual),
            self.candidate.register_forward_hook(self._candidate_after,with_kwargs=True)]

    def _remove(self):
        for h in self.handles:h.remove()
        self.handles.clear();self.cache.clear();self.active=self.own_input=self.own_base=self.own_residual=None

    def run(self,features,noises,*,deadline_monotonic,cancelled=None,build_graph=False):
        require(build_graph is False and not self.used,'One inference-only run; no automatic reuse or graph')
        self.used=True
        def check():
            require(time.monotonic()<deadline_monotonic and (cancelled is None or not cancelled()),'Shared deadline/STOP')
        self.check=check;check();self._install()
        try:
            result=self.e.run(features,noises,deadline_monotonic=deadline_monotonic,cancelled=cancelled,build_graph=False)
            require(self.counts==dict(reference=800,candidate_own=800,auxiliary_attempted=800,auxiliary_completed=800),'Exactly 2400 total fields')
            result['history_base_intervention']=dict(status='NEW_FIELD_NOT_QUALITY_VALIDATED',counts=dict(self.counts),
                total_parent_fields=2400,reference_unchanged_by_construction=True,physical_history='candidate_own',
                head_history='candidate_own',base_parent_history='reference',model_updates=0,training_supported=False)
            return result
        finally:self._remove()
