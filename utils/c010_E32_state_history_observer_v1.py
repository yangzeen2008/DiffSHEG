"""Single E32 on-path state/history contrasts; no alternative integration."""
import copy
import math
from pathlib import Path

from utils.c010_es_owned_process import bounded_json, file_binding, require
from utils.c010_E32_stage_observer_v1 import Observer as OriginalObserver


class Observer(OriginalObserver):
    def __init__(self, executor, query, check):
        super().__init__(executor, check)
        import torch
        from utils.c010_arm_dual_executor import _same_tree, _storage_key
        self.query = query
        require(all(not m._forward_hooks and not m._forward_pre_hooks for m in query.modules()), 'Isolated query model has no hooks')
        require(_same_tree(query.state_dict(), executor.reference.state_dict()), 'Equal query weights')
        require(_same_tree(query.opt, executor.reference.opt), 'Equal query options')
        require(not ({_storage_key(v) for v in query.state_dict().values()} &
                     {_storage_key(v) for v in executor.reference.state_dict().values()} - {None}), 'Independent query storage')
        query.requires_grad_(False); query.eval()
        self.versions = [(v, v._version) for v in query.state_dict(keep_vars=True).values()]
        self.options = copy.deepcopy(query.opt)
        self.cross_count = 0; self.cross_attempted = 0; self.reference_cache = {}; self.current = None
        self.extra = {k:self.np.empty((4,50,4,34,192), dtype=self.np.float32)
                      for k in ('reference_full_state', 'candidate_full_state')}
        self.extra.update({k:self.np.empty((4,50,4,34,24), dtype=self.np.float32)
                           for k in ('field_CR', 'field_RC')})
        self.extra.update({k:self.np.empty((4,34,192), dtype=self.np.float32)
                           for k in ('reference_history', 'candidate_history')})
        self.extra['history_mask'] = self.np.empty((4,34,192), dtype=self.np.bool_)

    def before(self, branch, module, args, kwargs):
        super().before(branch, module, args, kwargs)
        import torch
        from utils.c010_arm_dual_executor import _same_tree
        index = self.active[1]; w, step, stage = index
        x = args[0].detach().clone()
        # This snapshot has no aliases to the model's mutable argument containers.
        def clone(v):
            if torch.is_tensor(v): return v.detach().clone()
            if isinstance(v, dict): return {k:clone(a) for k,a in v.items()}
            return copy.deepcopy(v)
        kw = clone(kwargs)
        self.extra[('reference' if branch == 0 else 'candidate')+'_full_state'][index] = x[0].cpu().numpy()
        if step == stage == 0:
            self.extra[('reference' if branch == 0 else 'candidate')+'_history'][w] = kw['y']['gt'][0].cpu().numpy()
            if branch == 0: self.extra['history_mask'][w] = kw['y']['outpainting_mask'][0].cpu().numpy()
        if branch == 0:
            self.reference_cache[stage] = (x, kw)
        else:
            rx, rk = self.reference_cache[stage]
            require(_same_tree({k:v for k,v in rk.items() if k!='y'}, {k:v for k,v in kw.items() if k!='y'}), 'Same time/audio/other features')
            require(torch.equal(rk['y']['outpainting_mask'], kw['y']['outpainting_mask']), 'Equal history masks')
            require(torch.equal(rx.index_select(-1,self.e.protected),x.index_select(-1,self.e.protected)), 'Protected stage values equal')
            require(torch.equal(rk['y']['gt'].index_select(-1,self.e.protected),kw['y']['gt'].index_select(-1,self.e.protected)), 'Protected histories equal')
            self.current = (rx, rk, x, kw)

    def after(self, branch, module, args, kwargs, output):
        index = self.active[1]
        super().after(branch,module,args,kwargs,output)
        if branch == 0: return
        import torch
        from utils.c010_arm_dual_executor import _stable_rng, _same_tree, _tensors
        rx,rk,cx,ck = self.current
        mask = rk['y']['outpainting_mask']
        # a owns free current state; b owns BOTH known current state and history.
        for name,a,b,bkw in [('field_CR',cx,rx,rk), ('field_RC',rx,cx,ck)]:
            self.check(); require(self.cross_attempted < 1600, 'Cross field cap')
            x = torch.where(mask,b,a)
            version = [(v,v._version) for v in (x,*_tensors(bkw))]
            self.cross_attempted += 1
            with torch.no_grad(), _stable_rng(self.e.device):
                value = self.query(x, **{k:(dict(v) if isinstance(v,dict) else v) for k,v in bkw.items()})
            self.cross_count += 1
            require(value.shape==x.shape and value.dtype==torch.float32 and torch.isfinite(value).all(), 'Finite FP32 cross field')
            require(all(v._version==s for v,s in version), 'Cross query did not mutate inputs')
            require(all(v._version==s for v,s in self.versions) and _same_tree(self.options,self.query.opt), 'Frozen query state/options')
            require(all(not m.training for m in self.query.modules()), 'Query remains eval')
            self.extra[name][index] = self.copy(value)
            self.check()
        self.current = None
        if index[2] == 3: self.reference_cache.clear()

    def export(self, path, grid):
        require(self.count==[800,800] and self.cross_count==self.cross_attempted==1600 and not self.reference_cache, 'Exact 3200 fields')
        require(all(self.np.isfinite(v).all() for v in (*self.arrays.values(),*self.extra.values())), 'Complete finite trace')
        with Path(path).open('xb') as f:
            self.np.savez(f,**self.arrays,**self.extra,model_times=self.times,solver_grid=grid)
        return file_binding(path)


def analyze(plan, root, check):
    """CPU array algebra only; normalized coordinate effects, not jerk or quality."""
    import json
    import numpy as np
    root=Path(root);g=json.loads((root/'generation_result_v1.json').read_text('utf8'))
    require(g['failure'] is None and g['fields']==3200 and g['arrays_equal_to_original']==34 and g['old_trace_arrays_equal']==8,'Complete unchanged replay')
    require(file_binding(g['trace_binding']['path'])==g['trace_binding'], 'Bound archive')
    with np.load(g['trace_binding']['path'],allow_pickle=False) as f: z={k:f[k] for k in f.files}
    h=np.diff(z['solver_grid'].astype(np.float64));weights=np.array([1.,2.,2.,1.])
    require(h.shape==(50,) and np.all(h<0), 'Descending original grid')
    arm=plan['arm_coordinates'];protected=[i for i in range(192) if i not in arm]
    require(np.array_equal(z['reference_full_state'][...,protected],z['candidate_full_state'][...,protected]), 'Full-stage protected parity')
    for branch in ('reference','candidate'):
        require(np.array_equal(z[branch+'_state'],z[branch+'_full_state'][...,arm]), 'Full and original arm views match')
    mask=z['history_mask'];require(not mask[0].any() and mask[1:,:,:].all(axis=-1).sum()==60,'Zero first / twenty known frames later')
    require(np.array_equal(z['reference_history'][0],z['candidate_history'][0]),'Identical cold histories')
    rows=[];derived={};largest=0.
    def ac(x):return x-x.mean(axis=-2,keepdims=True)
    def rms(x):return math.sqrt(float(np.mean(x*x)))
    def cosine(x,y):
        norm=float(np.linalg.norm(x)*np.linalg.norm(y));return None if norm==0 else float(np.sum(x*y))/norm
    for w in range(4):
        check();a=0 if w==0 else 20;b=30
        rr=z['reference_field'][w,:,:,a:b].astype(np.float64)
        cc=z['candidate_base'][w,:,:,a:b].astype(np.float64)
        cr=z['field_CR'][w,:,:,a:b].astype(np.float64)
        rc=z['field_RC'][w,:,:,a:b].astype(np.float64)
        terms=dict(S=cr-rr,H=rc-rr,I=cc-cr-rc+rr,B=cc-rr,D=z['candidate_residual'][w,:,:,a:b].astype(np.float64))
        err=float(np.max(np.abs(terms['B']-terms['S']-terms['H']-terms['I'])));largest=max(largest,err)
        require(err<1e-12,'Pointwise four-corner closure')
        if w==0:require(not np.any(terms['H']) and not np.any(terms['I']), 'History-identical control H=I=0')
        increments={k:np.sum(v*weights[None,:,None,None],axis=1)*h[:,None,None]/6 for k,v in terms.items()}
        final={k:v.sum(axis=0) for k,v in increments.items()};d=ac(final['D']);den=float(np.sum(d*d))
        require(den>0,'Nonzero direct AC')
        def stats(v):
            return dict(RMS=rms(v),AC_RMS=rms(ac(v)),DC_RMS=rms(v.mean(axis=-2)),
                        AC_cosine_to_direct=cosine(ac(v),d),signed_AC_projection_over_direct_energy=float(np.sum(ac(v)*d))/den)
        cumulative=[]
        for step in range(1,51):
            values={k:ac(v[:step].sum(axis=0)) for k,v in increments.items()};dd=values['D'];energy=float(np.sum(dd*dd))
            cumulative.append(dict(completed_steps=step,**{k:dict(AC_RMS=rms(v),dot_with_direct=float(np.sum(v*dd)),
                signed_projection_over_direct_energy=None if energy==0 else float(np.sum(v*dd))/energy) for k,v in values.items()}))
        rows.append(dict(window=w,committed_frames=[a,b],terms={k:stats(v) for k,v in final.items()},all50_cumulative=cumulative,
                         first_field_history_effect_RMS=rms(terms['H'][0,0]),first_field_interaction_RMS=rms(terms['I'][0,0])))
        for k,v in increments.items():derived[f'w{w}_{k}']=v
    with (root/'derived_integrals_v1.npz').open('xb') as f:np.savez(f,**derived)
    result=dict(status='E32_ON_PATH_STATE_HISTORY_CONTRASTS_COMPLETE_NOT_QUALITY',windows=rows,actual_fields=3200,AD=0,updates=0,
        target_payload_reads=0,maximum_field_closure_error=largest,first_window_H_I_exact_zero=True,
        original_capture_arrays_bitwise_equal=34,old_trace_arrays_bitwise_equal=8,
        derived_binding=file_binding(root/'derived_integrals_v1.npz'),trace_binding=g['trace_binding'],
        interpretation='Reference-anchored signed on-path contrasts. H jointly changes prefix and known state. Not unique causal shares, physical jerk attribution, alternative trajectories, or independent validation.',queued_actions=[])
    bounded_json(root/'stage_analysis_v1.json',result);return result
