"""Read-only E32 shadow head on the actual E64 hidden features.

The shadow never enters a parent output, sampler state or published history.
Reuse the existing trace ordering and archive; add only head32 outputs.
"""
import json
import math
from pathlib import Path
from utils.c010_E32_stage_observer_v1 import Observer as NativeObserver,project
from utils.c010_es_owned_process import require,file_binding,bounded_json


def weighted_project(x,weights,np):
    require(x.shape[:2]==weights.shape,'One time/RK4 weight per observed stage')
    mean=x.mean(axis=-2,keepdims=True)
    total=float(np.sum(weights*np.mean(x*x,axis=(-2,-1))))
    constant=float(np.sum(weights*np.mean(mean*mean,axis=(-2,-1))))
    ac=float(np.sum(weights*np.mean((x-mean)**2,axis=(-2,-1))))
    require(abs(total-constant-ac)<1e-15,'Same temporal projection, weighted orthogonal identity')
    return dict(RMS=math.sqrt(total),AC_RMS=math.sqrt(ac),constant_fraction=None if total==0 else constant/total)


class Observer(NativeObserver):
    def __init__(self,executor,shadow32,check):
        super().__init__(executor,check)
        require(shadow32 is not executor.residual and not shadow32.training and not executor.residual.training,
            'Separate deterministic evaluation heads')
        own={p.untyped_storage().data_ptr() for p in executor.residual.parameters()}
        require(not own&{p.untyped_storage().data_ptr() for p in shadow32.parameters()},'No shared head storage')
        self.shadow32=shadow32;self.shadow_calls=0;self.same_hidden_checks=0;self.pending_hidden=None
        self.arrays['candidate_shadow32']=self.np.empty((4,50,4,34,24),dtype=self.np.float32)

    def before(self,branch,module,args,kwargs):
        require(self.pending_hidden is None,'Previous same-hidden observation returned')
        super().before(branch,module,args,kwargs)

    def shadow_before(self,module,args):
        import torch
        self.check()
        require(self.active is not None and self.active[0]==1 and self.base_seen
            and not self.residual_seen and self.pending_hidden is None and self.shadow_calls<800,
            'Exactly one shadow before each actual candidate head')
        require(not torch.is_grad_enabled() and len(args)==1,'Observation is no-grad, same single head argument')
        hidden=args[0]
        require(tuple(hidden.shape)==(1,34,512) and hidden.dtype==torch.float32 and not hidden.requires_grad,
            'Actual FP32 hidden features, no graph')
        original=hidden.detach().clone();version=hidden._version
        shadow=self.shadow32(hidden)
        require(torch.equal(original,hidden) and version==hidden._version,'Shadow did not mutate hidden input')
        require(tuple(shadow.shape)==(1,34,24) and torch.isfinite(shadow).all(),'Finite original head32 output')
        self.arrays['candidate_shadow32'][self.active[1]]=shadow[0].detach().cpu().numpy().copy()
        self.pending_hidden=(hidden.data_ptr(),hidden._version,tuple(hidden.shape))
        self.shadow_calls+=1
        # Returning None preserves the exact actual64 forward arguments.

    def residual(self,module,args,output):
        require(self.pending_hidden==(args[0].data_ptr(),args[0]._version,tuple(args[0].shape)),
            'Actual64 head receives the identical shadow32 input')
        super().residual(module,args,output)
        self.same_hidden_checks+=1;self.pending_hidden=None

    def attach(self):
        super().attach()
        self.handles.append(self.e.residual.register_forward_pre_hook(self.shadow_before))

    def export(self,path,grid):
        require(self.shadow_calls==self.same_hidden_checks==800 and self.pending_hidden is None,
            'Exactly800 returned same-hidden shadow calls')
        return super().export(path,grid)


def analyze(plan,root,check):
    """Same-input head increments only; no two-rollout causal decomposition."""
    import numpy as np
    root=Path(root);g=json.loads((root/'generation_result_v1.json').read_text('utf8'))
    require(g['failure'] is None and g['fields']==1600 and g['shadow_head32_calls']==g['same_hidden_checks']==800
        and g['arrays_equal_to_original']==34 and g['states_unchanged'],'Actual untouched E64 replay required')
    require(file_binding(g['trace_binding']['path'])==g['trace_binding'],'Exact same-hidden trace')
    with np.load(g['trace_binding']['path'],allow_pickle=False) as data:
        r64=data['candidate_residual'].astype(np.float64)
        r32=data['candidate_shadow32'].astype(np.float64)
        grid=data['solver_grid'].astype(np.float64);times=data['model_times']
    require(r64.shape==r32.shape==(4,50,4,34,24),'Fixed complete same-feature outputs')
    h=np.diff(grid);require(grid.shape==(51,) and np.all(h<0),'Original descending flow grid')
    rk=np.array([1.,2.,2.,1.]);weights=np.abs(h)[:,None]*rk[None,:]/6
    require(abs(float(weights.sum())-1)<1e-12,'Unit actual RK4 time weight')
    expected=np.stack([grid[:-1],(grid[:-1]+grid[1:])/2,(grid[:-1]+grid[1:])/2,grid[1:]],axis=1)
    require(float(np.max(np.abs(times-expected)))<1e-7,'Observed times match unchanged RK4 schedule')
    def weighted(x):return weighted_project(x,weights,np)
    with np.load(plan['case']['arrays_binding']['path'],allow_pickle=False) as z:out64=z['candidate_committed'][0].astype(np.float64)
    with np.load(plan['case32']['arrays_binding']['path'],allow_pickle=False) as z:out32=z['candidate_committed'][0].astype(np.float64)
    rows=[];derived={};arms=plan['arm_coordinates'];segments=[[0,30],[30,40],[40,50],[50,60]]
    for w,(start,end) in enumerate(segments):
        check();a=0 if w==0 else 20;b=30
        actual=r64[w,:,:,a:b];shadow=r32[w,:,:,a:b];delta=actual-shadow
        increments=(delta*rk[None,:,None,None]).sum(axis=1)*h[:,None,None]/6
        integral=increments.sum(axis=0)
        actual_increment=out64[start:end,arms]-out32[start:end,arms]
        rows.append(dict(window=w,committed_global_frames=[start,end],local_frames=[a,b],
            head32_on_E64_features=weighted(shadow),head64_on_E64_features=weighted(actual),
            learned_increment_same_hidden=weighted(delta),shadow_increment_integral=project(integral,np),
            actual_closed_loop_output_increment=project(actual_increment,np)))
        derived['w'+str(w)+'_head_increment']=delta
        derived['w'+str(w)+'_shadow_integral']=integral
    with (root/'derived_shadow_increments_v1.npz').open('xb') as stream:np.savez_compressed(stream,**derived)
    result=dict(status='ONE_FIXED_E64_SAME_HIDDEN_E32_E64_HEAD_INCREMENT_OBSERVED_NOT_CAUSAL_REPAIR',
        identity=plan['case']['identity'],windows=rows,actual_parent_fields=1600,shadow_head32_calls=800,
        identical_hidden_input_checks=800,AD=0,updates=0,optimizer_instances=0,target_payload_reads=0,
        raw_E64_capture_arrays_bitwise_reproduced=34,shadow_never_published=True,
        interpretation='Same-hidden immediate learned head increment on the actual64 path. The shadow integral is not a counterfactual32 rollout, not an additive causal decomposition of two closed loops, and not SO3 jerk attribution.',
        quality_evaluated=False,quality_gate_changed=False,independent_confirmation=False,queued_actions=[],
        trace_binding=g['trace_binding'],derived_binding=file_binding(root/'derived_shadow_increments_v1.npz'))
    bounded_json(root/'stage_analysis_v1.json',result)
    return result
