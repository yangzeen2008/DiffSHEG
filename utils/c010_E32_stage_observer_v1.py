"""Read-only E32 output hooks and CPU accounting of one observed RK4 path."""
import json
import math
from pathlib import Path
from utils.c010_es_owned_process import bounded_json, file_binding, require


class Observer:
    """Every hook returns None. Candidate base hook precedes the executor hook."""
    def __init__(self, executor, check):
        import numpy as np
        self.e, self.check, self.np = executor, check, np
        self.count = [0,0]; self.active = None; self.handles = []
        shape=(4,50,4,34,24)
        self.arrays={k:np.empty(shape,dtype=np.float32) for k in ('reference_state','reference_field',
            'candidate_state','candidate_field','candidate_base','candidate_residual')}
        self.times=np.empty((2,4,50,4),dtype=np.float32)
        self.base_seen=self.residual_seen=False

    def copy(self, x): return x[0].detach().index_select(-1,self.e.arm).cpu().numpy().copy()

    def before(self, branch, module, args, kwargs):
        self.check();require(self.active is None and self.count[branch]<800,'One bounded active field')
        n=self.count[branch];index=(n//200,(n%200)//4,n%4)
        # The unchanged executor evaluates four R fields, then four C fields.
        require((branch==0 and self.count[1]==(n//4)*4) or
                (branch==1 and self.count[0]==((n//4)+1)*4),'Exact paired RK4 order')
        self.active=(branch,index);self.base_seen=self.residual_seen=False
        key='reference_state' if branch==0 else 'candidate_state'
        self.arrays[key][index]=self.copy(args[0]);self.times[(branch,*index)]=float(kwargs['timesteps'][0].detach().cpu())/1000

    def base(self,module,args,output):
        require(self.active is not None and self.active[0]==1 and not self.base_seen,'One candidate base output before addition')
        self.arrays['candidate_base'][self.active[1]]=self.copy(output);self.base_seen=True

    def residual(self,module,args,output):
        require(self.active is not None and self.active[0]==1 and self.base_seen and not self.residual_seen,'One actual residual after base output')
        self.arrays['candidate_residual'][self.active[1]]=output[0].detach().cpu().numpy().copy();self.residual_seen=True

    def after(self,branch,module,args,kwargs,output):
        require(self.active is not None and self.active[0]==branch,'Matching parent field return')
        index=self.active[1];key='reference_field' if branch==0 else 'candidate_field'
        self.arrays[key][index]=self.copy(output)
        if branch==1:
            require(self.base_seen and self.residual_seen,'Observed actual additive head')
            require(self.np.array_equal(self.arrays[key][index],self.arrays['candidate_base'][index]
                    +self.arrays['candidate_residual'][index]),'Exact raw field = base plus actual residual')
        self.count[branch]+=1;self.active=None

    def attach(self):
        for branch,model in enumerate((self.e.reference,self.e.candidate)):
            self.handles.append(model.register_forward_pre_hook(lambda m,a,k,b=branch:self.before(b,m,a,k),with_kwargs=True))
            self.handles.append(model.register_forward_hook(lambda m,a,k,o,b=branch:self.after(b,m,a,k,o),with_kwargs=True))
        self.handles.append(self.e.candidate.encoder_ges.out.register_forward_hook(self.base))
        self.handles.append(self.e.residual.register_forward_hook(self.residual))

    def remove(self):
        for h in self.handles:h.remove()
        self.handles.clear()

    def export(self,path,grid):
        require(self.count==[800,800] and self.active is None,'Complete actual dual trace')
        require(all(self.np.isfinite(v).all() for v in self.arrays.values()),'Finite trace')
        with Path(path).open('xb') as f:self.np.savez(f,**self.arrays,model_times=self.times,solver_grid=grid)
        return file_binding(path)


def project(x,np):
    total=float(np.mean(x*x));center=x-x.mean(axis=-2,keepdims=True);ac=float(np.mean(center*center))
    return dict(RMS=math.sqrt(total),AC_RMS=math.sqrt(ac),constant_fraction=None if total==0 else 1-ac/total)


def analyze(plan,root,check):
    """No model, labels or physical-quality scoring. All comparisons are paired."""
    import numpy as np
    root=Path(root);g=json.loads((root/'generation_result_v1.json').read_text('utf8'))
    require(g['failure'] is None and g['fields']==1600 and g['arrays_equal_to_original']==34,'Complete replay before analysis')
    require(file_binding(g['trace_binding']['path'])==g['trace_binding'],'Exact trace archive')
    with np.load(g['trace_binding']['path'],allow_pickle=False) as z:
        z={k:z[k] for k in z.files}
    with np.load(root/'capture/capture_arrays_v1.npz',allow_pickle=False) as f:raw={k:f[k] for k in f.files}
    grid=z['solver_grid'];h=np.diff(grid.astype(np.float64));weights=np.array([1.,2.,2.,1.])
    require(grid.shape==(51,) and np.all(h<0),'Original descending RK4 grid')
    expected=np.stack([grid[:-1],(grid[:-1].astype(np.float64)+grid[1:])/2,
                       (grid[:-1].astype(np.float64)+grid[1:])/2,grid[1:]],axis=1)
    require(float(np.max(np.abs(z['model_times']-expected)))<1e-7,'Actual model-time/grid parity')
    require(np.array_equal(z['candidate_field'],z['candidate_base']+z['candidate_residual']),'Observed exact additive fields')
    arm=plan['arm_coordinates'];rows=[];derived={};max_replay=0.;max_closure=0.
    for w in range(4):
        check();a=0 if w==0 else 20;b=30
        rx=z['reference_state'][w,:,:,a:b].astype(np.float64)
        cx=z['candidate_state'][w,:,:,a:b].astype(np.float64)
        rf=z['reference_field'][w,:,:,a:b].astype(np.float64)
        cf=z['candidate_field'][w,:,:,a:b].astype(np.float64)
        base=z['candidate_base'][w,:,:,a:b].astype(np.float64)
        res=z['candidate_residual'][w,:,:,a:b].astype(np.float64)
        direct=(res*weights[None,:,None,None]).sum(axis=1)*h[:,None,None]/6
        feedback=((base-rf)*weights[None,:,None,None]).sum(axis=1)*h[:,None,None]/6
        actual_end=[]
        for branch,key in [('reference','reference'),('candidate','candidate')]:
            fields=z[key+'_field'][w,:,:,a:b]
            states=z[key+'_state'][w,:,:,a:b]
            # Original FP32 operation order, independent of the saved final.
            expected_end=states[:,0]+(h/6).astype(np.float32)[:,None,None]*(fields[:,0]+2*fields[:,1]+2*fields[:,2]+fields[:,3])
            terminal=raw[branch+'_window_'+str(w)][0,a:b][:,arm]
            next_states=np.concatenate([states[1:,0],terminal[None]],axis=0)
            err=float(np.max(np.abs(expected_end-next_states)));max_replay=max(max_replay,err)
            require(err<=2e-7,'Original FP32 RK4 free-commit replay')
            actual_end.append(next_states.astype(np.float64))
        observed=actual_end[1]-actual_end[0];initial=cx[:,0]-rx[:,0]
        require(not np.any(initial[0]),'Same cold free initial noise each window')
        rounding=observed-initial-direct-feedback
        end=observed[-1];D=direct.sum(axis=0);B=feedback.sum(axis=0);E=rounding.sum(axis=0)
        closure=float(np.max(np.abs(end-D-B-E)));max_closure=max(max_closure,closure)
        require(closure<1e-10,'Telescope direct plus parent response plus arithmetic remainder')
        ac=lambda x:x-x.mean(axis=-2,keepdims=True)
        def cosine(x,y):
            den=float(np.linalg.norm(x)*np.linalg.norm(y));return None if den==0 else float(np.sum(x*y))/den
        stages=[project(r,np) for r in res.reshape(200,b-a,24)]
        checkpoints=[]
        for k in [0,12,25,37,50]:
            d=direct[:k].sum(axis=0);f=feedback[:k].sum(axis=0)
            checkpoints.append(dict(completed_steps=k,tau=float(grid[k]),direct=project(d,np),parent_response=project(f,np),sum=project(d+f,np)))
        rows.append(dict(window=w,committed_frames=[a,b],instant_residual=project(res,np),
            instant_constant_fraction_median=float(np.median([x['constant_fraction'] for x in stages])),
            direct_integral=project(D,np),parent_response_integral=project(B,np),actual_final_delta=project(end,np),
            arithmetic_remainder=project(E,np),direct_response_cosine=cosine(D,B),
            AC_direct_response_cosine=cosine(ac(D),ac(B)),checkpoints=checkpoints))
        for name,value in [('direct',direct),('response',feedback),('roundoff',rounding),('observed_end_delta',observed),('instant_residual',res)]:derived[f'w{w}_{name}']=value
    with (root/'derived_integrals_v1.npz').open('xb') as f:np.savez_compressed(f,**derived)
    result=dict(status='ONE_FIXED_E32_ACTUAL_STAGE_ACCOUNTING_COMPLETE_NOT_CAUSAL',identity=plan['case']['identity'],
        windows=rows,actual_fields=1600,AD=0,updates=0,target_payload_reads=0,
        original_capture_arrays_bitwise_equal=34,raw_addition_bitwise_equal=True,
        maximum_FP32_RK4_replay_absolute_error=max_replay,maximum_telescoping_absolute_error=max_closure,
        trace_binding=g['trace_binding'],derived_binding=file_binding(root/'derived_integrals_v1.npz'),
        interpretation='On-path additive normalized-coordinate accounting only. Parent response includes changed candidate states and own histories; not independent causal interventions or additive SO3 jerk attribution.',
        no_independent_case_selection=True,no_quality_rescoring=True,queued_actions=[])
    bounded_json(root/'stage_analysis_v1.json',result)
    return result
