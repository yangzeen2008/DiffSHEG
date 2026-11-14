"""Actual worker ports for the fixed learning controller; never auto-created.

Real constructor is used only after the public worker's learning admission and
resource checks. Quality generation/scoring is intentionally a separate scope.
"""
import gc
import math
from pathlib import Path
import time
import numpy as np
import torch
from utils.c010_es_owned_process import bounded_json,file_binding,require
from utils.c010_split_V_optimizer_v1 import VAdam,load_scheme_components,finite_response_record,NAMES,cpu,audit_scheme
from utils.c010_split_learning_contract_v1 import read,SCHEMES


class RealPorts:
    origin='prospective_learning'
    def __init__(self,p,token,root,check):
        self.p,self.token,self.root,self.check=p,token,Path(root),check
        self.e=self.stepper=self.source=None;self.lineages={};self.traces=[];self.observations={};self.parents_checked=[]
        self.current_scheme=None;self.ticket=None;self.hidden=[]
        self.optimizer_instances=0
    def initialize(self,scheme):
        self.check();require(scheme in SCHEMES and scheme not in self.lineages,'Each scheme initialized once')
        if self.e is not None:
            require(self.stepper.step==32,'Previous scheme complete before switching')
            self._parents();self.e=self.stepper=None;gc.collect();torch.cuda.empty_cache()
        from utils.c010_es_bound_inputs import load_original_parents,checked_bytes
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
    def snapshot(self,step):
        require(self.stepper.step==step,'Snapshot exact own step')
        return self.stepper.save(self.root/self.current_scheme)
    def graphs(self,task,tick,before_vjp):
        from utils.c010_whitened_original_objective_v2 import original_objective_session
        need_update=task['kind']=='update';observe=task['step'] in (0,32) and not need_update
        if need_update:self.ticket=self.stepper.ticket(task)
        self.hidden=[];traces=[];hooks=[];values=[];payload=None
        with original_objective_session(self.e,deadline_monotonic=self.token['worker_deadline'],cancelled=lambda:(self.check() or False)) as session:
            def before(m,args,kwargs):
                tick();require(len(traces)<8,'At most8 captured training fields')
                row=dict(mask=kwargs['y']['outpainting_mask'].detach().cpu().numpy().copy())
                if observe:
                    row.update(xt=args[0].detach().cpu().numpy().copy(),time=kwargs['timesteps'].detach().cpu().numpy().copy(),
                        prefix=kwargs['y']['gt'].detach().cpu().numpy().copy())
                traces.append(row)
            def hidden(m,args):traces[-1]['hidden']=args[0].detach().cpu().numpy().copy()
            hooks=[self.e.candidate.register_forward_pre_hook(before,with_kwargs=True),
                self.e.reference.register_forward_pre_hook(lambda m,a:(_ for _ in ()).throw(ValueError('Reference field forbidden in original learning bridge'))),
                self.e.candidate.encoder_ges.out.register_forward_pre_hook(hidden)]
            try:
                for slot,seed in enumerate(task['seeds']):
                    args=self.source[task['source_index']].original_arguments(slot//2,device=self.e._engine.device)
                    graph=session.build(*args,seed=seed);values.append(graph.logs)
                    if observe:
                        prefix=f'{task["scheme"]}_s{task["step"]}_r{task["source_index"]}_d{slot}'
                        for key,value in traces[-1].items():self.observations[prefix+'_'+key]=value
                        h=torch.from_numpy(traces[-1]['hidden']).to(self.e._engine.device)
                        mask=graph.known_mask
                        with torch.no_grad():
                            base=self.e.base_head.layers(h);dc,ac=self.e.adapter.components(h,mask)
                        for key,value in (('pred',graph.prediction),('base',base),('DC',dc),('AC',ac)):
                            self.observations[prefix+'_'+key]=value.detach().cpu().numpy().copy()
                if need_update:before_vjp();payload=session.gradients(tuple(session.graphs))
            finally:
                for hook in hooks:hook.remove()
        self.hidden=[(r['hidden'],r['mask']) for r in traces]
        return {k:sum(v[k] for v in values)/8 for k in values[0]},payload
    def apply(self,task,payload,committed):
        result=self.stepper.apply(self.ticket,payload,committed);self.ticket=None
        effect=finite_response_record(self.e,result['delta'],self.hidden)
        arrays={kind+'_'+str(i):v.numpy().copy() for kind in ('raw','clipped','delta') for i,v in enumerate(result[kind])}
        for i,(h,m) in enumerate(self.hidden):arrays['hidden_'+str(i)]=h;arrays['mask_'+str(i)]=m
        path=self.root/self.current_scheme/f'gradient_{result["step"]:03d}.npz'
        with path.open('xb') as stream:np.savez_compressed(stream,**arrays)
        self.traces.append(dict(scheme=self.current_scheme,step=result['step'],binding=file_binding(path),
            raw_gradient_L2=result['raw_gradient_L2'],clip_scale=result['clip_scale'],**effect))
    def _parents(self):
        from assets.measure_c010_e095_fixed_risk_v1 import model_hash
        self.e._guard_fixed(values=True)
        require(model_hash(self.e.reference)==model_hash(self.e.candidate)==self.p['parent']['expected_model_state_sha256_from_archive'],'Frozen actual parents')
        self.parents_checked.append(self.current_scheme)
    def close(self,state):
        try:
            if self.e is not None and state['failure'] is None:self._parents()
            if self.observations:
                path=self.root/'bridge_observations_v1.npz'
                with path.open('xb') as stream:np.savez_compressed(stream,**self.observations)
                state['observations_binding']=file_binding(path)
            state.update(lineages=self.lineages,traces=self.traces,parents_verified_schemes=self.parents_checked,
                optimizer_instances=self.optimizer_instances,
                optimizer_step_outcome_unknown=False if self.stepper is None else self.stepper.step_outcome_unknown)
        except BaseException as exc:
            state['failure']=state['failure'] or dict(type=type(exc).__name__,message=str(exc));raise
        finally:
            state.update(schema='c010_split_learning_worker_v1',protocol_sha256=self.token['protocol_sha256'],attempt_nonce=self.token['nonce'],
                elapsed_from_owner=time.monotonic()-self.token['start'],peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),default_promotion=False,automatic_quality_start=False)
            bounded_json(self.root/'worker_result_v1.json',state)
            self.e=self.stepper=self.source=None;self.observations.clear();gc.collect()


def audit_worker(p,root,worker,check):
    """CPU reader of new snapshots/gradients/observations, no parent model."""
    from types import SimpleNamespace
    require(not torch.cuda.is_initialized(),'CPU audit never initializes GPU')
    require(worker['failure'] is None and worker['fields']==736 and worker['updates']==worker['VJPs']==64
        and worker['parents_verified_schemes']==list(SCHEMES) and not worker['optimizer_step_outcome_unknown'],'Complete unchanged learning worker')
    reads=[];finite_checks=0;components={};endpoints={}
    for scheme in SCHEMES:
        lineage=worker['lineages'][scheme]
        base,adapter,expected=load_scheme_components(scheme,p['factory_handoff_binding'])
        expected['actual_parent_checkpoint_verified']=True
        require(lineage==expected,'Actual U/W geometry lineage agrees with bound factory')
        components[scheme]=(base,adapter)
        rows=[r for r in worker['snapshots'] if r['scheme']==scheme];traces=[r for r in worker['traces'] if r['scheme']==scheme]
        for row in rows:
            require(Path(row['binding']['path']).resolve()==Path(root).resolve()/scheme/f'step_{row["step"]:03d}.pt','In-attempt snapshot path')
        reads.append(audit_scheme(rows,traces,scheme,p['design']['optimizer']['LR_fixed_for_each_scheme'][scheme],lineage,check))
        endpoints[scheme]=torch.load(rows[-1]['binding']['path'],map_location='cpu',weights_only=True)['new_parameters']
        for row in traces:
            require(Path(row['binding']['path']).resolve()==Path(root).resolve()/scheme/f'gradient_{row["step"]:03d}.npz','In-attempt gradient trace')
            with np.load(row['binding']['path'],allow_pickle=False) as z:
                expected_keys={k+'_'+str(i) for k in ('raw','clipped','delta') for i in range(2)}|{k+'_'+str(i) for k in ('hidden','mask') for i in range(8)}
                require(set(z.files)==expected_keys,'Exact update trace arrays')
                value=finite_response_record(SimpleNamespace(adapter=adapter),tuple(torch.from_numpy(z['delta_'+str(i)].copy()) for i in range(2)),
                    [(z['hidden_'+str(i)],z['mask_'+str(i)]) for i in range(8)])['fixed_hidden_finite_response_RMS']
                require(abs(value-row['fixed_hidden_finite_response_RMS'])<=1e-12+1e-9*abs(value),'Fixed-H finite response receipt')
                finite_checks+=1
    b=worker['observations_binding'];require(Path(b['path']).resolve()==Path(root).resolve()/'bridge_observations_v1.npz' and file_binding(b['path'])==b,'Bound bridge observations')
    expected_keys={f'{s}_s{step}_r{r}_d{d}_{k}' for s,step in (('shared_zero',0),(SCHEMES[0],32),(SCHEMES[1],32))
        for r in range(4) for d in range(8) for k in ('hidden','mask','xt','time','prefix','pred','base','DC','AC')}
    with np.load(b['path'],allow_pickle=False) as z:
        require(set(z.files)==expected_keys,'Exact96 observation sets')
        for key in z.files:
            require(np.isfinite(z[key]).all(),'Finite original-bridge observations')
            if '_s32_' in key and key.endswith(('_hidden','_mask','_xt','_time','_prefix','_base')):
                tail=key.split('_s32_',1)[1];original='shared_zero_s0_'+tail
                require(np.array_equal(z[key],z[original]),'Frozen backbone/bridge context baseline parity')
        from utils.c010_arm_dual_executor import arm_coordinates
        arms=np.asarray(arm_coordinates());protected=np.asarray([i for i in range(192) if i not in set(arms)])
        for namespace,step in (('shared_zero',0),(SCHEMES[0],32),(SCHEMES[1],32)):
            scheme=SCHEMES[0] if step==0 else namespace;base,adapter=components[scheme]
            params={name:np.zeros(shape) for name,shape in zip(NAMES,((24,65),(24,64)))} if step==0 else {name:v.numpy().astype(np.float64) for name,v in endpoints[scheme].items()}
            weight=base.layers[0].weight.detach().numpy().astype(np.float64);bias=base.layers[0].bias.detach().numpy().astype(np.float64)
            last=base.layers[2].weight.detach().numpy().astype(np.float64);lastbias=base.layers[2].bias.detach().numpy().astype(np.float64)
            roots=[getattr(adapter,key).numpy().astype(np.float64) for key in ('DC_root','AC_root')]
            for source in range(4):
                for draw in range(8):
                    check();key=f'{namespace}_s{step}_r{source}_d{draw}';h=z[key+'_hidden'];mask=z[key+'_mask']
                    require(h.shape==(1,34,512) and h.dtype==np.float32 and mask.shape==(1,34,192) and mask.dtype==bool,'Observation hidden/mask types')
                    n=int(mask[0,:,0].sum());require(n in (0,20) and np.array_equal(mask,np.broadcast_to((np.arange(34)<n)[None,:,None],mask.shape)),'Observation whole-frame prefix')
                    pre=h.astype(np.float64)@weight.T+bias;a=pre/(1+np.exp(-pre));mean=a[:,n:].mean(1,keepdims=True);free=(np.arange(34)>=n)[None,:,None]
                    fd=np.concatenate((np.broadcast_to(mean,a.shape),np.ones((1,34,1))),-1)*free;fa=(a-mean)*free
                    expected=(a@last.T+lastbias,fd@(params['V_DC']@roots[0]).T,fa@(params['V_AC']@roots[1]).T)
                    for suffix,value in zip(('base','DC','AC'),expected):
                        actual=z[key+'_'+suffix];require(actual.dtype==np.float32 and actual.shape==(1,34,24),'Observed residual shape/dtype')
                        error=float(np.linalg.norm(actual-value));require(error<=math.sqrt(np.finfo(np.float32).eps)*max(float(np.linalg.norm(value)),1e-30),'Independent snapshot/residual formula')
                    initial=z[f'shared_zero_s0_r{source}_d{draw}_pred'];pred=z[key+'_pred']
                    require(pred.shape==initial.shape==(1,34,192) and pred.dtype==np.float32 and np.array_equal(pred[...,protected],initial[...,protected]),'Original bridge protected-coordinate parity')
                    change=pred[...,arms].astype(np.float64)-initial[...,arms].astype(np.float64)
                    delta=z[key+'_DC'].astype(np.float64)+z[key+'_AC'].astype(np.float64)
                    bound=8*np.finfo(np.float32).eps*(np.abs(initial[...,arms])+2*np.abs(z[key+'_base'])+np.abs(delta)+np.finfo(np.float32).tiny)
                    require(np.all(np.abs(change-delta)<=bound),'Observed field change equals new increment within FP32 addition envelope')
    require(not torch.cuda.is_initialized(),'CPU reader stays on CPU')
    return dict(status='SYNTHETIC_PAIR_ARTIFACT_READER_PASS_ONLY' if worker['origin']=='synthetic_fixture' else 'NEW_V_ADAM_AND_PAIR_ARTIFACT_READBACK_PASS_NOT_QUALITY',schemes=reads,finite_step_receipts=finite_checks,
        snapshots=66,observation_sets=96,new_parent_fields=0,new_AD=0,new_updates=0,quality_evaluated=False)
