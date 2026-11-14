"""Lazy actual W continuation ports, admitted before loading data or parents."""
import gc
import time
from pathlib import Path
import numpy as np
import torch
from utils import c010_W32_owned_contract_v2 as C
from utils.c010_W32_Adam_restore_v1 import W32Adam
from utils.c010_split_V_optimizer_v1 import load_scheme_components,finite_response_record
from utils.c010_es_owned_process import bounded_json,file_binding,require


class RealPorts:
    origin='prospective_learning'
    def __init__(self,p,token,root,check):
        self.p,self.token,self.root,self.check=p,token,Path(root),check
        self.e=self.source=self.stepper=None;self.ticket=None;self.traces=[];self.observations={};self.hidden=[];self.parents=[];self.optimizer_instances=0;self.optimizer_creation_attempted=False

    def initialize(self):
        C.admit(self.p,self.token['launch_scope']);C.sources(self.p);self.check();require(self.e is None and self.optimizer_instances==0,'Initialize own continuation once')
        from utils.c010_repeat_parent_loader_v1 import load_original_parents
        from utils.c010_original_source_adapter import load_joined_training
        from utils.c010_whitened_arm_executor_v3 import WhitenedArmExecutor
        b=self.p['original_candidate_binding'];require(file_binding(b['path'])==b,'Exact original train join')
        self.source,join=load_joined_training(C.read(b['path']),check_budget=self.check);bounded_json(self.root/'original_training_join_v2.json',join)
        old=load_original_parents(dict(common=dict(parent=self.p['parent']),source_bindings=self.p['parent_loader_source_bindings']),check_budget=self.check)
        base,adapter,lineage=load_scheme_components(C.W,self.p['factory_handoff_binding']);lineage['actual_parent_checkpoint_verified']=True
        require(lineage==self.p['source_lineage'],'Exact source feature/geometry lineage')
        self.e=WhitenedArmExecutor(old.reference,old.candidate,base_head=base,adapter=adapter,origin='prospective_component');del old
        self.optimizer_creation_attempted=True
        self.stepper=W32Adam(self.e,origin=self.origin,check=self.check,p=self.p,scope=self.token['launch_scope']);self.optimizer_instances=1
        (self.root/C.W).mkdir(exist_ok=False);bounded_json(self.root/'restore_receipt_v1.json',self.stepper.restoration);return self.stepper.restoration

    def snapshot(self,absolute):
        require(self.stepper.step==absolute,'Exact absolute snapshot');return self.stepper.save(self.root/C.W)

    def graphs(self,task,tick,before_vjp):
        from utils.c010_whitened_original_objective_v2 import original_objective_session
        update=task['kind']=='update';observe=not update and task['absolute_step'] in (32,544)
        if update:self.ticket=self.stepper.ticket(task)
        traces=[];logs=[];payload=None;hooks=[]
        with original_objective_session(self.e,deadline_monotonic=self.token['worker_deadline'],cancelled=lambda:(self.check() or False)) as session:
            def before(m,args,kwargs):
                tick();require(len(traces)<8,'Eight original field graphs only');r=dict(mask=kwargs['y']['outpainting_mask'].detach().cpu().numpy().copy())
                if observe:r.update(xt=args[0].detach().cpu().numpy().copy(),time=kwargs['timesteps'].detach().cpu().numpy().copy(),prefix=kwargs['y']['gt'].detach().cpu().numpy().copy())
                traces.append(r)
            hooks=[self.e.candidate.register_forward_pre_hook(before,with_kwargs=True),
                self.e.reference.register_forward_pre_hook(lambda *a:(_ for _ in ()).throw(ValueError('Reference fields forbidden in original training bridge'))),
                self.e.candidate.encoder_ges.out.register_forward_pre_hook(lambda m,a:traces[-1].update(hidden=a[0].detach().cpu().numpy().copy()))]
            try:
                for slot,seed in enumerate(task['seeds']):
                    args=self.source[task['source_index']].original_arguments(slot//2,device=self.e._engine.device);graph=session.build(*args,seed=seed);logs.append(graph.logs)
                    if observe:
                        key=f'Wcont_a{task["absolute_step"]}_r{task["source_index"]}_d{slot}'
                        for k,v in traces[-1].items():self.observations[key+'_'+k]=v
                        with torch.no_grad():
                            h=torch.from_numpy(traces[-1]['hidden']).to(self.e._engine.device);base=self.e.base_head.layers(h);dc,ac=self.e.adapter.components(h,graph.known_mask)
                        for k,v in (('pred',graph.prediction),('base',base),('DC',dc),('AC',ac)):self.observations[key+'_'+k]=v.detach().cpu().numpy().copy()
                if update:before_vjp();payload=session.gradients(tuple(session.graphs))
            finally:
                for hook in hooks:hook.remove()
        self.hidden=[(r['hidden'],r['mask']) for r in traces];return {k:sum(v[k] for v in logs)/8 for k in logs[0]},payload

    def apply(self,task,payload,committed):
        result=self.stepper.apply(self.ticket,payload,committed);self.ticket=None;absolute=result['step']
        effect=finite_response_record(self.e,result['delta'],self.hidden);arrays={k+'_'+str(i):v.numpy().copy() for k in ('raw','clipped','delta') for i,v in enumerate(result[k])}
        for i,(h,m) in enumerate(self.hidden):arrays['hidden_'+str(i)]=h;arrays['mask_'+str(i)]=m
        path=self.root/C.W/f'gradient_absolute_{absolute:06d}.npz'
        with path.open('xb') as stream:np.savez_compressed(stream,**arrays)
        self.traces.append(dict(absolute_step=absolute,relative_step=absolute-32,scheme=C.W,binding=file_binding(path),raw_gradient_L2=result['raw_gradient_L2'],clip_scale=result['clip_scale'],**effect))

    def close(self,state):
        try:
            if self.e is not None and state['failure'] is None:
                from assets.measure_c010_e095_fixed_risk_v1 import model_hash
                self.e._guard_fixed(values=True);require(model_hash(self.e.reference)==model_hash(self.e.candidate)==self.p['parent']['expected_model_state_sha256_from_archive'],'Frozen parent states after continuation');self.parents=[C.W]
            if self.observations:
                path=self.root/'bridge_observations_v2.npz'
                with path.open('xb') as stream:np.savez_compressed(stream,**self.observations)
                state['observations_binding']=file_binding(path)
        except BaseException as exc:
            state['failure']=state['failure'] or dict(type=type(exc).__name__,message=str(exc));state['terminal_kind']='RUNTIME_FAILURE';raise
        finally:
            state.update(schema='c010_W32_continuation_worker_v2',protocol_sha256=C.digest(self.p),attempt_nonce=self.token['nonce'],traces=self.traces,
                optimizer_instances=self.optimizer_instances,parents_verified_schemes=self.parents,
                optimizer_creation_attempted=self.optimizer_creation_attempted,optimizer_creation_outcome_unknown=self.optimizer_creation_attempted and self.stepper is None,
                optimizer_step_outcome_unknown=False if self.stepper is None else self.stepper.step_outcome_unknown,
                elapsed_from_owner=time.monotonic()-self.token['start'],peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),automatic_quality_start=False,default_promotion=False)
            bounded_json(self.root/'worker_result_v1.json',state)
            self.e=self.source=self.stepper=None;self.observations.clear();gc.collect()
