"""Lazy actual C32 components plus post-exit CPU tensor readback.

Only begin() imports Torch or reads training payloads. No sampler or deployment
capture API is used. Hidden/residual observations belong to the original bridge.
"""
import gc
import json
from pathlib import Path
import time

from utils.c010_c32_runtime import ROOT,read
from utils.c010_es_owned_process import bounded_json,file_binding,require


class RealPorts:
    origin='prospective_run'
    def __init__(self,plan,root,token,check):
        self.p,self.root,self.token,self.check=plan,Path(root),token,check
        self.e=self.optimizer=self.sources=self.torch=None
        self.hooks=[];self.observations={};self.active=None;self.within=None

    def begin(self,p,tick,observed,active,within):
        import psutil
        require(psutil.virtual_memory().available>=p['limits']['minimum_available_host_bytes'],'C32 startup host RAM')
        require(psutil.disk_usage(str(self.root)).free>=p['limits']['minimum_free_output_disk_bytes'],'C32 startup disk')
        import torch
        self.torch=torch
        require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=p['limits']['minimum_free_GPU_bytes'],'C32 startup GPU RAM')
        torch.cuda.reset_peak_memory_stats();self.check()
        from utils.c010_es_bound_inputs import load_original_parents,checked_bytes
        from utils.c010_original_source_adapter import load_joined_training
        original=json.loads(checked_bytes(p['original_candidate_binding'],cap=1<<20,check_budget=self.check))
        require(original['training_source_metadata']==p['training_sources'],'Exact C32 training source metadata')
        self.sources,join=load_joined_training(original,check_budget=self.check)
        bounded_json(self.root/'runtime_original_join_v1.json',join)
        self.e=load_original_parents(dict(common=dict(parent=p['parent']),source_bindings=p['parent_loader_source_bindings']),check_budget=self.check)
        require(sum(q.numel() for q in self.e.residual.parameters())==34392,'Exact C32 head capacity')
        opt=p['optimizer']
        self.optimizer=torch.optim.Adam(self.e.residual.parameters(),lr=opt['learning_rate'],
            betas=tuple(opt['betas']),eps=opt['eps'],weight_decay=opt['weight_decay'],foreach=opt['foreach'])
        require(not self.optimizer.state,'Fresh empty C32 Adam')
        self.active,self.within=active,within
        self.hooks=[m.register_forward_pre_hook(lambda module,args:tick()) for m in (self.e.reference,self.e.candidate)]
        def observe(module,inputs,output):
            task=active()
            if task['kind']!='original_monitor' or task['step'] not in (0,32):return
            observed();slot=within()-1
            prefix=f's{task["step"]}_r{task["source_index"]}_d{slot}'
            require(0<=slot<8 and prefix+'_hidden' not in self.observations,'Unique fixed C32 observation')
            hidden=inputs[0]
            require(hidden.shape==(1,34,512) and output.shape==(1,34,24)
                    and hidden.dtype==output.dtype==torch.float32,'Exact hidden and residual coordinates')
            self.observations[prefix+'_hidden']=hidden.detach().cpu().numpy().copy()
            self.observations[prefix+'_residual']=output.detach().cpu().numpy().copy()
        self.hooks.append(self.e.residual.register_forward_hook(observe))

    def graphs(self,task,before_vjp):
        from utils.c010_original_objective_control import OriginalArmField,build_control_graph,control_head_gradients
        graphs=[];field=OriginalArmField(self.e,origin='prospective_control');gradient=None
        try:
            source=self.sources[task['source_index']]
            for slot,seed in enumerate(task['seeds']):
                self.check();features,motion,semantic,statistics=source.original_arguments(slot//2,device=self.e.device)
                graphs.append(build_control_graph(field,features,motion,semantic,statistics,seed=seed,
                    deadline=self.token['worker_deadline'],cancelled=lambda:(self.root/'STOP').exists()))
            require(field.calls==len(graphs)==8,'Exactly eight original full-loss graphs')
            values={k:sum(g.logs[k] for g in graphs)/8 for k in graphs[0].logs}
            if task['kind']=='original_update':
                before_vjp();gradient=control_head_gradients(tuple(graphs))
            bounded_json(self.root/('task_'+str(task['index'])+'_graph_readout_v1.json'),dict(
                task=task,values=values,preclip_gradient_L2=None if gradient is None else gradient['gradient_L2'],
                field_calls=field.calls,optimizer_completion_claimed=False,objective='unchanged_full_original_nine_terms'))
            return values,gradient
        finally:graphs.clear()

    def update(self,gradient,updated):
        torch=self.torch;params=tuple(self.e.residual.parameters())
        require(gradient is not None and len(gradient['gradients'])==len(params),'Complete C32 gradient')
        self.optimizer.zero_grad(set_to_none=True)
        try:
            for q,g in zip(params,gradient['gradients']):
                require(q.shape==g.shape and torch.isfinite(g).all(),'Finite matching C32 gradient');q.grad=g
            torch.nn.utils.clip_grad_norm_(params,self.p['optimizer']['max_grad_norm'],error_if_nonfinite=True)
            self.check();self.optimizer.step();updated()
            require(all(torch.isfinite(q).all() for q in params),'Finite C32 updated head')
            self.e._unchanged_parents()
        finally:self.optimizer.zero_grad(set_to_none=True)
        return gradient['gradient_L2']

    def snapshot(self,step):
        torch=self.torch
        from utils.c010_arm_zero_update_pipeline import _tree_hash
        require(all(q.grad is None for q in self.e.residual.parameters()),'No stale snapshot gradients')
        def cpu(value):
            if torch.is_tensor(value):return value.detach().cpu().clone()
            if isinstance(value,dict):return {k:cpu(v) for k,v in value.items()}
            if isinstance(value,list):return [cpu(v) for v in value]
            if isinstance(value,tuple):return tuple(cpu(v) for v in value)
            return value
        state=self.optimizer.state_dict()
        require((not state['state']) if step==0 else len(state['state'])==4
                and all(float(v['step'])==step for v in state['state'].values()),'Exact Adam step for every head block')
        head=cpu(dict(self.e.residual.state_dict()));state=cpu(state)
        path=self.root/('head_Adam_step_'+str(step)+'.pt')
        with path.open('xb') as stream:torch.save(dict(step=step,head=head,optimizer=state),stream)
        return dict(step=step,head_sha256=_tree_hash(head),binding=file_binding(path),Adam_empty=step==0)

    def parents_unchanged(self):
        from assets.measure_c010_e095_fixed_risk_v1 import model_hash
        return model_hash(self.e.reference)==model_hash(self.e.candidate)==self.p['parent']['expected_model_state_sha256_from_archive']

    def close(self,state):
        for hook in self.hooks:hook.remove()
        torch=self.torch
        state.update(schema='c010_C32_worker_v1',protocol_sha256=self.token['protocol_sha256'],attempt_nonce=self.token['nonce'],
            actual_model_calls=state['fields'],actual_optimizer_updates=state['updates'],
            peak_GPU_allocated_bytes=0 if torch is None or not torch.cuda.is_initialized() else torch.cuda.max_memory_allocated(),
            peak_GPU_reserved_bytes=0 if torch is None or not torch.cuda.is_initialized() else torch.cuda.max_memory_reserved(),
            elapsed_from_owner=time.monotonic()-self.token['start'],quality_evaluated=False,queued_actions=[])
        if self.observations:
            import numpy as np
            path=self.root/'training_bridge_observations_v1.npz'
            with path.open('xb') as stream:np.savez_compressed(stream,**self.observations)
            state['observations_binding']=file_binding(path)
        self.e=self.optimizer=self.sources=None;self.observations.clear();gc.collect()
        bounded_json(self.root/'worker_result_v1.json',state)


def audit_saved(p,root,worker,check):
    """CPU-only artifact audit after owned worker exit; no parent/model loading."""
    import os
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    import numpy as np
    import torch
    from utils.c010_arm_zero_update_pipeline import _tree_hash
    require(not torch.cuda.is_initialized(),'CPU C32 artifact reader')
    shapes={'layers.0.weight':(64,512),'layers.0.bias':(64,),
            'layers.2.weight':(24,64),'layers.2.bias':(24,)}
    heads={};steps=[]
    for row in worker['snapshots']:
        require(Path(row['binding']['path']).resolve()==Path(root).resolve()/('head_Adam_step_'+str(row['step'])+'.pt'),
                'Exact in-attempt snapshot path')
        check();require(file_binding(row['binding']['path'])==row['binding'],'Saved head/Adam bytes')
        bundle=torch.load(row['binding']['path'],map_location='cpu',weights_only=True)
        step=row['step'];require(bundle['step']==step and set(bundle['head'])==set(shapes),'Snapshot identity')
        for name,shape in shapes.items():
            q=bundle['head'][name]
            require(q.dtype==torch.float32 and tuple(q.shape)==shape and torch.isfinite(q).all(),'Finite head tensor')
        require(_tree_hash(bundle['head'])==row['head_sha256'],'Head content digest')
        opt=bundle['optimizer'];group=opt['param_groups']
        require(len(group)==1 and group[0]['params']==[0,1,2,3]
                and group[0]['lr']==p['optimizer']['learning_rate'] and tuple(group[0]['betas'])==tuple(p['optimizer']['betas'])
                and group[0]['eps']==p['optimizer']['eps'] and group[0]['weight_decay']==0
                and group[0]['foreach'] is False,'Saved optimizer configuration')
        if step==0:require(opt['state']=={},'Empty saved initial Adam')
        else:
            require(set(opt['state'])=={0,1,2,3},'Four saved Adam states')
            for i,(name,shape) in enumerate(shapes.items()):
                item=opt['state'][i];require(float(item['step'])==step,'Saved Adam step')
                for key in ('exp_avg','exp_avg_sq'):
                    q=item[key];require(q.dtype==torch.float32 and tuple(q.shape)==shape and torch.isfinite(q).all(),'Saved finite Adam moments')
                require((item['exp_avg_sq']>=0).all(),'Nonnegative Adam second moment')
        if step in (0,32):heads[step]={k:v.numpy().astype(np.float64) for k,v in bundle['head'].items()}
        steps.append(step)
    require(steps==list(range(33)),'Every head and Adam step saved')
    require(worker['snapshots'][0]['head_sha256']==p['prefix_replay']['initial_head_content_sha256']
            and worker['snapshots'][8]['head_sha256']==p['prefix_replay']['step8_head_content_sha256'],'Archived prefix tensor content')
    b=worker['observations_binding'];require(Path(b['path']).resolve()==Path(root).resolve()/'training_bridge_observations_v1.npz'
        and file_binding(b['path'])==b,'Exact in-attempt observation bytes')
    checked=0;largest=0.;hidden={}
    with np.load(b['path'],allow_pickle=False) as z:
        expected={f's{s}_r{r}_d{d}_{key}' for s in (0,32) for r in range(4) for d in range(8) for key in ('hidden','residual')}
        require(set(z.files)==expected,'Exact64 hidden/residual pairs')
        for step in (0,32):
            for source in range(4):
                for draw in range(8):
                    check();prefix=f's{step}_r{source}_d{draw}';x=z[prefix+'_hidden'];y=z[prefix+'_residual']
                    require(x.dtype==y.dtype==np.float32 and x.shape==(1,34,512) and y.shape==(1,34,24)
                            and np.isfinite(x).all() and np.isfinite(y).all(),'Finite archived bridge observations')
                    key=source,draw
                    if step==0:hidden[key]=x.copy()
                    else:require(np.array_equal(hidden[key],x),'Frozen bridge backbone hidden values changed')
                    h=heads[step];a=x.astype(np.float64)@h['layers.0.weight'].T+h['layers.0.bias']
                    expected_y=(a*.5*(1+np.tanh(a*.5)))@h['layers.2.weight'].T+h['layers.2.bias']
                    diff=np.abs(expected_y-y);largest=max(largest,float(diff.max()))
                    require(np.all(diff<=1e-7+1e-4*np.abs(expected_y)),'CPU small-head function/observation mismatch')
                    checked+=1
    require(not torch.cuda.is_initialized(),'No GPU reader initialization')
    return dict(status='SYNTHETIC_ARTIFACT_TEST_ONLY' if worker['origin']=='synthetic_fixture' else 'HEAD_ADAM_AND_TRAINING_BRIDGE_ARTIFACT_READBACK_PASS',
        origin=worker['origin'],snapshots=33,observation_pairs=checked,
        maximum_head_function_absolute_difference=largest,hidden_0_32_equal=True,
        new_parent_model_calls=0,CPU_small_head_recomputations=64,new_updates=0,new_sampling=0,
        quality_evaluated=False,producer_authenticated=False)
