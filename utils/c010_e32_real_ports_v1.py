"""Lazy E32 compute adapter. Existing ES, original loss and Adam math reused."""
from pathlib import Path
import gc
import json

from utils.c010_es_owned_process import bounded_json,file_binding,require


def endpoint_labels(inputs,row,t,ledger,event):
    used=[False]
    def load():
        require(not used[0] and ledger.active is t and ledger.within==3200,'E32 labels once after both complete draws')
        used[0]=True
        identity={k:row[k] for k in ('clip','source_speaker_id','window_indices')};identity['seed']=row['noise_seed']
        label=inputs._label(row,identity)
        event(dict(event='ES_label_return',task=t['index'],fields=ledger.within,source_index=t['source_index'],pair_seed=t['seeds'][0],lookup_identity=identity))
        return label
    return load


class RealPorts:
    origin='prospective_learning'
    def __init__(self,p,token,root,check,event):
        self.p,self.token,self.root,self.check,self.event=p,token,Path(root),check,event
        self.e=self.optimizer=self.sources=self.inputs=self.torch=None
        self.hooks=[];self.traces=[];self.ledger=None

    def begin(self,ledger):
        import psutil
        p=self.p
        require(psutil.virtual_memory().available>=p['limits']['minimum_available_host_bytes'] and psutil.disk_usage(str(self.root)).free>=p['limits']['minimum_free_output_disk_bytes'],'E32 host/disk floors before model')
        import torch
        self.torch=torch
        require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=p['limits']['minimum_free_GPU_bytes'],'E32 GPU floor')
        torch.cuda.reset_peak_memory_stats();self.check()
        from utils.c010_es_bound_inputs import load_original_parents,BoundInputs,checked_bytes
        from utils.c010_original_source_adapter import load_joined_training
        candidate=json.loads(checked_bytes(p['original_candidate_binding'],cap=1<<20,check_budget=self.check))
        require(candidate['training_source_metadata']==p['data']['train'],'Same original C/E training join')
        self.sources,join=load_joined_training(candidate,check_budget=self.check)
        bounded_json(self.root/'runtime_original_join_v1.json',join)
        self.e=load_original_parents(dict(common=dict(parent=p['parent']),source_bindings=p['parent_loader_source_bindings']),check_budget=self.check)
        require(sum(q.numel() for q in self.e.residual.parameters())==34392,'Old34392 head,not3096 W adapter')
        o=p['optimizer'];self.optimizer=torch.optim.Adam(self.e.residual.parameters(),lr=o['learning_rate'],betas=tuple(o['betas']),eps=o['eps'],weight_decay=o['weight_decay'],foreach=o['foreach'])
        require(not self.optimizer.state,'Fresh E32 Adam,not reset at8')
        self.inputs=BoundInputs(p,check_budget=self.check,read_receipt=lambda row:self.event(dict(event='input_payload_read',receipt=row)))
        self.ledger=ledger
        self.hooks=[m.register_forward_pre_hook(lambda module,args:ledger.field()) for m in (self.e.reference,self.e.candidate)]

    def snapshot(self,step):
        # This existing pure numeric helper saves the full four-block head/Adam.
        from utils.c010_c32_real_ports import RealPorts as C32
        return C32.snapshot(self,step)

    def update(self,gradient,updated):
        from utils.c010_c32_real_ports import RealPorts as C32
        return C32.update(self,gradient,updated)

    def original_monitor(self,t):
        from utils.c010_c32_real_ports import RealPorts as C32
        def no_AD():raise ValueError('E32 original loss monitor cannot update')
        return C32.graphs(self,t,no_AD)

    def pair(self,t,ledger):
        from utils.c010_conditional_endpoint_pair import generate_conditional_endpoint_pair
        from utils.c010_es_control_objective import selected_head_gradients
        torch=self.torch;row=self.p['data']['train'][t['source_index']]
        features,identity=self.inputs.conditions(row,device=self.e.device)
        source_identity={k:identity[k] for k in ('clip','source_speaker_id','window_indices')}
        labels=endpoint_labels(self.inputs,row,t,ledger,self.event)
        pair=None;gradient=None
        try:
            pair=generate_conditional_endpoint_pair(self.e,features,source_identity=source_identity,pair_seed=t['seeds'][0],load_labels=labels,
                deadline_monotonic=self.token['worker_deadline'],cancelled=lambda:(self.root/'STOP').exists())
            require(ledger.within==3200,'Complete own-history pair before AD')
            values={name:float(getattr(pair.terms,attr).detach()) for name,attr in (('attraction','attraction'),('repulsion','repulsion'),('full_ES','score'))}
            if t['kind']=='endpoint_update':
                ledger.before_AD();gradient=selected_head_gradients(pair,'B_full_ES');ledger.after_AD()
                path=self.root/('gradient_step_'+str(t['step'])+'.pt')
                with path.open('xb') as stream:torch.save(dict(step=t['step'],gradients=[g.detach().cpu().clone() for g in gradient['gradients']]),stream)
                self.traces.append(dict(step=t['step'],binding=file_binding(path),preclip_gradient_L2=gradient['gradient_L2']))
            bounded_json(self.root/('task_'+str(t['index'])+'_ES_readout_v1.json'),dict(task=t,values=values,pair_receipt=pair.receipt,optimizer_completion_claimed=False))
            return values,gradient
        finally:pair=None

    def replay_E8(self,snapshot):
        torch=self.torch;b=self.p['E8_binding'];self.check()
        require(file_binding(b['path'])==b,'Original E8 bytes before comparison')
        old=torch.load(b['path'],map_location='cpu',weights_only=True)
        actual=self.e.residual.state_dict()
        require(set(old)==set(actual) and all(torch.equal(old[k],actual[k].detach().cpu()) for k in old),'Exact E8 tensor replay')
        require(file_binding(b['path'])==b,'Original E8 unchanged during comparison')
        bounded_json(self.root/'E8_replay_v1.json',dict(status='EXACT_E8_HEAD_REPLAY_PASS',old_binding=b,new_snapshot=snapshot,tolerance=0,Adam_reset_at8=False))
        return True

    def parents_unchanged(self):
        from utils.c010_c32_real_ports import RealPorts as C32
        return C32.parents_unchanged(self)

    def close(self,state):
        for h in self.hooks:h.remove()
        self.hooks.clear()
        if self.optimizer is not None:self.optimizer.zero_grad(set_to_none=True)
        from utils.c010_e32_runtime_v1 import digest
        state.update(schema='c010_E32_worker_v1',protocol_sha256=digest(self.p),attempt_nonce=self.token['nonce'],gradient_traces=self.traces,
            ES_label_payload_reads=0 if self.inputs is None else self.inputs.payload_reads,quality_evaluated=False,queued_actions=[])
        self.e=self.optimizer=self.sources=self.inputs=None;gc.collect()
        bounded_json(self.root/'worker_result_v1.json',state)


def audit_saved(p,root,w,check):
    """Post-exit CPU readback of NEW E32 artifacts; never a quality scorer."""
    import numpy as np
    import torch
    from utils.c010_arm_zero_update_pipeline import _tree_hash
    require(not torch.cuda.is_initialized(),'CPU E32 artifact reader only')
    root=Path(root).resolve();require(w['origin'] in ('prospective_learning','synthetic_fixture') and w['failure'] is None,'Explicit complete E32 artifact origin')
    require((w['fields'],w['AD_attempts'],w['AD_completed'],w['updates'])==(166432,32,32,32) and w['pending_AD'] is w['pending_update'] is None,'Complete actual counters')
    require(w.get('ES_label_payload_reads')==36,'Exactly32 update and4 endpoint-monitor label returns')
    require([s['step'] for s in w['snapshots']]==list(range(33)) and [t['step'] for t in w['gradient_traces']]==list(range(1,33)),'All33 snapshots and32 gradient traces')
    shapes=((64,512),(64,),(24,64),(24,));names=('layers.0.weight','layers.0.bias','layers.2.weight','layers.2.bias')
    def load(binding,filename):
        check();require(Path(binding['path']).resolve()==root/filename and file_binding(binding['path'])==binding,'Exact in-attempt E32 artifact')
        require(binding['bytes']<=2<<20,'Bounded E32 head/gradient tensor container')
        return torch.load(binding['path'],map_location='cpu',weights_only=True)
    prev=None;largest=0.;blocks=0
    for s in w['snapshots']:
        step=s['step'];bundle=load(s['binding'],'head_Adam_step_'+str(step)+'.pt')
        require(bundle['step']==step and set(bundle['head'])==set(names) and _tree_hash(bundle['head'])==s['head_sha256'],'Exact saved E32 head content')
        opt=bundle['optimizer'];group=opt['param_groups']
        require(len(group)==1 and group[0]['params']==[0,1,2,3] and group[0]['lr']==p['optimizer']['learning_rate'] and tuple(group[0]['betas'])==tuple(p['optimizer']['betas']) and group[0]['eps']==p['optimizer']['eps'] and group[0]['weight_decay']==0 and group[0]['foreach'] is False,'Unchanged own E32 Adam configuration')
        for name,shape in zip(names,shapes):
            q=bundle['head'][name];require(q.dtype==torch.float32 and tuple(q.shape)==shape and torch.isfinite(q).all(),'Finite FP32 E32 head')
        if step==0:
            require(not opt['state'] and s['head_sha256']==p['initial_head_sha256'],'Shared initial head and empty Adam')
        else:
            require(set(opt['state'])=={0,1,2,3},'Every head block owns Adam state')
            trace=load(w['gradient_traces'][step-1]['binding'],'gradient_step_'+str(step)+'.pt')
            require(trace['step']==step and len(trace['gradients'])==4,'Own gradient step')
            for i,shape in enumerate(shapes):
                g=trace['gradients'][i];st=opt['state'][i]
                require(g.dtype==torch.float32 and tuple(g.shape)==shape and torch.isfinite(g).all() and float(st['step'])==step,'Finite gradient and absolute Adam step')
                for key in ('exp_avg','exp_avg_sq'):
                    q=st[key];require(q.dtype==torch.float32 and tuple(q.shape)==shape and torch.isfinite(q).all(),'Finite correctly shaped Adam moments')
                require((st['exp_avg_sq']>=0).all(),'Nonnegative Adam second moments')
            # Independent FP64 equations; compare FP32 moment and weight-delta errors.
            gs=[g.numpy().astype(np.float64) for g in trace['gradients']]
            norm=float(np.sqrt(sum(float(np.sum(g*g)) for g in gs)));scale=min(1.,.5/(norm+1e-6))
            b1,b2=p['optimizer']['betas'];lr=p['optimizer']['learning_rate'];eps=p['optimizer']['eps']
            for i,name in enumerate(names):
                g=gs[i]*scale;oldstate={} if step==1 else prev['optimizer']['state'][i]
                m0=np.zeros_like(g) if step==1 else oldstate['exp_avg'].numpy().astype(np.float64)
                v0=np.zeros_like(g) if step==1 else oldstate['exp_avg_sq'].numpy().astype(np.float64)
                m=b1*m0+(1-b1)*g;v=b2*v0+(1-b2)*g*g
                old=prev['head'][name].numpy().astype(np.float64)
                expected=(old-lr*(m/(1-b1**step))/(np.sqrt(v/(1-b2**step))+eps)).astype(np.float32).astype(np.float64)-old
                actual=bundle['head'][name].numpy().astype(np.float64)-old
                pairs=[(opt['state'][i]['exp_avg'].numpy(),m),(opt['state'][i]['exp_avg_sq'].numpy(),v),(actual,expected)]
                for a,b in pairs:
                    error=float(np.linalg.norm((a-b).ravel())/max(float(np.linalg.norm(b.ravel())),1e-20));largest=max(largest,error)
                    require(error<=float(np.sqrt(np.finfo(np.float32).eps)),'Independent E32 Adam moment/finite-delta readback')
                blocks+=1
        prev=bundle
    replay=read_replay(root/'E8_replay_v1.json');require(replay['status']=='EXACT_E8_HEAD_REPLAY_PASS' and replay['old_binding']==p['E8_binding'] and replay['new_snapshot']==w['snapshots'][8],'Bound exact E8 replay receipt')
    require(not torch.cuda.is_initialized(),'No CUDA readback')
    return dict(status='SYNTHETIC_ADAM_READBACK_TEST_ONLY' if w['origin']=='synthetic_fixture' else 'E32_HEAD_ADAM_GRADIENT_READBACK_PASS_NOT_QUALITY',
        origin=w['origin'],snapshots=33,gradient_traces=32,independent_block_steps=blocks,maximum_relative_error=largest,quality_evaluated=False,new_parent_fields=0,updates=0)


def read_replay(path):
    return json.loads(Path(path).read_text(encoding='utf8'))
