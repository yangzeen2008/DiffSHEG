"""Only the newly added same-hidden shadow and weighted projection CPU checks."""
import copy
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require


def prepare():
    from assets import run_c010_E64_shadow_trace_v1 as E
    require(not E.OUT.exists(),'Exclusive new shadow preparation')
    E.OUT.mkdir(exist_ok=False);start=time.monotonic()
    import numpy as np
    import torch
    import psutil
    from utils.c010_arm_dual_executor import ArmVelocityResidual
    from utils.c010_arm_zero_update_pipeline import _tree_hash
    from utils.c010_E64_shadow_observer_v1 import Observer,weighted_project
    d=E.read(E.DESIGN);original=E.read(E.RUN/'enabled_protocol_v1.json');torch.set_num_threads(1)
    def check():require(time.monotonic()-start<60 and psutil.Process().memory_info().rss<1<<30,'CPU60s/1GiB preparation')
    heads={}
    for step in (32,64):
        snap=d['E'+str(step)+'_snapshot'];require(file_binding(snap['binding']['path'])==snap['binding'],'Frozen saved head bytes')
        bundle=torch.load(snap['binding']['path'],map_location='cpu',weights_only=True)
        E.R.validate_bundle(bundle,snap,original['optimizer'],step=step)
        h=ArmVelocityResidual(512).eval();h.load_state_dict(bundle['head'],strict=True)
        if step==32:h.requires_grad_(False)
        heads[step]=h
    class Parent(torch.nn.Module):
        def __init__(self):
            super().__init__();self.encoder_ges=torch.nn.Module();self.encoder_ges.out=torch.nn.Linear(512,141)
        def forward(self,x,timesteps,**kwargs):
            hidden=torch.cat([x,x,x[...,:128]],dim=-1)
            return torch.cat([self.encoder_ges.out(hidden),x[...,141:]*.1],dim=-1)
    ref=Parent().eval();cand=copy.deepcopy(ref).eval()
    e=SimpleNamespace(reference=ref,candidate=cand,residual=heads[64],arm=torch.tensor(original['arm_coordinates']))
    observer=Observer(e,heads[32],check);x=torch.arange(34*192,dtype=torch.float32).reshape(1,34,192)/1000
    hashes={n:_tree_hash(h.state_dict()) for n,h in heads.items()};rng=torch.random.get_rng_state().clone()
    def cycle():
        outputs=[]
        for branch,model in enumerate((ref,cand)):
            for t in (1.,.99,.99,.98):
                hook=None
                if branch==1:hook=model.encoder_ges.out.register_forward_hook(lambda m,a,o:o.index_add(-1,e.arm,e.residual(a[0])))
                try:outputs.append(model(x,timesteps=torch.tensor([t*1000])).clone())
                finally:
                    if hook is not None:hook.remove()
        return outputs
    with torch.no_grad():
        before=cycle();observer.attach()
        try:after=cycle()
        finally:observer.remove()
        require(all(torch.equal(a,b) for a,b in zip(before,after)),'New shadow does not alter actual outputs')
        require(observer.count==[4,4] and observer.shadow_calls==observer.same_hidden_checks==4
            and observer.pending_hidden is None and not observer.handles,'One new shadow per real candidate head and clean hook removal')
        require(torch.equal(rng,torch.random.get_rng_state()),'Shadow consumes no global CPU random stream')
    rejected=[]
    def reject(name,fn):
        try:fn()
        except ValueError:rejected.append(name)
        else:raise AssertionError('Unexpected accepted '+name)
    reject('alias_of_actual_head',lambda:Observer(e,e.residual,check))
    with torch.no_grad():
        hidden=torch.zeros(1,34,512)
        reject('shadow_outside_candidate_context',lambda:observer.shadow_before(e.residual,(hidden,)))
        capped=Observer(e,heads[32],check);capped.active=(1,(0,0,0));capped.base_seen=True;capped.shadow_calls=800
        reject('shadow_call_801',lambda:capped.shadow_before(e.residual,(hidden,)))
        class Inplace(torch.nn.Module):
            def forward(self,x):x.add_(1);return x[...,:24]*0
        mutating=Observer(e,Inplace().eval(),check);mutating.active=(1,(0,0,0));mutating.base_seen=True
        reject('shadow_mutates_hidden',lambda:mutating.shadow_before(e.residual,(hidden.clone(),)))
    weights=np.full((50,4),.02)*np.array([1,2,2,1])[None,:]/6
    known=np.ones((50,4,10,24),dtype=np.float64)*2
    known[:,:,::2,:]+=1;known[:,:,1::2,:]-=1
    projection=weighted_project(known,weights,np)
    require(abs(projection['RMS']-math.sqrt(5))<1e-14 and abs(projection['AC_RMS']-1)<1e-14
        and abs(projection['constant_fraction']-.8)<1e-14,'Independent analytic constant2 plus alternating1 projection')
    for n,h in heads.items():
        require(_tree_hash(h.state_dict())==hashes[n] and all(q.grad is None for q in h.parameters()),'Both real saved heads unchanged without gradients')
    require(not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'No original parent/trainer/CUDA')
    check()
    bounded_json(E.OUT/'CPU_shadow_observer_v1.json',dict(status='NEW_SHADOW_SAME_INPUT_NO_MUTATION_AND_WEIGHTED_PROJECTION_PASS',
        synthetic_parent_calls=16,observed_synthetic_parent_calls=8,observed_shadow_calls=4,same_hidden_checks=4,
        actual_original_parent_calls=0,AD=0,updates=0,optimizer_instances=0,label_payload_reads=0,
        original_heads_unchanged=True,actual_outputs_bitwise_unchanged=True,RNG_unchanged=True,rejections=rejected,
        analytic_projection=projection,CPU_seconds=time.monotonic()-start,peak_RSS_bytes=psutil.Process().memory_info().peak_wset,
        source_bindings=[file_binding(Path(__file__)),file_binding(ROOT/'utils/c010_E64_shadow_observer_v1.py'),
            file_binding(ROOT/'assets/run_c010_E64_shadow_trace_v1.py')],
        snapshot_bindings=[d['E32_snapshot']['binding'],d['E64_snapshot']['binding']]))
    bounded_json(E.DEFAULT,E.build(E.DEFAULT));E.sources(E.load())
    reject('default_disabled_before_scope',lambda:E.admit(E.load(),None))
    enabled=copy.deepcopy(E.load())
    for k in E.FLAGS:enabled[k]=True
    reject('old_training_scope_not_observation',lambda:E.admit(enabled,file_binding(E.RUN/'single_E59_suffix_scope_v1.json')))
    bounded_json(E.OUT/'CPU_admission_v1.json',dict(status='NEW_ZERO_UPDATE_SCOPE_REJECTIONS_PASS',rejections=rejected[-2:],
        execution_flags={k:E.read(E.DEFAULT)[k] for k in E.FLAGS},AD=0,updates=0,scope_created=False))
    print('E64_SAME_HIDDEN_SHADOW_PREPARED_DISABLED_NO_TRAINING')


if __name__=='__main__':prepare()
