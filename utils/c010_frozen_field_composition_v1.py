"""Independent three-track, frozen-field inference component; never a launcher.

R is the full E9 reference, N the native E140 control, A the E140-arm/E9-rest
composition. Callers own three separate models and provide legal audio/noise.
No checkpoint/dataset reader, learned head, optimizer or graph mode exists.
Actual checkpoint identity, process resources and physical quality are external.
"""
import copy
import hashlib
import math
import threading
import time

import torch
from torch import nn

from utils.c010_arm_dual_executor import (
    FROZEN_SOURCE, ROOT, WindowNoise, arm_coordinates, require,
    _clone_features, _mutable_ids, _same_tree, _stable_rng, _storage_key, _tensors,
)
from utils.rollout_stage0 import _copy_features, _EvaluationGuard
from utils.window_stitching import make_prefix_inpaint


class FrozenFieldComposition:
    """Freeze exclusively supplied models; accept unlike R vs matching N/A.

This does not subclass, patch or relax ArmDualTrajectoryExecutor. Identity of
real E9/E140 checkpoints is not certified by matching tensor structure here.
An exceptional run poisons this instance; a real owner must not auto-retry it.
"""
    def __init__(self, reference, native, composite):
        for rel, expected in FROZEN_SOURCE.items():
            require(hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==expected,
                    'Frozen inference source changed: '+rel)
        self.models=(reference,native,composite)
        require(all(isinstance(m,nn.Module) for m in self.models),'Three owned modules required')
        modules=[tuple(m.modules()) for m in self.models]
        for i in range(3):
            for j in range(i):
                require(not {id(v) for v in modules[i]} & {id(v) for v in modules[j]},'Models share modules')
        states=[m.state_dict(keep_vars=True) for m in self.models]
        require(bool(states[0]) and all(s.keys()==states[0].keys() for s in states),'Same nonempty architecture required')
        stores=[{_storage_key(v) for v in s.values() if v.numel()} for s in states]
        options=[]
        for i in range(3):
            for j in range(i):
                require(not stores[i] & stores[j],'Models share tensor storage')
            require(hasattr(self.models[i],'opt'),'Explicit original inference options required')
            opt=self.models[i].opt
            require(getattr(opt,'fm_prefix_condition',False) and getattr(opt,'split_pos',None)==141,
                    'Original prefix-conditioned141+51 field required')
            require(not getattr(opt,'visualize_unify_x0_step',False),'Field file output forbidden')
            require(not getattr(opt,'classifier_free',False),'Fixed design has CFG disabled')
            require(not getattr(opt,'expression_only',False) and not getattr(opt,'gesture_only',False)
                    and getattr(opt,'expCondition_gesture_only',None) in (None,False),'Full joint fields required')
            require(_same_tree(opt,self.models[0].opt),'Inference options must match')
            ids=set()
            for module in modules[i]:
                if hasattr(module,'opt'):ids.update(_mutable_ids(module.opt))
                require(not any(getattr(module,k) for k in ('_forward_hooks','_forward_pre_hooks','_backward_hooks')),
                        'Preexisting model hooks forbidden')
            options.append(ids)
        for i in range(3):
            for j in range(i):require(not options[i] & options[j],'Models share mutable options')
        for key,value in states[0].items():
            require(all(s[key].shape==value.shape and s[key].dtype==value.dtype for s in states),'State schema mismatch')
            require(_same_tree(states[1][key],states[2][key]),'Native/composite E140 states differ at '+key)
        params=[p for m in self.models for p in m.parameters()]
        require(bool(params) and all(p.dtype==torch.float32 and p.grad is None for p in params),
                'FP32 owned inference parameters without gradients required')
        self.device=params[0].device
        require(self.device.type in ('cpu','cuda') and all(v.device==self.device for s in states for v in s.values()),
                'One explicit CPU/CUDA device required')
        for m in self.models:m.requires_grad_(False);m.eval()
        self.arm=torch.tensor(arm_coordinates(),dtype=torch.long,device=self.device)
        self.protected=torch.tensor([i for i in range(192) if i not in set(self.arm.tolist())],device=self.device)
        self._registries=[];self._options=[];seen=set()
        for ms in modules:
            for m in ms:
                tables=tuple((name,tuple(getattr(m,name).items())) for name in ('_modules','_parameters','_buffers'))
                self._registries.append((m,tables,getattr(m,'opt',None)))
                opt=getattr(m,'opt',None)
                if opt is not None and id(opt) not in seen:
                    seen.add(id(opt));self._options.append((opt,copy.deepcopy(opt)))
        self._states=tuple((value,value._version,_storage_key(value)) for s in states for value in s.values())
        self._parameters=tuple(params)
        self._lock=threading.Lock();self.poisoned=False
        self.last_counts={};self.last_failure=None

    def _unchanged(self):
        require(not self.poisoned,'Exceptional instance cannot be reused')
        for module,tables,opt in self._registries:
            require(not module.training and getattr(module,'opt',None) is opt,'Mode or option owner changed')
            for name,old in tables:
                now=getattr(module,name)
                require(tuple(now)==tuple(k for k,_ in old) and all(now[k] is v for k,v in old),'Owned model registry changed')
            require(not any(getattr(module,k) for k in ('_forward_hooks','_forward_pre_hooks','_backward_hooks')),
                    'Unexpected external model hooks')
        require(all(v._version==version and _storage_key(v)==storage for v,version,storage in self._states),
                'Parameter/buffer state changed')
        require(all(not p.requires_grad and p.grad is None for p in self._parameters),'Frozen parameter graph/gradient changed')
        require(all(_same_tree(opt,saved) for opt,saved in self._options),'Inference options changed')

    def _digest(self,budget):
        """Bounded per-tensor copy; catches .data writes not covered by versions.

This cost is part of real future owner budgets; no throughput claim is made.
Parameter contents are authenticated within a run, not against E9/E140 files.
"""
        result=[]
        for model in self.models:
            h=hashlib.sha256()
            for name,value in model.state_dict(keep_vars=True).items():
                budget()
                h.update(name.encode());h.update(str(value.dtype).encode());h.update(str(tuple(value.shape)).encode())
                h.update(value.detach().cpu().contiguous().numpy().tobytes())
            result.append(h.hexdigest())
        return result

    def run(self,features,noises,*,deadline_monotonic,cancelled=None,build_graph=False):
        require(not self.poisoned,'Exceptional instance cannot be reused')
        require(self._lock.acquire(blocking=False),'Composition is already running')
        self.last_counts={k:dict(entered=0,returned=0) for k in ('reference','native','composite')}
        self.last_failure=None
        try:
            require(build_graph is False,'Frozen composition forbids graph/training mode')
            require(isinstance(deadline_monotonic,(int,float)) and not isinstance(deadline_monotonic,bool)
                    and math.isfinite(deadline_monotonic),'Explicit finite external monotonic deadline required')
            require(cancelled is None or callable(cancelled),'Cancellation callback required')
            return self._run(features,noises,deadline_monotonic,cancelled)
        except Exception as error:
            self.last_failure=dict(type=type(error).__name__,message=str(error))
            self.poisoned=True
            raise
        finally:
            self._lock.release()

    @torch.no_grad()
    def _run(self,features,noises,deadline,cancelled):
        def budget():
            require(time.monotonic()<deadline,'External composition deadline exceeded')
            require(cancelled is None or not cancelled(),'Composition cancelled')
            self._unchanged()
        budget()
        require(len(features)==len(noises)==4,'Exactly four cold-start windows required')
        source=_copy_features(features)
        rows=[]
        for row in source:
            require(torch.is_tensor(row.get('audio_emb')) and tuple(row['audio_emb'].shape[:2])==(1,34),
                    'Aligned single-case34-frame audio required')
            require(torch.is_tensor(row.get('person_id')) and torch.is_tensor(row.get('length'))
                    and row['length'].shape==(1,) and torch.equal(row['length'],torch.full_like(row['length'],34)),
                    'Explicit speaker and full window length required')
            require(all(v.device==self.device and not v.requires_grad and torch.isfinite(v).all() for v in _tensors(row)),
                    'Finite constant features on field device required')
            rows.append(_clone_features(row))
        features_by_track=[[ _clone_features(row) for row in rows] for _ in range(3)]
        owned=[]
        for noise in noises:
            require(isinstance(noise,WindowNoise),'Explicit original initial/prefix schedule required')
            for v in (noise.initial,noise.prefix):
                require(torch.is_tensor(v) and v.shape==(1,34,192) and v.device==self.device
                        and v.dtype==torch.float32 and not v.requires_grad and torch.isfinite(v).all(),
                        'Finite constant FP32 single-case noise required')
            owned.append(WindowNoise(noise.initial.clone(),noise.prefix.clone()))
        initial_digests=self._digest(budget)
        require(initial_digests[1]==initial_digests[2],'Native/composite contents changed before run')
        names=('reference','native','composite')
        guard_counts=[dict(model_forward_calls_total=0) for _ in range(3)]
        guards=[_EvaluationGuard(model,budget,count) for model,count in zip(self.models,guard_counts)]
        def field(branch,state,prefix,mask,t,row):
            budget()
            require(sum(c['entered'] for c in self.last_counts.values())<2400,'Three-track field cap exceeded')
            watched=(state,prefix,mask,*_tensors(row))
            snapshots=[(v,v._version,v.clone()) for v in watched]
            kwargs=dict(row,add_cond=dict(row['add_cond']),y=dict(gt=prefix,outpainting_mask=mask))
            try:
                with _stable_rng(self.device):
                    ts=torch.full((1,),t,dtype=torch.float32,device=self.device)*1000.0
                    value=guards[branch](state,timesteps=ts,**kwargs)
            finally:
                self.last_counts[names[branch]]['entered']=guard_counts[branch]['model_forward_calls_total']
            require(all(v._version==ver and torch.equal(v,old) for v,ver,old in snapshots),
                    'Field mutated stage/history/audio inputs')
            require(torch.is_tensor(value) and value.shape==state.shape and value.dtype==torch.float32
                    and value.device==self.device and torch.isfinite(value).all(),'Finite full192 FP32 field required')
            budget();self.last_counts[names[branch]]['returned']+=1
            return value
        def clamp(x,prefix,mask,noise,t):return torch.where(mask,(1-t)*prefix+t*noise,x)
        def native_step(branch,x,prefix,mask,noise,t,nxt,row):
            h=nxt-t;mid=t+.5*h
            s0=clamp(x,prefix,mask,noise,t);k1=field(branch,s0,prefix,mask,t,row)
            s1=clamp(s0+.5*h*k1,prefix,mask,noise,mid);k2=field(branch,s1,prefix,mask,mid,row)
            s2=clamp(s0+.5*h*k2,prefix,mask,noise,mid);k3=field(branch,s2,prefix,mask,mid,row)
            s3=clamp(s0+h*k3,prefix,mask,noise,nxt);k4=field(branch,s3,prefix,mask,nxt,row)
            return s0+(h/6.)*(k1+2*k2+2*k3+k4),(s0,s1,s2,s3)
        stage_values=history_values=committed_values=0
        def composite_field(a,r,prefix,mask,t,row):
            nonlocal stage_values
            x=r.clone().index_copy(-1,self.arm,a)
            require(torch.equal(x.index_select(-1,self.protected),r.index_select(-1,self.protected)),
                    'Composite protected stage mismatch')
            stage_values+=34*168
            return field(2,x,prefix,mask,t,row).index_select(-1,self.arm)
        zero=torch.zeros((1,34,192),dtype=torch.float32,device=self.device)
        prefixes=[dict(gt=zero.clone(),outpainting_mask=torch.zeros_like(zero,dtype=torch.bool)) for _ in names]
        windows=[[] for _ in names];histories=[[] for _ in names];pieces=[[] for _ in names]
        times=torch.linspace(1.,0.,51,dtype=torch.float32,device=self.device)
        for window,noise in enumerate(owned):
            rp,np_,ap=prefixes
            require(torch.equal(rp['outpainting_mask'],ap['outpainting_mask'])
                    and torch.equal(rp['outpainting_mask'],np_['outpainting_mask']),'Original whole-frame masks differ')
            require(torch.equal(rp['gt'].index_select(-1,self.protected),ap['gt'].index_select(-1,self.protected)),
                    'Composite protected history mismatch')
            if window:history_values+=20*168
            for track in range(3):histories[track].append({k:v.clone() for k,v in prefixes[track].items()})
            r,n=noise.initial.clone(),noise.initial.clone()
            a=noise.initial.index_select(-1,self.arm).clone()
            mask=rp['outpainting_mask'];amask=mask.index_select(-1,self.arm)
            ha=ap['gt'].index_select(-1,self.arm);na=noise.prefix.index_select(-1,self.arm)
            for step in range(50):
                t,nxt=times[step].item(),times[step+1].item();h=nxt-t;mid=t+.5*h
                r,rs=native_step(0,r,rp['gt'],mask,noise.prefix,t,nxt,features_by_track[0][window])
                n,_=native_step(1,n,np_['gt'],mask,noise.prefix,t,nxt,features_by_track[1][window])
                a0=clamp(a,ha,amask,na,t);ka1=composite_field(a0,rs[0],ap['gt'],mask,t,features_by_track[2][window])
                a1=clamp(a0+.5*h*ka1,ha,amask,na,mid);ka2=composite_field(a1,rs[1],ap['gt'],mask,mid,features_by_track[2][window])
                a2=clamp(a0+.5*h*ka2,ha,amask,na,mid);ka3=composite_field(a2,rs[2],ap['gt'],mask,mid,features_by_track[2][window])
                a3=clamp(a0+h*ka3,ha,amask,na,nxt);ka4=composite_field(a3,rs[3],ap['gt'],mask,nxt,features_by_track[2][window])
                a=a0+(h/6.)*(ka1+2*ka2+2*ka3+ka4)
            r=torch.where(mask,rp['gt'],r);n=torch.where(mask,np_['gt'],n)
            a=torch.where(amask,ha,a);mixed=r.clone().index_copy(-1,self.arm,a)
            for track,value in enumerate((r,n,mixed)):
                require(torch.isfinite(value).all() and torch.equal(value[mask],prefixes[track]['gt'][mask]),
                        'Invalid committed own-prefix window')
                windows[track].append(value);pieces[track].append(value[:,0 if window==0 else 20:30])
            committed_values+=(30 if window==0 else 10)*168
            if window<3:
                prefixes=[make_prefix_inpaint(torch.zeros_like(value),value,20,lookahead_frames=4)
                          for value in (r,n,mixed)]
        committed=[torch.cat(v,dim=1) for v in pieces]
        require(torch.equal(committed[0].index_select(-1,self.protected),committed[2].index_select(-1,self.protected)),
                'Protected committed output changed')
        require(all(c==dict(entered=800,returned=800) for c in self.last_counts.values()),'Three complete native field sequences required')
        require(self._digest(budget)==initial_digests,'Frozen model content mutated, including possible .data writes')
        budget()
        return dict(tracks={name:dict(committed=committed[i],windows=windows[i],prefix_history=histories[i])
                            for i,name in enumerate(names)},counts=copy.deepcopy(self.last_counts),
            ownership=dict(stage_protected_values=stage_values,history_protected_values=history_values,
                           committed_protected_values=committed_values),
            receipt=dict(status='FROZEN_THREE_TRACK_OUTPUT_NOT_REAL_MODEL_OR_QUALITY_AUTHENTICATION',
                model_state_digests_before=initial_digests,model_state_digests_after=initial_digests,
                new_learned_parameters=0,new_updates=0,optimizer_instances=0,AD=0,graph_mode=False,
                independently_owned_reference=True,protected_local_values_equal=True,
                real_checkpoint_identity='NOT_TESTED',world_hand_quality='NOT_EVALUATED',
                default_inference_changed=False,automatic_retry=False,queued_actions=[]))
