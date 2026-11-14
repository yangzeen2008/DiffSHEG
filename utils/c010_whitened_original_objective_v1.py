"""Bound original nine-term bridge for the separate3096 V coordinates.

Reuses archived pure loss/FM math and OriginalArmField, without weakening old
34392-head guards. No dataset/parent loader, optimizer, step or real launcher.
The original training bridge uses GT/noisy GT context, not own-history RK4.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import types

import torch

from utils.c010_es_owned_process import require
from utils.c010_original_objective_control import LocalDraws,OriginalArmField,_units
from utils.c010_whitened_arm_executor_v2 import WhitenedArmExecutor
from utils.rollout_stage0 import _copy_features

TERMS=frozenset(('loss_model_pred','loss_vel_rec','loss_temporal_tail','loss_acc_rec',
    'loss_jerk_rec','loss_expression_vel','loss_expression_acc','loss_expression_jerk','loss_x0_rec'))
MAX_GRAPHS=8
CLIP_NORM=.5
CLIP_EPS=1e-6


def _arguments(executor,features,motion,semantic,statistics):
    device=executor._engine.device
    def constant(v,shape,dtype,name):
        require(torch.is_tensor(v) and v.shape==shape and v.dtype==dtype and v.device==device
                and not v.requires_grad and torch.isfinite(v).all(),'Constant original '+name)
    constant(motion,(1,34,192),torch.float32,'motion')
    constant(semantic,(1,34),torch.float32,'semantic; no fallback')
    require((semantic>=0).all(),'Nonnegative original semantic')
    require(type(statistics) is dict and set(statistics)=={'aa_mean','aa_std','face_mean','face_std'},'Complete original statistics')
    stats={}
    for name,size in (('aa_mean',141),('aa_std',141),('face_mean',51),('face_std',51)):
        value=torch.as_tensor(statistics[name],dtype=torch.float32,device=device)
        constant(value,(size,),torch.float32,name)
        require('std' not in name or (value>0).all(),'Positive effective std')
        stats[name]=value.detach().clone()
    require((stats['aa_std']>=.01).all(),'No silent effective-AA refloor')
    require(type(features) is dict and set(features)=={'audio_emb','person_id','length','add_cond','pe_type'}
            and features['pe_type']=='pe_sinu' and type(features['add_cond']) is dict
            and set(features['add_cond'])=={'pretrain_aud_feat'},'Exact original condition keys')
    for name,shape,dtype in (('audio_emb',(1,34,128),torch.float32),('person_id',(1,30),torch.float32),('length',(1,),torch.int64)):
        constant(features[name],shape,dtype,name)
    constant(features['add_cond']['pretrain_aud_feat'],(1,34,1024),torch.float32,'HuBERT')
    require(torch.all(features['length']==34),'Complete34-frame original window')
    return _copy_features((features,))[0],motion.detach().clone(),semantic.detach().clone(),stats


@dataclass(eq=False)
class WhitenedOriginalGraph:
    owner:object
    scalar:object
    terms:dict
    logs:dict
    prediction:object
    known_mask:object
    receipt:dict
    consumed:bool=False


class _OriginalSession:
    def __init__(self,executor,component):
        self.executor,self.component=executor,component
        self.field=OriginalArmField(executor._engine,
            origin='synthetic_fixture' if executor.origin=='synthetic_fixture' else 'prospective_control')
        self.graphs=[];self.used=False;self.poisoned=False
        self.field_attempts=0;self.VJP_attempts=0;self.VJP_completed=0

    def check(self):
        self.component.check()
        require(not self.poisoned,'Original connector session failed')

    def build(self,features,motion,semantic,statistics,*,seed):
        self.check()
        require(not self.used and len(self.graphs)<MAX_GRAPHS,'At most eight original graphs before one VJP')
        features,motion,semantic,stats=_arguments(self.executor,features,motion,semantic,statistics)
        e=self.executor._engine
        draws=LocalDraws(seed,e.device)
        Loss,fm,prefix,cfg,sources,methods=_units(draws)
        require(cfg['classifier_free'] is False and cfg['diversity_loss_weight']==0 and cfg['rot_6d'] is False
                and cfg['fm_prefix_frames']==20,'Original E095 joint-FM domain')
        self.check()
        require(e._run_lock.acquire(blocking=False),'No concurrent rollout/original graph')
        before=self.field.calls;injections=self.component.adapter_calls
        try:
            with torch.enable_grad():
                condition=prefix['make_training_prefix_condition'](motion,prefix_frames=cfg['fm_prefix_frames'],
                    unconditional_probability=cfg['fm_prefix_unconditional_prob'],context_noise_std=cfg['fm_prefix_context_noise_std'])
                condition=prefix['normalize_prefix_condition'](motion,condition)
                self.field_attempts+=1
                result=fm(types.SimpleNamespace(prefix_condition=True),self.field,motion,None,
                    dict(features,add_cond=dict(features['add_cond']),y=condition))
                obj=Loss();obj.opt=types.SimpleNamespace(**cfg);obj.epoch=9
                obj.mse_criterion=torch.nn.MSELoss(reduction='none')
                for name,key in (('real_noise','target'),('fake_noise','pred'),('real_x0','target_x0'),('fake_x0','pred_x0'),
                    ('real_vel','target_vel'),('fake_vel','pred_vel'),('real_acc','target_acc'),('fake_acc','pred_acc')):
                    setattr(obj,name,result[key])
                obj.in_sem=semantic;obj.src_mask=torch.ones(motion.shape[:2],device=e.device)
                obj.fm_prefix_condition=condition
                obj.axis_angle_mean=stats['aa_mean'];obj.axis_angle_std=stats['aa_std']
                obj.face_mean=stats['face_mean'];obj.face_std=stats['face_std']
                logs=obj.backward_G()  # historical name; pure loss construction
                scalar=obj.final_loss
            require(scalar.requires_grad and scalar.dtype==torch.float32 and torch.isfinite(scalar),'Live finite original total')
            require(set(obj.loss_terms)==TERMS and set(logs)==TERMS|{'final_loss'},'All original nine terms retained')
            require(self.field.calls-before==1 and self.component.adapter_calls-injections==1,'One actual field and one new adapter injection')
            require(draws.gaussian_calls==draws.uniform_calls==2,'Original private RNG draw roles')
            self.check()
            graph=WhitenedOriginalGraph(self,scalar,dict(obj.loss_terms),dict(logs),result['pred'],
                condition['outpainting_mask'].detach().clone(),
                dict(status='WHITENED_ORIGINAL_GRAPH_NOT_TRAINING_OR_QUALITY_ADMISSION',origin=self.executor.origin,
                    source_methods=methods,source_bindings=sources,field_calls=1,new_trainable_parameters=3096,
                    frozen_C32_base=True,local_seed=seed,known_prefix_frames=int(condition['outpainting_mask'][0,:,0].sum()),
                    labels_used_for_original_bridge=True,own_history_rollout=False,reference_trajectory_used=False,
                    optimizer_updates=0,actual_parent_checkpoint_verified=False))
            self.graphs.append(graph)
            return graph
        except BaseException:
            self.poisoned=True
            raise
        finally:e._run_lock.release()

    def gradients(self,graphs):
        """Average every graph in this session once; detached V gradients only."""
        self.check()
        require(type(graphs) is tuple and graphs and len(graphs)==len(self.graphs)
                and all(a is b for a,b in zip(graphs,self.graphs)),'Exact ordered complete session graph tuple')
        require(not self.used and all(g.owner is self and not g.consumed for g in graphs),'One VJP for unconsumed own graphs')
        self.used=True
        for g in graphs:g.consumed=True
        self.VJP_attempts+=1
        try:
            params=self.executor.adapter_parameters()
            with torch.enable_grad():
                scalar=torch.stack(tuple(g.scalar for g in graphs)).mean()
                gradients=torch.autograd.grad(scalar,params,allow_unused=False)
            self.VJP_completed+=1
            require(all(torch.isfinite(g).all() for g in gradients),'Finite new V gradients')
            self.check()
            raw=tuple(g.detach().clone() for g in gradients)
            # Identical FP32 L2 clipping convention, expressed functionally.
            # No .grad buffers or optimizer state are written.
            norm=torch.linalg.vector_norm(torch.stack(tuple(torch.linalg.vector_norm(g,2) for g in raw)),2)
            scale=torch.clamp(CLIP_NORM/(norm+CLIP_EPS),max=1.)
            clipped=tuple(g*scale for g in raw)
            require(torch.isfinite(norm) and all(torch.isfinite(g).all() for g in clipped),'Finite joint clipping payload')
            return dict(gradients=raw,clipped_gradients=clipped,gradient_L2=float(norm),clip_scale=float(scale),
                origin=self.executor.origin,graphs=len(graphs),field_calls=self.field.calls,vjp_calls=1,
                parameters=3096,clip_norm=CLIP_NORM,clip_epsilon=CLIP_EPS,clip_in='joint V coordinates',
                optimizer_instances=0,optimizer_updates=0,quality_evaluated=False,
                actual_parent_checkpoint_verified=False)
        except BaseException:
            self.poisoned=True
            raise


@contextmanager
def original_objective_session(executor,*,deadline_monotonic,cancelled=None):
    require(type(executor) is WhitenedArmExecutor,'Independent v2 executor required')
    with executor.graph_session(deadline_monotonic=deadline_monotonic,cancelled=cancelled) as component:
        session=_OriginalSession(executor,component)
        try:
            yield session
            session.check()
        finally:
            # Preserve caller diagnostic graphs/receipts; invalidate consumption
            # through the closed component session and release our own references.
            session.graphs.clear()
