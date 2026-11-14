"""Original E095 full-loss graph on the SAME arm head; never a launcher.

Loads only hash-bound code/config, not weights or bank payloads. The archived
FM and nine-term loss bodies remain intact. Only RNG providers are local.
Synthetic fixtures must declare that origin; no optimizer/update API exists.
"""
import ast
from collections import OrderedDict
import copy
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import types

ROOT = Path(__file__).resolve().parents[1]
ARCH = ROOT/'logs/c010_e095_fixed_risk_20261025/attempt4'
OLD = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1'


def require(ok,message):
    if not ok: raise ValueError(message)


def _read_bound(path,sha):
    raw=Path(path).read_bytes()
    require(hashlib.sha256(raw).hexdigest()==sha,'Bound original objective source changed: '+str(path))
    return raw.decode('utf8')


def source_manifest():
    # These old protocol identities are checked against the existing completed
    # risk handoff, rather than rebinding today's code as if it were historical.
    handoff=json.loads((ROOT/'logs/c010_e095_fixed_risk_20261025/final_handoff_v1.json').read_text('utf8'))
    wanted=[ARCH/'protocol_v1.json',OLD/'protocol.json',OLD/'config.json']
    result={}
    for path in wanted:
        if path==ARCH/'protocol_v1.json':
            b=next(x for x in handoff['bindings'] if (ROOT/x['path']).resolve()==path.resolve())
            result[str(path)]=dict(path=str(path),sha256=b['sha256'])
            _read_bound(path,b['sha256'])
    p=json.loads((ARCH/'protocol_v1.json').read_text('utf8'))
    for path in wanted[1:]:
        b=next(x for x in p['input_bindings'] if Path(x['path']).resolve()==path.resolve())
        _read_bound(path,b['sha256']);result[str(path)]=dict(path=str(path),sha256=b['sha256'])
    old=json.loads((OLD/'protocol.json').read_text('utf8'))
    paths={'trainer':(ARCH/'archived_loss_source.py',old['source_hashes']['trainers/ddpm_beat_trainer.py'])}
    for name,rel in [('fm','models/flow_matching.py'),('prefix','utils/prefix_conditioning.py'),
        ('temporal','utils/temporal_training.py'),('safety','utils/training_safety.py'),
        ('rotation','datasets/rotation_converter.py'),('layout','datasets/beat_bvh_layout.py')]:
        paths[name]=(ARCH/'archived_sources'/rel,p['archived_source_sha256'][rel])
    for name,(path,sha) in paths.items():
        _read_bound(path,sha);result[name]=dict(path=str(path),sha256=sha)
    return result


def _definitions(source,namespace,*,names=None):
    tree=ast.parse(source)
    nodes=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)]
    for node in tree.body:
        if isinstance(node,ast.FunctionDef) and (names is None or node.name in names):nodes.append(node)
        elif isinstance(node,ast.Assign):
            try:ast.literal_eval(node.value)
            except (ValueError,TypeError):continue
            nodes.append(node)
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),
                 'bound_original_pure_math','exec',dont_inherit=True),namespace)
    return namespace


def _units(draws):
    import torch
    import numpy as np
    sources=source_manifest()
    text=lambda name:_read_bound(sources[name]['path'],sources[name]['sha256'])
    layout={}
    for n in ast.parse(text('layout')).body:
        if isinstance(n,ast.Assign):
            for t in n.targets:
                if isinstance(t,ast.Name) and t.id in ('CANONICAL_SPINE_NECK_141_JOINTS','SYNC_V1_141_JOINTS'):
                    layout[t.id]=ast.literal_eval(n.value)
    spec=importlib.util.spec_from_file_location('_c010_original_rotation_leaf',sources['rotation']['path'])
    rotation=importlib.util.module_from_spec(spec);spec.loader.exec_module(rotation)
    prefix=_definitions(text('prefix'),dict(torch=draws))
    temporal=_definitions(text('temporal'),dict(torch=torch,math=math,**layout))
    safety=_definitions(text('safety'),dict(torch=torch,math=math),names={'weighted_prediction_mse'})
    cls=next(n for n in ast.parse(text('trainer')).body if isinstance(n,ast.ClassDef) and n.name=='DDPMTrainer_beat')
    methods={n.name:n for n in cls.body if isinstance(n,ast.FunctionDef)};selected={'backward_G'}
    while True:
        more={n.func.attr for name in selected for n in ast.walk(methods[name]) if isinstance(n,ast.Call)
            and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name)
            and n.func.value.id=='self' and n.func.attr in methods}
        if more<=selected:break
        selected|=more
    require(len(selected)==9 and not selected&{'__init__','forward','update','train','load','save'},'Pure original nine-method closure')
    body=[methods[n] for n in sorted(selected)]
    require(not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('backward','step')
                    for node in body for n in ast.walk(node)),'No optimizer/backward-buffer lifecycle')
    namespace=dict(torch=torch,np=np,F=torch.nn.functional,math=math,OrderedDict=OrderedDict,rot_cvt=rotation)
    for helpers in (prefix,temporal,safety):
        namespace.update({k:v for k,v in helpers.items() if not k.startswith('__') and k not in ('torch','math')})
    unit=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),
        ast.ClassDef(name='OriginalLossOnly',bases=[],keywords=[],body=body,decorator_list=[])],type_ignores=[])
    exec(compile(ast.fix_missing_locations(unit),'original_loss_graph_closure','exec',dont_inherit=True),namespace)
    fm_class=next(n for n in ast.parse(text('fm')).body if isinstance(n,ast.ClassDef) and n.name=='FlowMatching')
    fm=next(n for n in fm_class.body if isinstance(n,ast.FunctionDef) and n.name=='training_losses')
    fm_ns=dict(torch=draws,F=torch.nn.functional,normalize_prefix_condition=prefix['normalize_prefix_condition'])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fm],type_ignores=[])),
                 'original_full_control_fm','exec',dont_inherit=True),fm_ns)
    cfg_key=str(OLD/'config.json')
    cfg=json.loads(_read_bound(OLD/'config.json',sources[cfg_key]['sha256']))
    return namespace['OriginalLossOnly'],fm_ns['training_losses'],prefix,cfg,sources,sorted(selected)


class LocalDraws:
    def __init__(self,seed,device):
        import torch
        require(type(seed) is int and 0<=seed<2**63,'Explicit bounded control seed')
        self.torch=torch;self.generator=torch.Generator(device=device).manual_seed(seed)
        self.gaussian_calls=self.uniform_calls=0
    def __getattr__(self,name):return getattr(self.torch,name)
    def randn_like(self,value):
        self.gaussian_calls+=1
        return self.torch.randn(value.shape,dtype=value.dtype,device=value.device,generator=self.generator)
    def rand(self,size,*,device):
        self.uniform_calls+=1
        return self.torch.rand(size,device=device,generator=self.generator)


class OriginalArmField:
    """Same hidden->64->24 head at the existing gesture output, one forward.

    This original training bridge can use GT/noisy GT history. It is NOT a
    deployment rollout and makes no claim of a separate reference trajectory.
    """
    def __init__(self,executor,*,origin):
        from utils.c010_arm_dual_executor import ArmDualTrajectoryExecutor,ArmVelocityResidual
        require(origin in ('synthetic_fixture','prospective_control'),'Explicit control origin')
        if origin=='prospective_control':require(isinstance(executor,ArmDualTrajectoryExecutor),'Original owned executor')
        require(isinstance(executor.residual,ArmVelocityResidual),'Same residual head class')
        require(sum(p.numel() for p in executor.residual.parameters())==34392,'Same34392 parameter capacity')
        self.executor,self.origin,self.calls=executor,origin,0
    def __call__(self,state,timesteps,**features):
        import torch
        from utils.c010_arm_dual_executor import _stable_rng
        from utils.rollout_stage0 import _EvaluationGuard
        e=self.executor
        require(not state.requires_grad and state.dtype==torch.float32 and state.shape==(1,34,192),'Constant FP32 bridge state')
        require(e._field_lock.acquire(blocking=False),'Concurrent field use forbidden')
        hook=None;count=[0];observed=dict(model_forward_calls_total=0)
        try:
            e._unchanged_parents()
            def add(module,args,out):
                count[0]+=1
                delta=e.residual(args[0])
                require(delta.shape==(*out.shape[:-1],24),'Original head hidden shape')
                return out.index_add(-1,e.arm,delta)
            require(not e.candidate.encoder_ges.out._forward_hooks,'No preexisting gesture output hooks')
            hook=e.candidate.encoder_ges.out.register_forward_hook(add)
            with _stable_rng(e.device):
                value=_EvaluationGuard(e.candidate,None,observed)(state,timesteps,**features)
            require(count[0]==1 and value.shape==state.shape and value.dtype==torch.float32
                    and torch.isfinite(value).all(),'One finite complete control field')
            e._unchanged_parents()
            return value
        finally:
            self.calls+=observed['model_forward_calls_total']
            if hook is not None:hook.remove()
            e._field_lock.release()


@dataclass
class OriginalControlGraph:
    field: object
    scalar: object
    terms: dict
    logs: dict
    snapshot: tuple
    deadline: float
    cancelled: object
    receipt: dict
    consumed: bool=False


def build_control_graph(field,features,motion,semantic,statistics,*,seed,deadline,cancelled=None):
    import torch
    from utils.c010_conditional_endpoint_pair import _head_snapshot,_guard
    require(isinstance(field,OriginalArmField),'Explicit original arm field')
    require(type(deadline) in (int,float) and math.isfinite(deadline),'Explicit finite deadline')
    e=field.executor;snapshot=_head_snapshot(e);_guard(e,snapshot,deadline,cancelled)
    require(torch.is_tensor(motion) and motion.shape==(1,34,192) and motion.dtype==torch.float32
            and not motion.requires_grad and torch.isfinite(motion).all(),'Constant original34-frame training label')
    require(torch.is_tensor(semantic) and semantic.shape==(1,34) and semantic.dtype==torch.float32
            and not semantic.requires_grad and torch.isfinite(semantic).all() and (semantic>=0).all(),
            'Original semantic weights required; no zero-fill fallback')
    require(set(statistics)=={'aa_mean','aa_std','face_mean','face_std'},'All original normalization fields required')
    stats={}
    for name,size in (('aa_mean',141),('aa_std',141),('face_mean',51),('face_std',51)):
        value=torch.as_tensor(statistics[name],device=motion.device,dtype=torch.float32)
        require(value.shape==(size,) and not value.requires_grad and torch.isfinite(value).all(),'Constant finite '+name)
        require('std' not in name or (value>0).all(),'Positive effective std required')
        stats[name]=value.detach().clone()
    require((stats['aa_std']>=.01).all(),'Already effective original AA floor required, no silent refloor')
    require(set(features)=={'audio_emb','person_id','length','add_cond','pe_type'} and features['pe_type']=='pe_sinu'
            and set(features['add_cond'])=={'pretrain_aud_feat'},'Exact condition-only original features')
    require(motion.device==e.device and semantic.device==e.device,'One original graph device')
    for name,shape,dtype in (('audio_emb',(1,34,128),torch.float32),('person_id',(1,30),torch.float32),
                            ('length',(1,),torch.int64)):
        v=features[name]
        require(torch.is_tensor(v) and v.shape==shape and v.dtype==dtype and v.device==e.device
                and not v.requires_grad and torch.isfinite(v).all(),'Constant original condition '+name)
    hubert=features['add_cond']['pretrain_aud_feat']
    require(torch.is_tensor(hubert) and hubert.shape==(1,34,1024) and hubert.dtype==torch.float32
            and hubert.device==e.device and not hubert.requires_grad and torch.isfinite(hubert).all(),
            'Constant original HuBERT condition')
    require(torch.all(features['length']==34),'Full original window length')
    from utils.rollout_stage0 import _copy_features
    features=_copy_features((features,))[0]
    motion=motion.detach().clone();semantic=semantic.detach().clone()
    draws=LocalDraws(seed,e.device)
    Loss,fm,prefix,cfg,sources,methods=_units(draws)
    require(cfg['classifier_free'] is False and cfg['diversity_loss_weight']==0 and cfg['rot_6d'] is False,
            'Original E095 joint-FM domain')
    _guard(e,snapshot,deadline,cancelled)
    require(e._run_lock.acquire(blocking=False),'Concurrent rollout/control graph build forbidden')
    before=field.calls
    try:
        with torch.enable_grad():
            condition=prefix['make_training_prefix_condition'](motion,prefix_frames=cfg['fm_prefix_frames'],
                unconditional_probability=cfg['fm_prefix_unconditional_prob'],context_noise_std=cfg['fm_prefix_context_noise_std'])
            condition=prefix['normalize_prefix_condition'](motion,condition)
            model_kwargs=dict(features,add_cond=dict(features['add_cond']),y=condition)
            result=fm(types.SimpleNamespace(prefix_condition=True),field,motion,None,model_kwargs)
            obj=Loss();obj.opt=types.SimpleNamespace(**cfg);obj.epoch=9
            obj.mse_criterion=torch.nn.MSELoss(reduction='none')
            for name,key in (('real_noise','target'),('fake_noise','pred'),('real_x0','target_x0'),('fake_x0','pred_x0'),
                             ('real_vel','target_vel'),('fake_vel','pred_vel'),('real_acc','target_acc'),('fake_acc','pred_acc')):
                setattr(obj,name,result[key])  # keep live prediction graph; do NOT reuse detached risk copies
            obj.in_sem=semantic;obj.src_mask=torch.ones(motion.shape[:2],device=e.device)
            obj.fm_prefix_condition=condition
            obj.axis_angle_mean=stats['aa_mean'];obj.axis_angle_std=stats['aa_std']
            obj.face_mean=stats['face_mean'];obj.face_std=stats['face_std']
            logs=obj.backward_G()  # historical name: pure loss construction only
            scalar=obj.final_loss
        require(scalar.requires_grad and scalar.dtype==torch.float32 and torch.isfinite(scalar),'Live finite original total')
        require(field.calls-before==1,'Exactly one original training field, no RK4 or fake padding')
        require(draws.gaussian_calls==draws.uniform_calls==2,'Original prefix/noise/time draw roles')
        _guard(e,snapshot,deadline,cancelled)
        return OriginalControlGraph(field,scalar,dict(obj.loss_terms),dict(logs),snapshot,deadline,cancelled,
            dict(status='ORIGINAL_FULL_LOSS_GRAPH_NOT_TRAINING_ADMISSION',origin=field.origin,
                 source_methods=methods,source_bindings=sources,field_calls=1,optimizer_updates=0,
                 loss_components=len(obj.loss_terms),local_seed=seed,known_prefix_frames=int(condition['outpainting_mask'][0,:,0].sum()),
                 own_history_rollout=False,reference_trajectory_not_used_in_original_training=True,
                 labels_used_for_original_bridge=True,configuration_and_weights_unchanged=True))
    finally:e._run_lock.release()


def control_head_gradients(graphs):
    """One averaged VJP across explicit same-source window/draw graphs, no .grad writes."""
    import torch
    from utils.c010_conditional_endpoint_pair import _guard
    require(type(graphs) is tuple and graphs and len({id(g) for g in graphs})==len(graphs),'Distinct explicit graph tuple')
    require(all(isinstance(g,OriginalControlGraph) and not g.consumed for g in graphs),'Unused control graphs')
    e=graphs[0].field.executor
    require(all(g.field.executor is e and g.field.origin==graphs[0].field.origin for g in graphs),'One shared owned head/origin')
    for g in graphs:g.consumed=True
    for g in graphs:_guard(e,g.snapshot,g.deadline,g.cancelled)
    params=tuple(p for p,_,_ in graphs[0].snapshot)
    with torch.enable_grad():
        value=torch.stack(tuple(g.scalar for g in graphs)).mean()
        grads=torch.autograd.grad(value,params,allow_unused=False)
    require(all(torch.isfinite(g).all() for g in grads),'Finite original-to-head gradient required')
    for g in graphs:_guard(e,g.snapshot,g.deadline,g.cancelled)
    return dict(gradients=tuple(g.detach() for g in grads),gradient_L2=float(torch.sqrt(sum(g.double().square().sum() for g in grads))),
        origin=graphs[0].field.origin,graphs=len(graphs),field_calls=len(graphs),vjp_calls=1,optimizer_updates=0)
