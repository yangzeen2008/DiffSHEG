"""Independent CPU absolute33..544 Adam and endpoint-observation readback."""
import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from utils import c010_W32_owned_contract_v2 as C
from utils.c010_W32_Adam_restore_v1 import validate_bundle,NAMES,SHAPES
from utils.c010_split_V_optimizer_v1 import load_scheme_components,finite_response_record
from utils.c010_arm_zero_update_pipeline import _tree_hash
from utils.c010_es_owned_process import file_binding,require


def read_snapshot(p,row,absolute,origin,root):
    C.CORE.snapshot_identity(row,absolute,origin)
    path=Path(root)/C.W/f'absolute_{absolute:06d}.pt';require(Path(row['binding']['path']).resolve()==path.resolve() and file_binding(path)==row['binding'],'Unique owned snapshot path/bytes')
    b=torch.load(path,map_location='cpu',weights_only=True)
    require(b['schema']=='c010_W32_extension_Adam_snapshot_v1' and b['origin']==origin and b['scheme']==C.W and b['absolute_step']==absolute
        and b['relative_step']==absolute-32 and b['source_endpoint_binding']==row['source_endpoint_binding']==p['source_endpoint']['binding']
        and b['lineage']==p['source_lineage'] and set(b['new_parameters'])==set(NAMES) and _tree_hash(b['new_parameters'])==row['new_parameter_sha256'],'Exact step-aware snapshot contents')
    opt=b['optimizer'];g=opt['param_groups'];require(len(g)==1 and g[0]['params']==[0,1] and g[0]['lr']==p['design']['learning_rate'] and tuple(g[0]['betas'])==(.9,.999)
        and g[0]['eps']==1e-8 and g[0]['weight_decay']==0 and g[0]['foreach'] is False and g[0]['amsgrad'] is g[0]['maximize'] is False and set(opt['state'])=={0,1},'Unchanged continued Adam config')
    for i,(name,shape) in enumerate(zip(NAMES,SHAPES)):
        q=b['new_parameters'][name];s=opt['state'][i]
        require(q.device.type=='cpu' and q.dtype==torch.float32 and tuple(q.shape)==shape and torch.isfinite(q).all()
            and set(s)=={'step','exp_avg','exp_avg_sq'} and float(s['step'])==absolute,'Absolute Adam counter and finite parameter')
        for key in ('exp_avg','exp_avg_sq'):
            x=s[key];require(x.device.type=='cpu' and x.dtype==q.dtype and x.shape==q.shape and torch.isfinite(x).all(),'Finite own moments')
        require(torch.all(s['exp_avg_sq']>=0),'Nonnegative second moments')
    return b


def audit_snapshots(p,root,worker,check,*,origin):
    require(worker['origin']==origin and len(worker['snapshots'])==513 and len(worker['traces'])==512,'Exact full sequence, no historical snapshots counted as new')
    require([r['absolute_step'] for r in worker['traces']]==list(range(33,545)),'Every continued gradient trace')
    source=p['source_endpoint']['binding'];require(file_binding(source['path'])==source,'Original source immutable')
    old=torch.load(source['path'],map_location='cpu',weights_only=True)
    proof=validate_bundle(old,lineage=p['source_lineage'],rate=p['design']['learning_rate'],origin=origin,parameter_sha=p['source_endpoint']['new_parameter_sha256'])
    previous=None;initial=None;maximum=0.;steps=0
    def compare(actual,expected,label):
        nonlocal maximum
        relative=float(np.linalg.norm(actual-expected)/max(np.linalg.norm(expected),1e-30));maximum=max(maximum,relative)
        require(np.isfinite(actual).all() and relative<=math.sqrt(np.finfo(np.float32).eps),label)
    for absolute,row in enumerate(worker['snapshots'],32):
        check();value=read_snapshot(p,row,absolute,origin,root)
        if absolute==32:
            require(_tree_hash(value['new_parameters'])==proof['parameter_sha256'] and _tree_hash(value['optimizer'])==proof['optimizer_sha256'],'Initial snapshot exactly equals own source parameters AND Adam moments')
            initial=value
        else:
            t=worker['traces'][absolute-33];path=Path(root)/C.W/f'gradient_absolute_{absolute:06d}.npz'
            require(t['relative_step']==absolute-32 and t['scheme']==C.W and Path(t['binding']['path']).resolve()==path.resolve() and file_binding(path)==t['binding'],'Exact new gradient identity/path/bytes')
            with np.load(path,allow_pickle=False) as z:
                require(set(z.files)=={k+'_'+str(i) for k in ('raw','clipped','delta') for i in (0,1)}|{k+'_'+str(i) for k in ('hidden','mask') for i in range(8)},'Complete raw/clipped/delta/observed-hidden trace')
                raw=[z['raw_'+str(i)].astype(np.float64) for i in (0,1)];norm=math.sqrt(math.fsum(float(np.sum(g*g)) for g in raw));scale=min(1.,.5/(norm+1e-6))
                require(math.isfinite(t['raw_gradient_L2']) and math.isfinite(t['clip_scale']) and abs(t['raw_gradient_L2']-norm)<=math.sqrt(np.finfo(np.float32).eps)*max(norm,1.)
                    and abs(t['clip_scale']-scale)<=math.sqrt(np.finfo(np.float32).eps),'Gradient norm and clipping receipt agree')
                for i,(name,shape) in enumerate(zip(NAMES,SHAPES)):
                    require(raw[i].shape==shape and z['raw_'+str(i)].dtype==z['clipped_'+str(i)].dtype==z['delta_'+str(i)].dtype==np.float32,'Finite trace block shapes/dtypes')
                    clipped=z['clipped_'+str(i)].astype(np.float64);compare(clipped,raw[i]*scale,'Independent clipping')
                    prior=previous['optimizer']['state'][i];m=.9*prior['exp_avg'].numpy().astype(np.float64)+.1*clipped;v=.999*prior['exp_avg_sq'].numpy().astype(np.float64)+.001*clipped**2
                    current=value['optimizer']['state'][i];compare(current['exp_avg'].numpy(),m,'Continued first moment');compare(current['exp_avg_sq'].numpy(),v,'Continued second moment')
                    expected=previous['new_parameters'][name].numpy().astype(np.float64)-p['design']['learning_rate']*(m/(1-.9**absolute))/(np.sqrt(v/(1-.999**absolute))+1e-8)
                    compare(value['new_parameters'][name].numpy(),expected,'Absolute-step bias correction, never relative-step restart')
                    require(np.array_equal(z['delta_'+str(i)],(value['new_parameters'][name]-previous['new_parameters'][name]).numpy()),'Actual recorded finite parameter difference')
            steps+=1
        previous=value
    require(file_binding(source['path'])==source,'Original checkpoint not overwritten')
    return dict(snapshots=513,independent_Adam_steps=steps,maximum_relative_L2_error=maximum),initial,previous


def audit_numerical_traces_and_observations(p,root,w,initial,final,check,*,origin):
    base,adapter,lineage=load_scheme_components(C.W,p['factory_handoff_binding']);lineage['actual_parent_checkpoint_verified']=True
    if origin=='prospective_learning':require(lineage==p['source_lineage'],'Exact frozen numerical reader features/geometry')
    for t in w['traces']:
        check()
        with np.load(t['binding']['path'],allow_pickle=False) as z:
            actual=finite_response_record(SimpleNamespace(adapter=adapter),tuple(torch.from_numpy(z['delta_'+str(i)].copy()) for i in (0,1)),[(z['hidden_'+str(i)],z['mask_'+str(i)]) for i in range(8)])['fixed_hidden_finite_response_RMS']
            require(abs(actual-t['fixed_hidden_finite_response_RMS'])<=1e-12+1e-9*abs(actual),'Finite step response receipt unchanged')
    b=w['observations_binding'];require(Path(b['path']).resolve()==Path(root).resolve()/'bridge_observations_v2.npz' and file_binding(b['path'])==b,'Owned endpoint observations')
    keys={f'Wcont_a{a}_r{s}_d{d}_{k}' for a in (32,544) for s in range(4) for d in range(8) for k in ('hidden','mask','xt','time','prefix','pred','base','DC','AC')}
    weight=adapter.feature_weight.numpy().astype(np.float64);bias=adapter.feature_bias.numpy().astype(np.float64);last=base.layers[2].weight.numpy().astype(np.float64);lastbias=base.layers[2].bias.numpy().astype(np.float64)
    roots=[adapter.DC_root.numpy().astype(np.float64),adapter.AC_root.numpy().astype(np.float64)];arms=list(__import__('utils.c010_arm_dual_executor',fromlist=['arm_coordinates']).arm_coordinates());protected=[i for i in range(192) if i not in arms]
    old=None
    if origin=='prospective_learning':
        oldroot=Path(p['source_protocol_binding']['path']).parent/'actual_run';oldb=C.read(oldroot/'worker_result_v1.json')['observations_binding'];require(file_binding(oldb['path'])==oldb,'Original W32 observation bytes');old=np.load(oldb['path'],allow_pickle=False)
    try:
        with np.load(b['path'],allow_pickle=False) as z:
            require(set(z.files)==keys,'Exact64 observed endpoint sets')
            for source in range(4):
                for draw in range(8):
                    check();start=f'Wcont_a32_r{source}_d{draw}';end=f'Wcont_a544_r{source}_d{draw}'
                    for absolute,bundle in ((32,initial),(544,final)):
                        key=f'Wcont_a{absolute}_r{source}_d{draw}';h=z[key+'_hidden'];mask=z[key+'_mask'];n=int(mask[0,:,0].sum())
                        require(h.shape==(1,34,512) and h.dtype==np.float32 and mask.shape==(1,34,192) and mask.dtype==bool and n in (0,20)
                            and np.array_equal(mask,np.broadcast_to((np.arange(34)<n)[None,:,None],mask.shape)),'Observed hidden and full-frame free mask')
                        pre=h.astype(np.float64)@weight.T+bias;a=pre/(1+np.exp(-pre));mean=a[:,n:].mean(1,keepdims=True);free=(np.arange(34)>=n)[None,:,None]
                        fd=np.concatenate((np.broadcast_to(mean,a.shape),np.ones((1,34,1))),-1)*free;fa=(a-mean)*free
                        expected=(a@last.T+lastbias,fd@(bundle['new_parameters']['V_DC'].numpy().astype(np.float64)@roots[0]).T,fa@(bundle['new_parameters']['V_AC'].numpy().astype(np.float64)@roots[1]).T)
                        for suffix,value in zip(('base','DC','AC'),expected):
                            actual=z[key+'_'+suffix];require(actual.dtype==np.float32 and actual.shape==(1,34,24) and np.isfinite(actual).all()
                                and np.linalg.norm(actual-value)<=math.sqrt(np.finfo(np.float32).eps)*max(np.linalg.norm(value),1e-30),'Independent nonzero restored/final residual formula')
                        for suffix in ('xt','time','prefix','pred'):require(np.isfinite(z[key+'_'+suffix]).all(),'Finite full observation')
                        if old is not None and absolute==32:
                            for suffix in ('hidden','mask','xt','time','prefix','pred','base','DC','AC'):require(np.array_equal(z[key+'_'+suffix],old[f'{C.W}_s32_r{source}_d{draw}_'+suffix]),'Initial observation exactly replays original actual W32')
                    for suffix in ('hidden','mask','xt','time','prefix','base'):require(np.array_equal(z[start+'_'+suffix],z[end+'_'+suffix]),'Frozen bridge context at32/544')
                    before=z[start+'_pred'];after=z[end+'_pred'];require(before.shape==after.shape==(1,34,192) and before.dtype==after.dtype==np.float32 and np.array_equal(before[...,protected],after[...,protected]),'Protected output remains exact')
                    correction=sum(z[end+'_'+k].astype(np.float64)-z[start+'_'+k].astype(np.float64) for k in ('DC','AC'))
                    change=after[...,arms].astype(np.float64)-before[...,arms].astype(np.float64)
                    envelope=16*np.finfo(np.float32).eps*(np.abs(before[...,arms])+np.abs(z[start+'_base'])+np.abs(z[start+'_DC'])+np.abs(z[start+'_AC'])+np.abs(z[end+'_DC'])+np.abs(z[end+'_AC'])+np.finfo(np.float32).tiny)
                    require(np.all(np.abs(change-correction)<=envelope),'Increment is final-minus-restored residual, not final-minus-zero')
    finally:
        if old is not None:old.close()
    return dict(finite_step_receipts=512,observation_sets=64)


def audit_worker(p,root,w,check,*,origin='prospective_learning'):
    require(w['origin']==origin and not torch.cuda.is_initialized(),'Expected worker origin, CPU readback only')
    view=C.CORE.classify(p,w);snapshot,initial,final=audit_snapshots(p,root,w,check,origin=origin)
    require(w['restore_receipt']['optimizer_sha256']==_tree_hash(initial['optimizer']),'Restore receipt agrees with exact initial moments')
    numerical=audit_numerical_traces_and_observations(p,root,w,initial,final,check,origin=origin)
    require(not torch.cuda.is_initialized(),'No CUDA during independent reader')
    return dict(status='SYNTHETIC_CONTINUATION_READER_ONLY' if origin=='synthetic_fixture' else 'W32_CONTINUATION_FULL_CPU_READBACK_PASS_NOT_QUALITY',origin=origin,
        **snapshot,**numerical,operation_passed=view['operation_passed'],new_parent_fields=0,new_AD=0,new_updates=0,quality_evaluated=False)
