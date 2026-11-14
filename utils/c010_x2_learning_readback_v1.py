"""New controlled-U partial reader; original full-pair/Adam readers reused.

The observation-only helper is a numerical reader, not an admission function.
Public stages must classify the exact x2 terminal outcome first.
"""
import math
from pathlib import Path
import numpy as np
import torch
from types import SimpleNamespace
from utils import c010_x2_learning_contract_v1 as C
from utils.c010_es_owned_process import require,file_binding
from utils.c010_split_V_optimizer_v1 import load_scheme_components,audit_scheme,finite_response_record,NAMES
from utils.c010_arm_zero_update_pipeline import _tree_hash

SCHEMES=C.SCHEMES


def audit_U_observations(p,root,worker,check):
    require(not torch.cuda.is_initialized(),'Partial observations stay on CPU')
    scheme=SCHEMES[0]
    base,adapter,expected=load_scheme_components(scheme,p['factory_handoff_binding'])
    expected['actual_parent_checkpoint_verified']=True
    require(worker['lineages'][scheme]==expected,'Unchanged completed U component lineage')
    row=next(r for r in worker['snapshots'] if r['scheme']==scheme and r['step']==32)
    require(Path(row['binding']['path']).resolve()==Path(root).resolve()/scheme/'step_032.pt' and file_binding(row['binding']['path'])==row['binding'],'Exact U terminal snapshot bytes')
    item=torch.load(row['binding']['path'],map_location='cpu',weights_only=True)
    require(item['schema']=='c010_new_V_Adam_snapshot_v1' and item['origin']==worker['origin'] and item['scheme']==scheme and type(item['step']) is int and item['step']==32 and item['lineage']==expected
        and set(item['new_parameters'])==set(NAMES) and _tree_hash(item['new_parameters'])==row['new_parameter_sha256'],'Exact U terminal parameters')
    components={scheme:(base,adapter)};endpoints={scheme:item['new_parameters']}
    b=worker['observations_binding'];require(Path(b['path']).resolve()==Path(root).resolve()/'bridge_observations_v1.npz' and file_binding(b['path'])==b,'Bound bridge observations')
    expected_keys={f'{s}_s{step}_r{r}_d{d}_{k}' for s,step in (('shared_zero',0),(SCHEMES[0],32))
        for r in range(4) for d in range(8) for k in ('hidden','mask','xt','time','prefix','pred','base','DC','AC')}
    with np.load(b['path'],allow_pickle=False) as z:
        require(set(z.files)==expected_keys,'Exact64 observation sets')
        for key in z.files:
            require(np.isfinite(z[key]).all(),'Finite original-bridge observations')
            if '_s32_' in key and key.endswith(('_hidden','_mask','_xt','_time','_prefix','_base')):
                tail=key.split('_s32_',1)[1];original='shared_zero_s0_'+tail
                require(np.array_equal(z[key],z[original]),'Frozen backbone/bridge context baseline parity')
        from utils.c010_arm_dual_executor import arm_coordinates
        arms=np.asarray(arm_coordinates());protected=np.asarray([i for i in range(192) if i not in set(arms)])
        for namespace,step in (('shared_zero',0),(SCHEMES[0],32)):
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
    return dict(status='COMPLETED_U_OBSERVATIONS_NUMERICAL_READBACK_ONLY',observation_sets=64,new_parent_fields=0,new_AD=0,new_updates=0)


def audit_U_worker(p,root,w,check):
    view=C.classify(p,w);require(view['kind']=='U_OPERATION_STOP','Only controlled incomplete U stop')
    scheme=SCHEMES[0]
    require(w['parents_verified_schemes']==[scheme] and w['optimizer_instances']==1 and set(w['lineages'])=={scheme},'No W lifecycle in controlled U stop')
    rows=w['snapshots'];traces=w['traces'];require(len(traces)==32,'Exactly32 completed U gradient traces')
    for row in rows:
        require(Path(row['binding']['path']).resolve()==Path(root).resolve()/scheme/f'step_{row["step"]:03d}.pt','Owned U snapshot sequence')
    adam=audit_scheme(rows,traces,scheme,p['design']['optimizer']['LR_fixed_for_each_scheme'][scheme],w['lineages'][scheme],check)
    require(adam['origin']==w['origin'],'Actual/synthetic U snapshot origin agrees')
    base,adapter,_=load_scheme_components(scheme,p['factory_handoff_binding'])
    for row in traces:
        check();require(Path(row['binding']['path']).resolve()==Path(root).resolve()/scheme/f'gradient_{row["step"]:03d}.npz','Owned U finite-gradient trace')
        with np.load(row['binding']['path'],allow_pickle=False) as z:
            keys={k+'_'+str(i) for k in ('raw','clipped','delta') for i in range(2)}|{k+'_'+str(i) for k in ('hidden','mask') for i in range(8)}
            require(set(z.files)==keys,'Exact U trace raw data')
            value=finite_response_record(SimpleNamespace(adapter=adapter),tuple(torch.from_numpy(z['delta_'+str(i)].copy()) for i in range(2)),
                [(z['hidden_'+str(i)],z['mask_'+str(i)]) for i in range(8)])['fixed_hidden_finite_response_RMS']
            require(abs(value-row['fixed_hidden_finite_response_RMS'])<=1e-12+1e-9*abs(value),'U finite response receipt')
    observation=audit_U_observations(p,root,w,check)
    return dict(status='SYNTHETIC_X2_U_STOP_READER_ONLY' if w['origin']=='synthetic_fixture' else 'X2_U_OPERATION_STOP_ARTIFACT_READBACK_PASS_NOT_PAIR_OR_QUALITY',
        schemes=[adam],finite_step_receipts=32,snapshots=33,observation_sets=observation['observation_sets'],new_parent_fields=0,new_AD=0,new_updates=0,quality_evaluated=False)


def audit_worker(p,root,w,check):
    view=C.classify(p,w)
    if view['kind']=='U_OPERATION_STOP':return audit_U_worker(p,root,w,check)
    from utils.c010_split_learning_ports_v1 import audit_worker as original_full_reader
    return original_full_reader(p,root,w,check)
