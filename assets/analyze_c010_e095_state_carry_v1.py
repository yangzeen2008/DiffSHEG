"""Algebraic state carry versus saved field response, without model queries."""
import hashlib
import json
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'logs/c010_e095_own_path_20261102'
OLD=ROOT/'logs/c010_e095_world_corners_CPU_20261102'
WORLD=ROOT/'logs/c010_e095_world_path_CPU_20261102'
OUT=ROOT/'logs/c010_e095_state_carry_CPU_20261102'
MODELS=('control','low_lr')
VARIANTS=('carry_only','response_only')
HANDS=('LeftHand','RightHand')
SPANS=((0,0,10),(0,10,20),(0,20,30),(1,20,30),(2,20,30),(3,20,30))
FIELDS=('pair_energy_cm2','diagonal_energy_cm2','cross_energy_cm2','amplitude_absolute_GT_error_cm','position_MSE_cm2')


def read(p):return json.loads(Path(p).read_text('utf8'))


def binding(p):
    p=Path(p)
    return dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def write(name,v):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    assert not OUT.exists(),'Exclusive saved-state readout'
    OUT.mkdir();started=time.monotonic()
    protocol=read(SOURCE/'protocol_v1.json')
    paths=[Path(__file__),SOURCE/'protocol_v1.json',SOURCE/'worker_result_v1.json',
           OLD/'world_corner_arrays_v1.npz',OLD/'all240_world_corner_summaries_v1.json',
           OLD/'independent_readback_v1.json',OLD/'final_handoff_v1.json',WORLD/'geometry_definition_v1.json',
           Path(protocol['trace']['path'])]
    paths += [Path(x['output']['path']) for x in protocol['old_fields'] if x['model'] in MODELS]
    paths += [SOURCE/(m+'_own_trace_v1.npz') for m in MODELS]
    write('plan_v1.json',dict(status='FROZEN_BEFORE_ALGEBRAIC_CARRY_RESPONSE_READOUT',inputs=[binding(p) for p in paths],
        case=dict(clip='1_wayne_0_111_111',seed=1234,windows=[966,967,968,969]),
        primary=dict(model='low_lr',hand='RightHand',global_span='40:50',bin='steps_41_50',previously_exposed=True),
        scope='Two E14 models, six native free10-frame spans, both hands, all50x4 stages; reuse old RR/CR world values',
        question='Does late free-state contrast reflect direct carried state displacement or saved field-response amplification/compensation?',
        definitions=dict(RR='X_R-t*F_RR',CR='X_C-t*F_CR',carry_only='X_C-t*F_RR',response_only='X_R-t*F_CR',
            raw='CR-RR=(X_C-X_R)-t*(F_CR-F_RR), apart from FP32 arithmetic rounding',
            scalar='S=Q_CR-Q_RR=A+B+J; A=Q_carry-Q_RR; B=Q_response-Q_RR; J=Q_CR-Q_carry-Q_response+Q_RR',
            response_on_carried_state='Q_CR-Q_carry=B+J; this is a finite diagnostic contrast, not a causal share'),
        arithmetic='Same original FP32 multiply/subtract for all pseudo-predictions, then FP64 physical FK',
        aggregation='Original positive RK4 quadrature; all stages, five fixed10-step bins and four old time bins',
        limits=['Algebraic pseudo-predictions use fields evaluated at different states; not new mixed-input model queries',
                'No counterfactual rollout or deployable motion; no raw state replacement or candidate projection',
                'S was a clean-prediction contrast, not the field response alone',
                'At t=0 response vanishes by identity; stage4 state is not final RK4 weighted endpoint',
                'No internal input-channel attribution, quality admission, training-sufficiency or unique cause inference'],
        dedup=['Known-expression suppression changed only known extra expression condition at a different x0 checkpoint',
               'E32 state/history kept168 coordinates equal to E9; current E14 varies full192',
               'Old output interpolation and parent-field integrals are not this fixed-model clean-prediction carry contrast'],
        bounds=dict(CPU_seconds=180,RSS_bytes=1536<<20,output_bytes=16<<20),
        new_model_calls=0,new_sampling=0,parameter_updates=0,new_metric_producer_calls=0,label_payload_reads=0,queued_actions=[]))
    import numpy as np
    import psutil
    from scipy.spatial.transform import Rotation
    assert read(OLD/'independent_readback_v1.json')['status'].startswith('PASS_')
    geometry=read(WORLD/'geometry_definition_v1.json');source=geometry['source'];paths=geometry['hand_paths']
    mean,std=np.asarray(geometry['mean']),np.asarray(geometry['std']);C=np.asarray(geometry['basis'])
    joint={n:i for i,n in enumerate(source['joint_nodes'])}
    needed=sorted({0}|set(paths[0])|set(paths[1]));selected=[n for n in needed if n in joint]
    with np.load(protocol['trace']['path'],allow_pickle=False) as z:
        reference=z['reference_full_state'];times=z['model_times'][0];known=z['history_mask']
    with np.load(OLD/'world_corner_arrays_v1.npz',allow_pickle=False) as z:
        oldmetrics=z['metrics'];target=z['target_positions'];weights=z['weights']
        assert np.array_equal(times,z['times'])
    for w,a,b in SPANS:assert not known[w,a:b].any()
    def fk(pred):
        aa=(pred[...,:141].astype(np.float64)*std+mean).reshape(-1,47,3)
        rot=Rotation.from_rotvec(aa[:,[joint[n] for n in selected]].reshape(-1,3)).as_matrix().reshape(len(aa),len(selected),3,3)
        local={n:rot[:,i] for i,n in enumerate(selected)};world,pos,bone={},{},{}
        for n in needed:
            node=source['nodes'][n];par=node['parent'];r=local.get(n,np.eye(3))
            if par<0:world[n]=np.broadcast_to(r,(len(aa),3,3));pos[n]=np.zeros((len(aa),3))
            else:
                world[n]=world[par]@r
                bone[n]=np.einsum('tij,j->ti',world[par],np.asarray(node['offset'])/100)
                pos[n]=pos[par]+bone[n]
        p=np.stack([pos[path[-1]]@C.T for path in paths],axis=1).reshape(50,4,10,2,3)
        b=np.stack([np.stack([bone[n]@C.T for n in path],axis=1) for path in paths],axis=1).reshape(50,4,10,2,8,3)
        return p,b
    def measure(p,b,si):
        cp=p-p.mean(axis=2,keepdims=True);cb=b-b.mean(axis=2,keepdims=True)
        total=np.mean(np.sum(cp*cp,axis=-1),axis=2)*(20/9)*10000
        diag=np.mean(np.sum(cb*cb,axis=(-1,-2)),axis=2)*(20/9)*10000
        gt=target[si*10:si*10+10];tc=gt-gt.mean(0,keepdims=True)
        gtamp=np.sqrt(np.mean(np.sum(tc*tc,axis=-1),axis=0)*(20/9)*10000)
        pose=np.mean(np.sum((p-gt)**2,axis=-1),axis=2)*10000
        return np.stack((total,diag,total-diag,np.abs(np.sqrt(total)-gtamp),pose),axis=-1)
    points=np.empty((2,2,6,50,4,10,2,3));metrics=np.empty((2,2,6,50,4,2,5))
    raw=[]
    for mi,model in enumerate(MODELS):
        with np.load(SOURCE/(model+'_own_trace_v1.npz'),allow_pickle=False) as z:
            own=z['own_state'];cr=z['field_CR']
        with np.load(next(x['output']['path'] for x in protocol['old_fields'] if x['model']==model),allow_pickle=False) as z:rr=z['field']
        for si,(w,a,b) in enumerate(SPANS):
            xr,xc=reference[w,:,:,a:b],own[w,:,:,a:b];t=times[w,:,:,None,None]
            yr=xr-t*rr[w,:,:,a:b];yc=xc-t*cr[w,:,:,a:b]
            u=xc-t*rr[w,:,:,a:b];v=xr-t*cr[w,:,:,a:b]
            dx=xc.astype(np.float64)-xr;df=-t.astype(np.float64)*(cr[w,:,:,a:b].astype(np.float64)-rr[w,:,:,a:b])
            residue=(yc.astype(np.float64)-yr)-(dx+df)
            raw.append(dict(model=model,global_start=si*10,raw_identity_max_abs=float(np.max(np.abs(residue))),
                fp32_four_pseudopredictions_closure_max=float(np.max(np.abs(yc.astype(np.float64)-u-v+yr))),
                t0_response_exact_zero=bool(np.array_equal(v[times[w]==0],yr[times[w]==0]))))
            for vi,pred in enumerate((u,v)):
                p,edges=fk(pred);points[mi,vi,si]=p;metrics[mi,vi,si]=measure(p,edges,si)
            assert time.monotonic()-started<180 and psutil.Process().memory_info().rss<1536<<20
        del own,cr,rr
    rows=[];closure=[]
    for old in read(OLD/'all240_world_corner_summaries_v1.json')['records']:
        mi=MODELS.index(old['model']);si=old['global_start']//10;hi=HANDS.index(old['hand']);w=old['window']
        kind=old['bin'];use=np.ones((50,4),dtype=bool)
        if kind.startswith('steps_'):
            _,a,b=kind.split('_');use[:]=False;use[int(a)-1:int(b)]=True
        elif kind.startswith('time_'):
            _,a,b=kind.split('_');a,b=float(a),float(b);use=(times[w]>=a)&((times[w]<b) if b<1 else (times[w]<=b))
        ww=weights*use;mass=ww.sum()
        average=lambda x:np.sum(x*ww[...,None],axis=(0,1))/mass
        q={name:average(metrics[mi,vi,si,:,:,hi]) for vi,name in enumerate(VARIANTS)}
        rr=average(oldmetrics[mi,0,si,:,:,hi]);cr=average(oldmetrics[mi,2,si,:,:,hi])
        A=q['carry_only']-rr;B=q['response_only']-rr;J=cr-q['carry_only']-q['response_only']+rr;S=cr-rr
        closure.append(float(np.max(np.abs(A+B+J-S))))
        terms=dict(carry=A,response=B,interaction=J,total_S=S,response_on_carried=cr-q['carry_only'])
        rows.append(dict(model=old['model'],hand=old['hand'],global_start=si*10,global_stop=si*10+10,window=w,bin=kind,
            weight_mass=float(mass),values={k:dict(zip(FIELDS,v.tolist())) for k,v in dict(RR=rr,CR=cr,**q).items()},
            contrasts={k:dict(zip(FIELDS,v.tolist())) for k,v in terms.items()}))
    np.savez_compressed(OUT/'carry_response_arrays_v1.npz',points=points,metrics=metrics,weights=weights,times=times,target_positions=target)
    write('all240_carry_response_summaries_v1.json',dict(fields=list(FIELDS),records=rows,raw_checks=raw))
    result=dict(status='COMPLETE_ALGEBRAIC_CARRY_RESPONSE_NOT_CHANNEL_CAUSE_OR_REPAIR',summary_rows=len(rows),
        new_stage_metric_scalars=metrics.size,raw_identity_max_abs=max(r['raw_identity_max_abs'] for r in raw),
        scalar_contrast_closure_max=max(closure),primary=[r for r in rows if r['model']=='low_lr' and r['hand']=='RightHand' and r['global_start']==40],
        seconds=time.monotonic()-started,new_model_calls=0,new_sampling=0,parameter_updates=0,new_metric_producer_calls=0,
        label_payload_reads=0,old_quality_STOP=True,queued_actions=[])
    assert max(closure)<1e-8 and len(rows)==240 and all(r['t0_response_exact_zero'] for r in raw)
    assert sum(p.stat().st_size for p in OUT.iterdir())<16<<20
    write('carry_response_result_v1.json',result)
    print(json.dumps(dict(status=result['status'],seconds=result['seconds'],raw_identity_max_abs=result['raw_identity_max_abs'],
        primary=[r for r in result['primary'] if r['bin'] in ('all','steps_41_50')]),ensure_ascii=False))


if __name__=='__main__':main()
