"""Saved fixed-model four-corner world-space readout; no new field queries."""
import hashlib
import json
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'logs/c010_e095_own_path_20261102'
WORLD=ROOT/'logs/c010_e095_world_path_CPU_20261102'
LOCAL=ROOT/'logs/c010_e095_local_regressions_CPU_20261102'
OUT=ROOT/'logs/c010_e095_world_corners_CPU_20261102'
MODELS=('control','low_lr')
CORNERS=('RR','CC','CR','RC')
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
    assert not OUT.exists(),'Exclusive saved world-corner readout'
    OUT.mkdir();began=time.monotonic()
    protocol=read(SOURCE/'protocol_v1.json')
    paths=[Path(__file__),SOURCE/'protocol_v1.json',SOURCE/'worker_result_v1.json',SOURCE/'CPU_closure_recovery_v1.json',
           SOURCE/'independent_audit_v1.json',WORLD/'geometry_definition_v1.json',WORLD/'independent_readback_v1.json',
           LOCAL/'world_positions_and_bones_v1.npz',Path(protocol['trace']['path'])]
    paths += [Path(r['output']['path']) for r in protocol['old_fields']]
    paths += [SOURCE/(m+'_own_trace_v1.npz') for m in MODELS]
    write('plan_v1.json',dict(status='FROZEN_BEFORE_NEW_WORLD_CORNER_MEASUREMENT',inputs=[binding(p) for p in paths],
        case=dict(clip='1_wayne_0_111_111',seed=1234,windows=[966,967,968,969]),
        scope='Both saved E14 models, all4 corners, all800 stage inputs, six native10-frame spans and both hands; E9 prediction reused',
        primary=dict(model='low_lr',hand='RightHand',global_span='40:50',reason='Previously exposed spatial regression, not new blind support'),
        question='For world-space clean-prediction costs, distinguish same-input checkpoint change M from finite free-state S, history-package H and interaction I contrasts',
        corners=dict(RR='reference free state and matching reference known/history package',
                     CC='own free state and matching own known/history package',
                     CR='own free state plus reference known/history package',RC='reference free state plus own known/history package'),
        clean_prediction='Saved state - saved normalized flow time * saved field, with original FP32 subtraction; read only free10-frame supports; known frames need not be reclamped in these supports',
        physical='Original fixed-root/unmodeled-identity FK, same effective AA scales, FP64 geometry; ordered hand trajectory, unordered Euclidean pair RMS and original GT positions',
        quantities=list(FIELDS),aggregation='Compute each scalar per stage first, then positive original abs(dt)*[1,2,2,1]/6; retain every block/window/hand, five fixed10-step bins and four old time bins',
        contrasts='M=Q_RR-Q_E9,S=Q_CR-Q_RR,H=Q_RC-Q_RR,I=Q_CC-Q_CR-Q_RC+Q_RR; D=Q_CC-Q_E9=M+S+H+I',
        limits=['Mixed corners are not integrated trajectories','Quadrature means are not final action costs or new original-risk estimates',
                'At t=0 stage4 state is not the final RK4 weighted step end','No causal percentages or history-replacement repair inferred'],
        bounds=dict(CPU_seconds=180,RSS_bytes=1536<<20,output_bytes=24<<20),
        new_model_calls=0,new_sampling=0,parameter_updates=0,new_metric_producer_calls=0,label_payload_reads=0,queued_actions=[]))
    import numpy as np
    import psutil
    from scipy.spatial.transform import Rotation
    assert read(SOURCE/'CPU_closure_recovery_v1.json')['resources_closed_now']
    assert read(SOURCE/'independent_audit_v1.json')['status']=='PASS'
    geometry=read(WORLD/'geometry_definition_v1.json')
    source=geometry['source'];handpaths=geometry['hand_paths']
    mean,std=np.asarray(geometry['mean']),np.asarray(geometry['std'])
    joint_lookup={node:i for i,node in enumerate(source['joint_nodes'])}
    needed=sorted({0}|set(handpaths[0])|set(handpaths[1]))
    selected=[n for n in needed if n in joint_lookup]
    selected_ids=[joint_lookup[n] for n in selected]
    C=np.asarray(geometry['basis'])
    with np.load(protocol['trace']['path'],allow_pickle=False) as z:
        reference_state=z['reference_full_state'];times=z['model_times'][0];grid=z['solver_grid']
    weights=-np.diff(grid.astype(np.float64))[:,None]*np.asarray([[1,2,2,1]])/6
    assert abs(weights.sum()-1)<1e-12
    with np.load(LOCAL/'world_positions_and_bones_v1.npz',allow_pickle=False) as z:
        target_positions=z['gt'][:,[p[-1] for p in handpaths]]
    def fk(pred):
        count=pred.shape[2]
        aa=(pred[...,:141].astype(np.float64)*std+mean).reshape(-1,47,3)
        matrices=Rotation.from_rotvec(aa[:,selected_ids].reshape(-1,3)).as_matrix().reshape(len(aa),len(selected),3,3)
        rots={n:matrices[:,i] for i,n in enumerate(selected)}
        world,pos,bone={},{},{}
        for n in needed:
            node=source['nodes'][n];parent=node['parent'];local=rots.get(n,np.eye(3))
            if parent<0:world[n]=np.broadcast_to(local,(len(aa),3,3));pos[n]=np.zeros((len(aa),3))
            else:
                world[n]=world[parent]@local
                bone[n]=np.einsum('tij,j->ti',world[parent],np.asarray(node['offset'])/100)
                pos[n]=pos[parent]+bone[n]
        p=np.stack([pos[path[-1]]@C.T for path in handpaths],axis=1).reshape(50,4,count,2,3)
        b=np.stack([np.stack([bone[n]@C.T for n in path],axis=1) for path in handpaths],axis=1).reshape(50,4,count,2,8,3)
        return p,b
    def measure(p,b,si):
        cp=p-p.mean(axis=2,keepdims=True);cb=b-b.mean(axis=2,keepdims=True)
        total=np.mean(np.sum(cp*cp,axis=-1),axis=2)*(20/9)*10000
        diag=np.mean(np.sum(cb*cb,axis=(-1,-2)),axis=2)*(20/9)*10000
        target=target_positions[si*10:si*10+10]
        tc=target-target.mean(axis=0,keepdims=True)
        target_energy=np.mean(np.sum(tc*tc,axis=-1),axis=0)*(20/9)*10000
        error=np.abs(np.sqrt(total)-np.sqrt(target_energy))
        pose=np.mean(np.sum((p-target)**2,axis=-1),axis=2)*10000
        return np.stack((total,diag,total-diag,error,pose),axis=-1)
    points=np.empty((2,4,6,50,4,10,2,3));metrics=np.empty((2,4,6,50,4,2,5))
    refpoints=np.empty((6,50,4,10,2,3));refmetrics=np.empty((6,50,4,2,5))
    with np.load(next(x['output']['path'] for x in protocol['old_fields'] if x['model']=='e9'),allow_pickle=False) as z:ref_field=z['field']
    for si,(w,a,b) in enumerate(SPANS):
        pred=reference_state[w,:,:,a:b]-times[w,:,:,None,None]*ref_field[w,:,:,a:b]
        p,bones=fk(pred);refpoints[si]=p;refmetrics[si]=measure(p,bones,si)
    del ref_field
    for mi,model in enumerate(MODELS):
        with np.load(SOURCE/(model+'_own_trace_v1.npz'),allow_pickle=False) as z:
            own=z['own_state'];fields={c:z['field_'+c] for c in ('CC','CR','RC')}
        with np.load(next(x['output']['path'] for x in protocol['old_fields'] if x['model']==model),allow_pickle=False) as z:fields['RR']=z['field']
        for ci,corner in enumerate(CORNERS):
            state=own if corner in ('CC','CR') else reference_state
            for si,(w,a,b) in enumerate(SPANS):
                pred=state[w,:,:,a:b]-times[w,:,:,None,None]*fields[corner][w,:,:,a:b]
                p,bones=fk(pred);points[mi,ci,si]=p;metrics[mi,ci,si]=measure(p,bones,si)
                assert time.monotonic()-began<180 and psutil.Process().memory_info().rss<1536<<20
        assert np.array_equal(metrics[mi,0,:3],metrics[mi,3,:3])
        assert np.array_equal(metrics[mi,1,:3],metrics[mi,2,:3])
        del fields,own
    summaries=[];closure=[]
    for mi,model in enumerate(MODELS):
        for si,(w,a,b) in enumerate(SPANS):
            for hi,hand in enumerate(HANDS):
                for kind,index in [('all',None)]+[('steps_'+str(k+1)+'_'+str(k+10),slice(k,k+10)) for k in (0,10,20,30,40)]+[
                        ('time_'+str(a)+'_'+str(b),(times[w]>=a)&((times[w]<b) if b<1 else (times[w]<=b))) for a,b in ((0,.25),(.25,.5),(.5,.75),(.75,1))]:
                    use=np.ones((50,4),dtype=bool)
                    if isinstance(index,slice):use[:]=False;use[index]=True
                    elif index is not None:use=index
                    ww=weights*use;mass=ww.sum();assert mass>0
                    average=lambda x:np.sum(x*ww[...,None],axis=(0,1))/mass
                    baseline=average(refmetrics[si,:,:,hi])
                    q={c:average(metrics[mi,ci,si,:,:,hi]) for ci,c in enumerate(CORNERS)}
                    terms=dict(M=q['RR']-baseline,S=q['CR']-q['RR'],H=q['RC']-q['RR'],I=q['CC']-q['CR']-q['RC']+q['RR'])
                    delta=q['CC']-baseline
                    closure.append(float(np.max(np.abs(sum(terms.values())-delta))))
                    summaries.append(dict(model=model,hand=hand,global_start=si*10,global_stop=si*10+10,window=w,bin=kind,weight_mass=float(mass),
                        baseline=dict(zip(FIELDS,baseline.tolist())),corners={c:dict(zip(FIELDS,x.tolist())) for c,x in q.items()},
                        contrasts={c:dict(zip(FIELDS,x.tolist())) for c,x in terms.items()},delta=dict(zip(FIELDS,delta.tolist()))))
    np.savez_compressed(OUT/'world_corner_arrays_v1.npz',points=points,metrics=metrics,reference_points=refpoints,reference_metrics=refmetrics,
                        target_positions=target_positions,weights=weights,times=times)
    write('all240_world_corner_summaries_v1.json',dict(fields=list(FIELDS),records=summaries))
    primary=[r for r in summaries if r['model']=='low_lr' and r['hand']=='RightHand' and r['global_start']==40]
    result=dict(status='COMPLETE_FIXED_INPUT_WORLD_CORNER_READOUT_NOT_TRAJECTORY_CAUSAL_REPAIR',primary=primary,
        summary_rows=len(summaries),candidate_stage_scalar_values=metrics.size,reference_stage_scalar_values=refmetrics.size,
        contrast_closure_max=max(closure),new_model_calls=0,new_sampling=0,parameter_updates=0,new_metric_producer_calls=0,label_payload_reads=0,
        seconds=time.monotonic()-began,old_quality_STOP=True,queued_actions=[])
    write('world_corner_result_v1.json',result)
    assert max(closure)<1e-8 and len(summaries)==240 and sum(p.stat().st_size for p in OUT.iterdir())<24<<20
    print(json.dumps(dict(status=result['status'],summary_rows=len(summaries),seconds=result['seconds'],
        primary=[dict(bin=r['bin'],E9=r['baseline'],corners=r['corners'],contrasts=r['contrasts']) for r in primary if r['bin'] in ('all','steps_41_50')]),ensure_ascii=False))


if __name__=='__main__':main()
