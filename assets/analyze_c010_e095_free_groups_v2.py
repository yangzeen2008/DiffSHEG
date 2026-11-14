"""Read the frozen 3-group input factorial in world geometry and local dynamics."""
import hashlib
import json
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_e095_free_groups_20261102'
WORLD=ROOT/'logs/c010_e095_world_path_CPU_20261102'
CORNERS=ROOT/'logs/c010_e095_world_corners_CPU_20261102'
CARRY=ROOT/'logs/c010_e095_state_carry_CPU_20261102'
MODELS=('control','low_lr');HANDS=('LeftHand','RightHand');READOUTS=('matched','fixed_own_carry')
SPANS=((0,0,10),(0,10,20),(0,20,30),(1,20,30),(2,20,30),(3,20,30))
FIELDS=('pair_energy_cm2','diagonal_energy_cm2','cross_energy_cm2','amplitude_absolute_GT_error_cm','position_MSE_cm2',
        'local_arm_pair_RMS_rad','local_arm_jerk_energy_rad2_per_frame6')
LABELS={1:'A',2:'G',4:'E',3:'AG',5:'AE',6:'GE',7:'AGE'}


def read(p):return json.loads(Path(p).read_text('utf8'))


def bind(p):
    p=Path(p);h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return dict(path=str(p),bytes=p.stat().st_size,sha256=h.hexdigest())


def save(name,v):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    assert not (OUT/'analysis_plan_v2.json').exists();started=time.monotonic()
    p=read(OUT/'protocol_v1.json');worker=read(OUT/'worker_result_v1.json');owner=read(OUT/'owner_result_v1.json')
    assert worker['status']=='COMPLETE_SAME_E14_FREE_GROUP_FACTORIAL' and worker['model_calls']==9600
    assert owner['status']=='COMPLETE_FREE_GROUP_ZERO_UPDATE' and owner['worker_tree_exited']
    paths=[Path(__file__),OUT/'protocol_v1.json',OUT/'worker_result_v1.json',OUT/'owner_result_v1.json',
        OUT/'CPU_input_factorial_v1.json',OUT/'model_calls_v1.jsonl',WORLD/'geometry_definition_v1.json',
        CORNERS/'world_corner_arrays_v1.npz',CARRY/'carry_response_arrays_v1.npz']
    paths += [Path(c['output']['path']) for c in worker['captures']]
    save('analysis_plan_v2.json',dict(status='FROZEN_BEFORE_GROUP_EFFECT_INTERPRETATION',inputs=[bind(x) for x in paths],
        cpu_recovery='Original CPU summary stopped at unsupported int.bit_count after field collection; no new model call or retry',
        prior_failed_plan=bind(OUT/'analysis_plan_v1.json'),
        scope='Both models,8 corners,2 readouts,6 native10 spans,2 hands,800 actual stages,10 old bins; no support selection',
        readouts=dict(matched='X_group-tF_group',fixed_own_carry='X_C-tF_group, identical carry for all8 fields'),
        quantities=list(FIELDS),
        local_metric_definition='FP32 AA de-normalization as prior local study, principal relative SO3 body increments, second frame difference squared averaged across7 endpoints and4 arm joints; no30fps rescaling. Pair RMS uses unique45 SO3 frame pairs and4 arm joints.',
        contrasts='Mobius theta(T)=sum_{S subset T} (-1)^(|T|-|S|) Q(S), Q(111)-Q(000)=sum7theta. Keep all4 context-specific marginal effects per group.',
        groups='A arms24, G other gesture117 including torso/neck/fingers, E expression51; grouping does not isolate individual joints',
        limits=['Fixed-own readout isolates field replacement in a common algebraic carry, not a rollout',
            'Factorial interactions depend on endpoint/input coding and nonlinear geometry/metric; no causal percentages',
            'Local jerk is self-motion energy, not target error/naturalness or a new quality pass',
            'Single exposed TRAIN source/seed; normalized state substitutions may be off the model training distribution'],
        bounds=dict(CPU_seconds=180,RSS_bytes=2560<<20,additional_output_bytes=32<<20),
        new_model_calls=0,new_sampling=0,parameter_updates=0,label_payload_reads=0,queued_actions=[]))
    import numpy as np
    import psutil
    from scipy.spatial.transform import Rotation
    geometry=read(WORLD/'geometry_definition_v1.json');source=geometry['source'];paths=geometry['hand_paths']
    mean,std=np.asarray(geometry['mean']),np.asarray(geometry['std']);C=np.asarray(geometry['basis'])
    joint={n:i for i,n in enumerate(source['joint_nodes'])};needed=sorted({0}|set(paths[0])|set(paths[1]));selected=[n for n in needed if n in joint]
    with np.load(p['trace']['path'],allow_pickle=False) as z:
        ref=z['reference_full_state'];times=z['model_times'][0];known=z['history_mask'];grid=z['solver_grid']
    with np.load(CORNERS/'world_corner_arrays_v1.npz',allow_pickle=False) as z:
        target=z['target_positions'];oldmetrics=z['metrics']
    with np.load(CARRY/'carry_response_arrays_v1.npz',allow_pickle=False) as z:carrymetrics=z['metrics']
    weights=-np.diff(grid.astype(np.float64))[:,None]*np.asarray([[1,2,2,1]])/6
    ii,jj=np.triu_indices(10,1);armids=([25,26,27,28],[3,4,5,6])
    def evaluate(pred,si):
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
        points=np.stack([pos[path[-1]]@C.T for path in paths],axis=1).reshape(50,4,10,2,3)
        edges=np.stack([np.stack([bone[n]@C.T for n in path],axis=1) for path in paths],axis=1).reshape(50,4,10,2,8,3)
        cp=points-points.mean(axis=2,keepdims=True);cb=edges-edges.mean(axis=2,keepdims=True)
        total=np.mean(np.sum(cp*cp,axis=-1),axis=2)*(20/9)*10000
        diag=np.mean(np.sum(cb*cb,axis=(-1,-2)),axis=2)*(20/9)*10000
        gt=target[si*10:si*10+10];tc=gt-gt.mean(0,keepdims=True)
        gtamp=np.sqrt(np.mean(np.sum(tc*tc,axis=-1),axis=0)*(20/9)*10000)
        pose=np.mean(np.sum((points-gt)**2,axis=-1),axis=2)*10000
        # Match the established local AA arithmetic; world FK deliberately uses FP64 de-normalization.
        local_aa=(pred[...,:141]*std.astype(np.float32)+mean.astype(np.float32)).astype(np.float64).reshape(50,4,10,47,3)
        armmetrics=[]
        for ids in armids:
            rv=local_aa[:,:,:,ids];rotation=Rotation.from_rotvec(rv.reshape(-1,3)).as_matrix().reshape(50,4,10,4,3,3)
            rel=np.swapaxes(rotation[:,:,:-1],-1,-2)@rotation[:,:,1:]
            log=Rotation.from_matrix(rel.reshape(-1,3,3)).as_rotvec().reshape(50,4,9,4,3)
            jerk=np.mean(np.sum(np.diff(log,n=2,axis=2)**2,axis=-1),axis=(2,3))
            pairs=np.swapaxes(rotation[:,:,ii],-1,-2)@rotation[:,:,jj]
            pairlog=Rotation.from_matrix(pairs.reshape(-1,3,3)).as_rotvec().reshape(50,4,45,4,3)
            amp=np.sqrt(np.mean(np.sum(pairlog**2,axis=-1),axis=(2,3)))
            armmetrics.append(np.stack((amp,jerk),axis=-1))
        values=np.concatenate((np.stack((total,diag,total-diag,np.abs(np.sqrt(total)-gtamp),pose),axis=-1),
                               np.stack(armmetrics,axis=2)),axis=-1)
        return points,values
    points=np.empty((2,2,8,6,50,4,10,2,3));metrics=np.empty((2,2,8,6,50,4,2,7));reused=0;reusagemax=0.
    for mi,model in enumerate(MODELS):
        with np.load(next(x['output']['path'] for x in p['own_captures'] if x['model']==model),allow_pickle=False) as z:own=z['own_state'];cr=z['field_CR']
        with np.load(next(x['output']['path'] for x in p['old_fields'] if x['model']==model),allow_pickle=False) as z:rr=z['field']
        with np.load(next(x['output']['path'] for x in worker['captures'] if x['model']==model),allow_pickle=False) as z:new=z['field'];assert z['patterns'].tolist()==list(range(1,7))
        for pattern in range(8):
            field=rr if pattern==0 else cr if pattern==7 else new[pattern-1]
            select=np.zeros(192,dtype=bool)
            for bit,coords in enumerate(p['groups']):
                if pattern&(1<<bit):select[coords]=True
            for si,(w,a,b) in enumerate(SPANS):
                assert not known[w,a:b].any()
                x=np.where(select,own[w,:,:,a:b],ref[w,:,:,a:b]);tf=times[w,:,:,None,None]*field[w,:,:,a:b]
                for ri,carry in enumerate((x,own[w,:,:,a:b])):
                    pp,qq=evaluate(carry-tf,si);points[mi,ri,pattern,si]=pp;metrics[mi,ri,pattern,si]=qq
                    if pattern in (0,7):
                        expected=(oldmetrics[mi,0 if pattern==0 else 2,si] if ri==0 or pattern==7 else carrymetrics[mi,0,si])
                        d=float(np.max(np.abs(qq[...,:5]-expected)));assert d<1e-8
                        reused+=expected.size;reusagemax=max(reusagemax,d)
            assert time.monotonic()-started<180 and psutil.Process().memory_info().rss<2560<<20
        del own,cr,rr,new
    rows=[];maxclosure=0.
    for mi,model in enumerate(MODELS):
        for ri,readout in enumerate(READOUTS):
            for si,(w,a,b) in enumerate(SPANS):
                for hi,hand in enumerate(HANDS):
                    bins=[('all',np.ones((50,4),dtype=bool))]
                    for start in (0,10,20,30,40):
                        use=np.zeros((50,4),dtype=bool);use[start:start+10]=True;bins.append((f'steps_{start+1}_{start+10}',use))
                    for lo,up in ((0,.25),(.25,.5),(.5,.75),(.75,1)):
                        bins.append((f'time_{lo}_{up}',(times[w]>=lo)&((times[w]<up) if up<1 else times[w]<=up)))
                    for label,use in bins:
                        ww=weights*use;mass=ww.sum()
                        q=np.sum(metrics[mi,ri,:,si,:,:,hi]*ww[None,...,None],axis=(1,2))/mass
                        theta={}
                        for subset in range(1,8):
                            theta[subset]=sum(((-1)**(bin(subset).count('1')-bin(s).count('1')))*q[s] for s in range(8) if s&subset==s)
                        maxclosure=max(maxclosure,float(np.max(np.abs(sum(theta.values())-(q[7]-q[0])))))
                        marginal={}
                        for bit,name in ((0,'A'),(1,'G'),(2,'E')):
                            marginal[name]=[dict(other_pattern=s,delta=dict(zip(FIELDS,(q[s|(1<<bit)]-q[s]).tolist()))) for s in range(8) if not s&(1<<bit)]
                        rows.append(dict(model=model,readout=readout,global_start=si*10,global_stop=si*10+10,window=w,hand=hand,bin=label,
                            weight_mass=float(mass),values={str(s):dict(zip(FIELDS,q[s].tolist())) for s in range(8)},
                            effects={LABELS[s]:dict(zip(FIELDS,v.tolist())) for s,v in theta.items()},
                            total=dict(zip(FIELDS,(q[7]-q[0]).tolist())),marginal=marginal))
    np.savez_compressed(OUT/'group_readout_arrays_v1.npz',points=points,metrics=metrics,weights=weights,times=times,target_positions=target)
    save('all480_group_summaries_v1.json',dict(fields=list(FIELDS),records=rows))
    result=dict(status='COMPLETE_FREE_GROUP_FACTORIAL_READOUT_NOT_REPAIR',summary_rows=len(rows),new_readout_metric_scalars=metrics.size,
        old_world_scalar_checks=reused,old_world_max_abs=reusagemax,mobius_closure_max_abs=maxclosure,seconds=time.monotonic()-started,
        primary=[r for r in rows if r['model']=='low_lr' and r['global_start']==40 and r['hand']=='RightHand'],
        new_model_calls=0,new_sampling=0,parameter_updates=0,label_payload_reads=0,old_quality_STOP=True,queued_actions=[])
    assert len(rows)==480 and maxclosure<1e-8
    save('group_readout_result_v1.json',result)
    print(json.dumps(dict(status=result['status'],seconds=result['seconds'],summary_rows=480,mobius_closure=maxclosure,
        primary=[r for r in result['primary'] if r['bin'] in ('steps_21_30','steps_31_40','steps_41_50')]),ensure_ascii=False))


if __name__=='__main__':main()
