"""Saved-only output-route readout of the measured arm-input finite contrast."""
import ast
import hashlib
import json
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'logs/c010_e095_free_groups_20261102'
WORLD=ROOT/'logs/c010_e095_world_path_CPU_20261102'
OUT=ROOT/'logs/c010_e095_output_paths_CPU_20261102'
MODELS=('control','low_lr');CONTEXTS=(0,2,4,6);HANDS=('LeftHand','RightHand')
VARIANTS=('arm_output_only','shared_output_only','arm_and_shared')
SPANS=((0,0,10),(0,10,20),(0,20,30),(1,20,30),(2,20,30),(3,20,30))
FIELDS=('pair_energy_cm2','diagonal_energy_cm2','cross_energy_cm2','amplitude_absolute_GT_error_cm','position_MSE_cm2',
        'local_arm_pair_RMS_rad','local_arm_jerk_energy_rad2_per_frame6')
GEOMETRY_SOURCES=dict(matrix=ROOT/'assets/analyze_c010_e095_free_groups_v2.py',
                      quaternion=ROOT/'assets/audit_c010_e095_free_groups_v1.py')


def read(p):return json.loads(Path(p).read_text('utf8'))


def bind(p):
    p=Path(p);h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return dict(path=str(p),bytes=p.stat().st_size,sha256=h.hexdigest())


def save(name,v):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)


def evaluator(kind,target):
    """Compile only already-audited pure geometry functions, never an old main."""
    import numpy as np
    definition=read(WORLD/'geometry_definition_v1.json');source=definition['source'];paths=definition['hand_paths']
    mean,std=np.asarray(definition['mean']),np.asarray(definition['std']);C=np.asarray(definition['basis'])
    joint={n:i for i,n in enumerate(source['joint_nodes'])};needed=sorted({0}|set(paths[0])|set(paths[1]));selected=[n for n in needed if n in joint]
    ii,jj=np.triu_indices(10,1);armids=([25,26,27,28],[3,4,5,6])
    env=dict(np=np,source=source,paths=paths,mean=mean,std=std,C=C,joint=joint,needed=needed,selected=selected,
             ii=ii,jj=jj,armids=armids,target=target)
    names=('evaluate',) if kind=='matrix' else ('multiply','conjugate','quat','log','evaluate')
    if kind=='matrix':
        from scipy.spatial.transform import Rotation
        env['Rotation']=Rotation
    tree=ast.parse(GEOMETRY_SOURCES[kind].read_text('utf8'))
    main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    nodes=[next(n for n in main.body if isinstance(n,ast.FunctionDef) and n.name==name) for name in names]
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(GEOMETRY_SOURCES[kind]),'exec'),env)
    return env['evaluate']


def main():
    assert not OUT.exists(),'Exclusive saved-only output route diagnostic'
    started=time.monotonic();OUT.mkdir()
    p=read(SOURCE/'protocol_v1.json');worker=read(SOURCE/'worker_result_v1.json')
    assert read(SOURCE/'final_handoff_v1.json')['resources_closed']
    assert read(SOURCE/'independent_readback_v1.json')['status']=='PASS_FULL_FREE_GROUP_QUATERNION_AND_LEDGER_READBACK'
    geometry=read(WORLD/'geometry_definition_v1.json');source=geometry['source'];paths=geometry['hand_paths']
    lookup={n:i for i,n in enumerate(source['joint_nodes'])}
    shared_nodes=sorted(set(paths[0][:-1])&set(paths[1][:-1]))
    shared_joints=[lookup[n] for n in shared_nodes if n in lookup]
    shared=sorted(3*j+c for j in shared_joints for c in range(3))
    arms=sorted(p['groups'][0]);rest=sorted(set(range(192))-set(arms)-set(shared))
    assert shared_joints==[0] and geometry['joint_names'][0]=='Spine'
    assert list(map(len,(arms,shared,rest)))==[24,3,165] and not set(arms)&set(shared)
    inputs=[Path(__file__),*GEOMETRY_SOURCES.values(),SOURCE/'protocol_v1.json',SOURCE/'worker_result_v1.json',
        SOURCE/'owner_result_v1.json',SOURCE/'final_handoff_v1.json',SOURCE/'independent_readback_v1.json',
        SOURCE/'group_readout_arrays_v1.npz',SOURCE/'all480_group_summaries_v1.json',WORLD/'geometry_definition_v1.json',
        Path(p['trace']['path'])]
    inputs += [Path(c['output']['path']) for c in worker['captures']+p['own_captures']]
    inputs += [Path(c['output']['path']) for c in p['old_fields'] if c['model'] in MODELS]
    save('plan_v1.json',dict(status='FROZEN_BEFORE_SAVED_OUTPUT_ROUTE_DECOMPOSITION',inputs=[bind(x) for x in inputs],case=p['case'],
        scope='Both saved E14s, all800 stages, all4 measured G/E contexts of A input swap, native6x10 spans and both hands',
        input_effect='A input arm24 from reference to own at each fixed G/E context; E9 known/history unchanged',
        output_groups=dict(arms=arms,shared=shared,rest=rest),shared_modeled_joint_names=['Spine'],
        variants=list(VARIANTS),
        clean_readout='Same X_C carry in every corner; replace either arm24 output field, sharedSpine3, or both from F_A1 into F_A0. Remaining165 output fields stay F_A0.',
        identities='Q1-Q0=(Q_arm-Q0)+(Q_shared-Q0)+(Q_both-Q_arm-Q_shared+Q0)+(Q1-Q_both). Keep rest residual, all signed values and both marginal contexts.',
        definitions='Original FP32 x-tF, FP64 world FK, original local FP32 AA arithmetic and local jerk metric, same positive RK4 quadrature',
        quantities=list(FIELDS),primary=dict(model='low_lr',hand='RightHand',global_span='40:50',attention_steps=[21,40],previously_exposed=True),
        no_new_model=True,no_new_sampling=True,no_new_label_payload=True,
        limits=['Post-query algebraic output combinations, not new predictor input queries, actual paths or deployable repairs',
            'Output route means functional geometric dependence; not unique neural module/weight responsibility or causal fraction',
            'A input includes both arms; no right/left input isolation',
            'Other165 can affect other metrics/parts even if these hand-origin and local-arm readouts are invariant',
            'One exposed TRAIN source/seed and paired GT, no training sufficiency or target uniqueness conclusion'],
        bounds=dict(CPU_seconds=180,RSS_bytes=2560<<20,output_bytes=48<<20),
        new_model_calls=0,new_sampling=0,parameter_updates=0,label_payload_reads=0,new_metric_producer_calls=0,queued_actions=[]))
    import numpy as np
    import psutil
    with np.load(p['trace']['path'],allow_pickle=False) as z:
        times=z['model_times'][0];grid=z['solver_grid'];known=z['history_mask']
    with np.load(SOURCE/'group_readout_arrays_v1.npz',allow_pickle=False) as z:
        target=z['target_positions'];oldmetrics=z['metrics'][:,1];oldpoints=z['points'][:,1]
    weights=-np.diff(grid.astype(np.float64))[:,None]*np.asarray([[1,2,2,1]])/6
    measure=evaluator('matrix',target)
    points=np.empty((2,4,3,6,50,4,10,2,3));metrics=np.empty((2,4,3,6,50,4,2,7))
    baseline=np.empty((2,4,6,50,4,2,7));full=np.empty_like(baseline)
    restmax=0.;localmax=0.;pointrest=0.
    for mi,model in enumerate(MODELS):
        with np.load(next(c['output']['path'] for c in p['own_captures'] if c['model']==model),allow_pickle=False) as z:own=z['own_state'];cr=z['field_CR']
        with np.load(next(c['output']['path'] for c in p['old_fields'] if c['model']==model),allow_pickle=False) as z:rr=z['field']
        with np.load(next(c['output']['path'] for c in worker['captures'] if c['model']==model),allow_pickle=False) as z:new=z['field']
        field=lambda pattern:rr if pattern==0 else cr if pattern==7 else new[pattern-1]
        for ci,context in enumerate(CONTEXTS):
            baseline[mi,ci]=oldmetrics[mi,context];full[mi,ci]=oldmetrics[mi,context|1]
            lo,hi=field(context),field(context|1)
            for vi,coords in enumerate((arms,shared,arms+shared)):
                select=np.zeros(192,dtype=bool);select[coords]=True
                for si,(w,a,b) in enumerate(SPANS):
                    assert not known[w,a:b].any()
                    f=np.where(select,hi[w,:,:,a:b],lo[w,:,:,a:b])
                    pred=own[w,:,:,a:b]-times[w,:,:,None,None]*f
                    pp,qq=measure(pred,si);points[mi,ci,vi,si]=pp;metrics[mi,ci,vi,si]=qq
                assert time.monotonic()-started<180 and psutil.Process().memory_info().rss<2560<<20
            d=float(np.max(np.abs(metrics[mi,ci,2]-full[mi,ci])));restmax=max(restmax,d);assert d<1e-8
            d=float(np.max(np.abs(points[mi,ci,2]-oldpoints[mi,context|1])));pointrest=max(pointrest,d);assert d<1e-12
            # Local arm metrics have no dependence on Spine; both corners must agree exactly.
            assert np.array_equal(metrics[mi,ci,0,...,5:],metrics[mi,ci,2,...,5:])
            d=float(np.max(np.abs(metrics[mi,ci,1,...,5:]-baseline[mi,ci,...,5:])));localmax=max(localmax,d);assert d<1e-12
        del own,cr,rr,new
    rows=[];closure=0.
    for mi,model in enumerate(MODELS):
        for ci,context in enumerate(CONTEXTS):
            for si,(w,a,b) in enumerate(SPANS):
                for hi,hand in enumerate(HANDS):
                    bins=[('all',np.ones((50,4),dtype=bool))]
                    for start in (0,10,20,30,40):
                        use=np.zeros((50,4),dtype=bool);use[start:start+10]=True;bins.append((f'steps_{start+1}_{start+10}',use))
                    for lo,up in ((0,.25),(.25,.5),(.5,.75),(.75,1)):
                        bins.append((f'time_{lo}_{up}',(times[w]>=lo)&((times[w]<up) if up<1 else times[w]<=up)))
                    for label,use in bins:
                        ww=weights*use;mass=ww.sum();average=lambda a:np.sum(a*ww[...,None],axis=(0,1))/mass
                        q0=average(baseline[mi,ci,si,:,:,hi]);q1=average(full[mi,ci,si,:,:,hi])
                        qa,qs,qb=[average(metrics[mi,ci,vi,si,:,:,hi]) for vi in range(3)]
                        terms=dict(arm=qa-q0,shared=qs-q0,interaction=qb-qa-qs+q0,rest=q1-qb,total=q1-q0,
                            arm_given_shared=qb-qs,shared_given_arm=qb-qa)
                        closure=max(closure,float(np.max(np.abs(terms['arm']+terms['shared']+terms['interaction']+terms['rest']-terms['total']))))
                        rows.append(dict(model=model,context=context,global_start=si*10,global_stop=si*10+10,window=w,hand=hand,bin=label,
                            weight_mass=float(mass),values={k:dict(zip(FIELDS,v.tolist())) for k,v in dict(base=q0,full=q1,arm=qa,shared=qs,both=qb).items()},
                            contrasts={k:dict(zip(FIELDS,v.tolist())) for k,v in terms.items()}))
    np.savez_compressed(OUT/'output_route_arrays_v1.npz',points=points,metrics=metrics,baseline_metrics=baseline,full_metrics=full,
        weights=weights,times=times,target_positions=target)
    save('all960_output_route_summaries_v1.json',dict(fields=list(FIELDS),records=rows))
    result=dict(status='COMPLETE_SAVED_ARM_INPUT_OUTPUT_ROUTE_DIAGNOSIS_NOT_REPAIR',summary_rows=len(rows),
        new_diagnostic_metric_scalars=metrics.size,rest_world_point_max_m=pointrest,rest_metric_max_abs=restmax,
        shared_only_local_metric_max_abs=localmax,contrast_closure_max_abs=closure,seconds=time.monotonic()-started,
        primary=[r for r in rows if r['model']=='low_lr' and r['hand']=='RightHand' and r['global_start']==40],
        new_model_calls=0,new_sampling=0,parameter_updates=0,label_payload_reads=0,new_metric_producer_calls=0,
        old_quality_STOP=True,queued_actions=[])
    assert len(rows)==960 and closure<1e-8
    save('output_route_result_v1.json',result)
    assert sum(f.stat().st_size for f in OUT.iterdir())<48<<20
    print(json.dumps({k:v for k,v in result.items() if k!='primary'},ensure_ascii=False))


if __name__=='__main__':main()
