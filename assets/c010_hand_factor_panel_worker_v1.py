"""Exploratory saved-case position/orientation factor ablation; never a repair admission.

Fresh generation process reads R/A/K and metadata only. Fixed K initialization; GT is read by a separate
scorer only after both partial-constraint outputs complete. No weight search.
"""
import argparse
import io
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets.repair_c010_reference_hand_pose_finite_v1 import RUN,OUT as FINITE,context,read,binding,verified
PANEL=ROOT/'logs/c010_hand_factor_panel_CPU_20261031'
CASE_INDEX=0
OUT=PANEL/'case_00'


def save(name,v):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)


def generate():
    assert not OUT.exists(),'Exclusive factor ablation, no retry'
    import numpy as np
    import psutil
    from scipy.optimize import minimize
    from scipy.spatial.transform import Rotation
    started=time.monotonic()
    def budget():assert time.monotonic()-started<120 and psutil.Process().memory_info().rss<512<<20
    gen,sources,headers,names,stats,mean,std,fk,C=context();case=gen['cases'][CASE_INDEX]
    paths=[Path(__file__),ROOT/'assets/repair_c010_reference_hand_pose_finite_v1.py',
        ROOT/'assets/localize_c010_reported_motion_v1.py',ROOT/'utils/c010_arm_screen_metrics.py',
        RUN/'enabled_protocol_v1.json',RUN/'actual_run/generation_result_v1.json',
        RUN/f'actual_run/case_{CASE_INDEX:02d}_metrics_v1.json',FINITE/'generation_result_v1.json',FINITE/f'case_{CASE_INDEX:02d}_metrics_v1.json',
        ROOT/'assets/probe_c010_hand_constraint_factors_v1.py',
        ROOT/'logs/c010_hand_constraint_factors_CPU_20261031/failure_v1.json']
    kc=read(FINITE/'generation_result_v1.json')['cases'][CASE_INDEX]
    assert kc['identity']==case['identity']
    inputs=[binding(p) for p in paths]+list(stats.values())+[case['arrays_binding'],kc['output']]
    for b in inputs:budget();verified(b)
    OUT.mkdir()
    save('plan_v1.json',dict(status='FIXED_KSTART_PARTIAL_HAND_CONSTRAINT_EXPLORATORY_ABLATION',
        identity=case['identity'],case_index=CASE_INDEX,tracks=['position_only','orientation_only'],input_bindings=inputs,
        controls='reuse A(neither),K(both),R reference; no old model or full score rerun',
        objective='same equal sum of four squared local SO3 distances to A at each frame',
        position_only='R hand point, A wrist local unchanged; SLSQP for upper3 from fixed K, max48 ftol1e-12, analytic derivatives',
        initialization_change_only='old R-start failure preserved; no multistart, no increased limit or relaxed precision',
        orientation_only='exact equal-distance four-factor rotation-product correction, no optimizer',
        orientation_formula='D=Log(T @ product(A).T); Q_j=Exp((j+1)D/4) prefix_j(A); U_0=Q_0,U_j=Q_(j-1).T Q_j',
        orientation_optimality='product triangle inequality gives sum theta_j^2>=||D||^2/4; constructed each error norm||D||/4',
        restored_constraints=dict(position_m=1e-9,orientation_rad=1e-9),
        scope='fixed original opened panel case-index; case0 discovery reused; no source selection or independent-confirmation claim',
        never_promote_partial_protection=True,no_temporal_optimization=True,no_GT_generation=True,
        no_quality_based_output_choice=True,CPU_seconds=120,RSS_bytes=512<<20,output_bytes=4<<20,
        scoring='separate process, one prior opened label, two new full metric records only',
        new_models=0,AD=0,model_parameter_updates=0,queued_actions=[]))
    with np.load(io.BytesIO(verified(case['arrays_binding'])),allow_pickle=False) as z:R,A=(z[t+'_committed'][0] for t in ('reference','composite'))
    aa=[(x[:,:141].astype(np.float64)*std+mean).reshape(60,47,3) for x in (R,A)]
    source=sources[case['identity']['clip']];rc,ac=[fk(a,source) for a in aa]
    with np.load(io.BytesIO(verified(kc['output'])),allow_pickle=False) as z:K=z['repaired_committed']
    ka=(K[:,:141].astype(np.float64)*std+mean).reshape(60,47,3)
    kl=fk(ka,source)[0]
    new={t:aa[1].copy() for t in ('position_only','orientation_only')};solves=[];orientation_checks=[]
    def hat(v):
        a,b,c=v;return np.array([[0,-c,b],[c,0,-a],[-b,a,0.]])
    def jr(v):
        t=np.linalg.norm(v);h=hat(v)
        a=.5-t*t/24+t**4/720 if t<1e-4 else (1-np.cos(t))/t**2
        b=1/6-t*t/120+t**4/5040 if t<1e-4 else (t-np.sin(t))/t**3
        return np.eye(3)-a*h+b*(h@h)
    try:
        for side in ('L','R'):
            ids=[names.index(side+n) for n in ('Shoulder','Arm','Arm1','Hand')];nodes=[source['joint_nodes'][j] for j in ids]
            parent=source['nodes'][nodes[0]]['parent']
            offsets=[C@np.asarray(source['nodes'][n]['offset'])/100 for n in nodes[1:]]
            length=sum(np.linalg.norm(v) for v in offsets)
            for frame in range(60):
                budget();ref=C@rc[0][frame,nodes]@C.T;desired=C@ac[0][frame,nodes]@C.T
                parentrot=rc[1][frame,parent];origin=rc[2][frame,nodes[0]];point=rc[2][frame,nodes[-1]]
                def evaluate(x):
                    delta=x.reshape(3,3);u=ref[:3]@Rotation.from_rotvec(delta).as_matrix()
                    w=[];p=[origin];rot=parentrot
                    for j in range(3):
                        rot=rot@u[j];w.append(rot);p.append(p[-1]+rot@offsets[j])
                    log=Rotation.from_matrix(desired[:3].transpose(0,2,1)@u).as_rotvec()
                    grad=np.concatenate([jr(delta[j]).T@(2*log[j]) for j in range(3)])
                    jac=np.concatenate([np.cross(w[j].T,p[-1]-p[j]).T@jr(delta[j])/length for j in range(3)],axis=1)
                    return float(np.sum(log**2)),grad,(p[-1]-point)/length,jac,u
                initial=C@kl[frame,nodes[:3]]@C.T
                x0=Rotation.from_matrix(ref[:3].transpose(0,2,1)@initial).as_rotvec().ravel()
                assert np.max(np.abs(x0))<=np.pi/2 and np.linalg.norm(evaluate(x0)[2])*length<=1e-9
                sol=minimize(lambda x:evaluate(x)[0],x0,jac=lambda x:evaluate(x)[1],method='SLSQP',
                    bounds=[(-np.pi/2,np.pi/2)]*9,constraints=[dict(type='eq',fun=lambda x:evaluate(x)[2],jac=lambda x:evaluate(x)[3])],
                    options=dict(maxiter=48,ftol=1e-12,disp=False))
                end=evaluate(sol.x);pe=float(np.linalg.norm(end[2])*length)
                solves.append(dict(side=side,frame=frame,success=bool(sol.success),iterations=int(sol.nit),position_m=pe))
                assert sol.success and pe<=1e-9,sol.message
                up=np.concatenate((end[4],desired[3:4]))
                new['position_only'][frame,ids]=Rotation.from_matrix(C.T@up@C).as_rotvec()
                prefixes=[];rot=np.eye(3)
                for j in range(4):rot=rot@desired[j];prefixes.append(rot)
                target=parentrot.T@rc[1][frame,nodes[-1]]
                d=Rotation.from_matrix(target@prefixes[-1].T).as_rotvec()
                corrected=[Rotation.from_rotvec((j+1)*d/4).as_matrix()@prefixes[j] for j in range(4)]
                full=np.array([corrected[0]]+[corrected[j-1].T@corrected[j] for j in range(1,4)])
                errors=Rotation.from_matrix(desired.transpose(0,2,1)@full).magnitude()
                assert np.max(np.abs(errors-np.linalg.norm(d)/4))<1e-10
                assert np.max(np.abs(parentrot@corrected[-1]-rc[1][frame,nodes[-1]]))<1e-10
                orientation_checks.append(dict(side=side,frame=frame,constructed_objective=float(np.sum(errors**2)),lower_bound=float(np.sum(d**2)/4)))
                new['orientation_only'][frame,ids]=Rotation.from_matrix(C.T@full@C).as_rotvec()
        outputs={};active=[3*names.index(s+n)+k for s in ('L','R') for n in ('Shoulder','Arm','Arm1','Hand') for k in range(3)]
        protected=np.setdiff1d(np.arange(192),active)
        for track,a in new.items():
            output=A.astype(np.float64);output[:,active]=((a.reshape(60,141)-mean)/std)[:,active]
            assert np.array_equal(output[:,protected],R[:,protected])
            _,w,p=fk((output[:,:141]*std+mean).reshape(60,47,3),source)
            checks={}
            for side in ('L','R'):
                hand=source['joint_nodes'][names.index(side+'Hand')]
                pe=float(np.linalg.norm(p[:,hand]-rc[2][:,hand],axis=-1).max())
                re=float(Rotation.from_matrix(rc[1][:,hand].transpose(0,2,1)@w[:,hand]).magnitude().max())
                assert pe<=1e-9 if track=='position_only' else re<=1e-9
                checks[side]=dict(max_position_to_R_m=pe,max_orientation_to_R_rad=re)
            path=OUT/(track+'_v1.npz');np.savez_compressed(path,offline_committed=output)
            outputs[track]=dict(binding=binding(path),readback=checks)
        for b in inputs:budget();verified(b)
        assert 'torch' not in sys.modules
        save('generation_result_v1.json',dict(status='TWO_PARTIAL_CONSTRAINT_ABLATIONS_COMPLETE_NOT_REPAIR_CANDIDATES',
            identity=case['identity'],outputs=outputs,position_solves=solves,orientation_constructive_checks=orientation_checks,
            CPU_seconds=time.monotonic()-started,labels=0,new_models=0,AD=0,updates=0,queued_actions=[]))
        print(json.dumps(dict(status='FACTOR_OUTPUTS_COMPLETE',outputs=outputs,seconds=time.monotonic()-started)))
    except Exception as exc:
        save('failure_v1.json',dict(status='FACTOR_ABLATION_STOP',error=repr(exc),solves=solves,labels=0,queued_actions=[]));raise


def score():
    assert (PANEL/'generation_result_v1.json').exists() and (OUT/'independent_readback_v1.json').exists(), 'Whole panel generation and independent case audit before any score'
    import numpy as np
    from utils.c010_es_bound_inputs import BoundInputs
    from utils.c010_arm_screen_metrics import produce
    from utils.c010_es_control_evaluation import _core,_costs
    assert not (OUT/'failure_v1.json').exists() and not (OUT/'scoring_result_v1.json').exists()
    generation=read(OUT/'generation_result_v1.json');plan=read(OUT/'plan_v1.json')
    for b in plan['input_bindings']:verified(b)
    for o in generation['outputs'].values():verified(o['binding'])
    receipts=[];reader=BoundInputs(read(RUN/'enabled_protocol_v1.json'),check_budget=lambda:None,read_receipt=receipts.append)
    label=reader.development_label(generation['identity']);case=read(RUN/'actual_run/generation_result_v1.json')['cases'][CASE_INDEX]
    controls=read(RUN/f'actual_run/case_{CASE_INDEX:02d}_metrics_v1.json')['tracks']
    saved=dict(R=controls['reference'],A=controls['composite'],K=read(FINITE/f'case_{CASE_INDEX:02d}_metrics_v1.json')['metrics'])
    identity=generation['identity'];clip,seed=identity['clip'],identity['seed'];metrics={};comparisons={}
    for track,out in generation['outputs'].items():
        with np.load(io.BytesIO(verified(out['binding'])),allow_pickle=False) as z:P=z['offline_committed']
        m=produce(P,label['target'],label['statistics'],label['source'],conditions_sha256=case['conditions_sha256'],noise_sha256=case['noise_sha256'])
        assert m['target_sha256']==saved['R']['target_sha256'];metrics[track]=m;comparisons[track]={}
        for name,control in saved.items():
            rows={(clip,seed):dict(baseline=control,candidate=m,protected_values_equal=True)}
            regressions,differences=_costs(rows,'baseline','candidate')
            comparisons[track][name]=dict(core_readout=_core(rows,[clip],{clip:[seed]}),regressions=regressions,all_cost_differences=differences)
    assert reader.payload_reads==1
    save('scoring_result_v1.json',dict(status='PARTIAL_CONSTRAINT_FACTOR_READOUT_NO_REPAIR_ADMISSION',identity=identity,
        metrics=metrics,comparisons=comparisons,labels=1,new_metric_records=2,old_full_rescores=0,
        never_promote_partial_protection=True,new_models=0,model_parameter_updates=0,queued_actions=[]))
    print(json.dumps(dict(status='FACTOR_READOUT_COMPLETE',core_vs_R={t:c['R']['core_readout'] for t,c in comparisons.items()})))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['generate','score'],required=True)
    p.add_argument('--case-index',type=int,required=True,choices=range(1,16))
    args=p.parse_args();CASE_INDEX=args.case_index;OUT=PANEL/f'case_{CASE_INDEX:02d}'
    (generate if args.mode=='generate' else score)()
