"""Fixed bilateral saved-case Armijo/retraction pilot and separated CPU cost readout."""
import argparse
import io
import json
import os
from pathlib import Path
import sys
import time
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets.repair_c010_reference_hand_pose_finite_v1 import RUN,OUT as FINITE,context,read,binding,verified
OUT=ROOT/'logs/c010_bounded_temporal_backtracking_CPU_20261031'


def save(name,v):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)


def generate():
    assert not OUT.exists(),'Exclusive bounded algorithm pilot; no restart'
    import numpy as np
    import psutil
    import torch
    from scipy.linalg import lstsq
    from scipy.spatial.transform import Rotation
    from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves
    route_dataset_leaves()
    from utils.c010_saved_motion_constraints_v1 import MotionProblem,scalar_readback
    torch.set_num_threads(1);torch.set_default_dtype(torch.float64)
    start=time.monotonic();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,psutil.Process().memory_info().rss)
        assert time.monotonic()-start<180 and peak<1<<30,'CPU180s/RSS1GiB'
    gen,sources,headers,names,stats,mean,std,fk,C=context();case=gen['cases'][0]
    kc=read(FINITE/'generation_result_v1.json')['cases'][0];assert kc['identity']==case['identity']
    inputs=[binding(p) for p in (Path(__file__),ROOT/'utils/c010_saved_motion_constraints_v1.py',
        ROOT/'datasets/rotation_converter.py',ROOT/'assets/repair_c010_reference_hand_pose_finite_v1.py',
        ROOT/'assets/verify_c010_amplitude_matched_temporal_v1.py',RUN/'enabled_protocol_v1.json',
        FINITE/'generation_result_v1.json',FINITE/'case_00_metrics_v1.json',RUN/'actual_run/case_00_metrics_v1.json',
        ROOT/'utils/c010_arm_screen_metrics.py',ROOT/'utils/c010_es_control_evaluation.py')]
    inputs+=list(stats.values())+[case['arrays_binding'],kc['output']]
    for b in inputs:budget();verified(b)
    OUT.mkdir()
    save('plan_v1.json',dict(status='ONE_FIXED_BILATERAL_ARMIJO_RETRACTION_AND_ORIGINAL_COST_READOUT',
        identity=case['identity'],case_index=0,sides=['L','R'],input_bindings=inputs,
        start='saved K, independently both sides; no reuse of earlier accepted/failed endpoints',
        unchanged_problem='same540 coordinates per side, full jerk,28 K amplitude-square equalities, R hand SE3 and distance-to-A<=R budget',
        algorithm=dict(outer_steps_per_side=4,initial_max_component_radians=.01,
            step_factors=[1,.5,.25,.125,.0625,.03125],max_trials_per_step=6,
            acceptance='first feasible restored point satisfying Armijo f_new <= f_old +1e-4 *g.dot(scaled_tangent)',
            retraction_corrections_per_trial=6,least_squares='gelsy/rcond1e-12',
            stop='no acceptable trial => whole generation stop; no further steps/cases or budget extension',
            no_quality_based_trial_selection=True),
        acceptance=dict(position_m=1e-9,orientation_rad=1e-9,amplitude_squared_rad2=1e-8,
            normalized_pose_budget_slack=-1e-8,chart_bound='pi/2',all8_steps_required=True),
        checks='new engine original K energies versus bound saved metrics, targets versus old fixed pilot; actual finite conditions; independent quaternion auditor',
        scoring='separate process after complete generation exits and independent audit; one original opened development label, new endpoint only',
        scoring_controls='reuse original R,A,K metrics;289 original costs and five core readouts for this case only',
        quality='single-case diagnostic, not full16 bank pass or default admission',
        CPU_seconds=180,RSS_bytes=1<<30,scoring_CPU_seconds=120,scoring_RSS_bytes=1<<30,
        output_bytes=8<<20,new_models=0,new_fields=0,model_AD=0,motion_coordinate_AD=True,
        model_parameter_updates=0,generation_labels=0,scoring_labels_max=1,default_change=False,queued_actions=[]))
    with np.load(io.BytesIO(verified(case['arrays_binding'])),allow_pickle=False) as z:R,A=(z[t+'_committed'][0] for t in ('reference','composite'))
    with np.load(io.BytesIO(verified(kc['output'])),allow_pickle=False) as z:K=z['repaired_committed']
    aa=[(x[:,:141].astype(np.float64)*std+mean).reshape(60,47,3) for x in (R,A,K)]
    source=sources[case['identity']['clip']];captures=[fk(a,source) for a in aa]
    newaa=aa[2].copy();tracks=[];readback={};oldK=read(FINITE/'case_00_metrics_v1.json')['metrics']
    try:
        for side in ('L','R'):
            problem=MotionProblem(side,source=source,names=names,C=C,captures=captures)
            x=problem.x0.copy();_,_,initial=problem.constraints(x,False);assert problem.feasible(initial)
            expected=oldK['self_motion']['gesture_jerk/full/'+('left_arm' if side=='L' else 'right_arm')]['prediction_energy']
            assert np.isclose(problem.base,expected,rtol=1e-10)
            side_steps=[]
            for step in range(1,5):
                budget();_,J,state=problem.constraints(x);f,g=problem.objective(x)
                lam,_,_,_=lstsq(J.T,g,cond=1e-12,lapack_driver='gelsy')
                tangent=g-J.T@lam;assert np.isfinite(tangent).all() and np.max(np.abs(tangent))>1e-14
                d=-tangent*(.01/np.max(np.abs(tangent)));assert np.max(np.abs(J@d))<1e-8
                trials=[];accepted=False
                for attempt in range(6):
                    budget();factor=2.**(-attempt);trial=x+factor*d;restoration=[]
                    for correction in range(7):
                        budget();res,jac,st=problem.constraints(trial,with_jac=(correction<6))
                        restoration.append(dict(index=correction,**st))
                        if problem.feasible(st) or correction==6:break
                        dx,_,_,_=lstsq(jac,-res,cond=1e-12,lapack_driver='gelsy')
                        assert np.isfinite(dx).all();trial+=dx
                    newf=problem.objective(trial,False);limit=f+1e-4*float(g@(factor*d))
                    accepted=problem.feasible(st) and newf<=limit
                    trials.append(dict(attempt=attempt+1,factor=factor,restoration=restoration,
                        energy_ratio_K=newf,armijo_limit=limit,accepted=bool(accepted)))
                    if accepted:break
                receipt=dict(side=side,step=step,before_energy_ratio_K=f,trials=trials,accepted=bool(accepted))
                save(f'{side}_step_{step:02d}_receipt_v1.json',receipt);side_steps.append(receipt)
                assert accepted,'Bounded Armijo trials exhausted; no restart'
                x=trial
                print(json.dumps(dict(side=side,step=step,trial_count=len(trials),energy_ratio_K=newf,
                    seconds=round(time.monotonic()-start,3))),flush=True)
            newaa[:,problem.ids]=problem.physical(x)
            amps,energies=scalar_readback(newaa[:,problem.ids],problem.spans)
            amp0,initialenergy=scalar_readback(aa[2][:,problem.ids],problem.spans)
            assert np.max(np.abs(amps-amp0))<=1e-8
            assert np.isclose(energies['full']/initialenergy['full'],newf,rtol=1e-10)
            readback[side]=dict(K_energies=initialenergy,pilot_energies=energies,
                max_amplitude_squared_error=float(np.max(np.abs(amps-amp0))),
                RMS_reduction_from_K={g:1-np.sqrt(energies[g]/initialenergy[g]) for g in energies})
            tracks.append(dict(side=side,steps=side_steps,final_constraints=st))
        output=K.copy();active=[3*names.index(s+n)+k for s in ('L','R') for n in ('Shoulder','Arm','Arm1','Hand') for k in range(3)]
        protected=np.setdiff1d(np.arange(192),active)
        output[:,active]=((newaa.reshape(60,141)-mean)/std)[:,active]
        assert np.array_equal(output[:,protected],K[:,protected])
        _,world,pos=fk((output[:,:141]*std+mean).reshape(60,47,3),source)
        for side in ('L','R'):
            hand=source['joint_nodes'][names.index(side+'Hand')]
            pe=float(np.linalg.norm(pos[:,hand]-captures[0][2][:,hand],axis=-1).max())
            re=float(Rotation.from_matrix(captures[0][1][:,hand].swapaxes(-1,-2)@world[:,hand]).magnitude().max())
            assert pe<=1e-9 and re<=1e-9
            readback[side].update(max_position_m=pe,max_orientation_rad=re)
        path=OUT/'case_00_bilateral_v1.npz';np.savez_compressed(path,offline_committed=output)
        for b in inputs:budget();verified(b)
        assert not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules)
        save('result_v1.json',dict(status='FIXED_BILATERAL_ARMIJO_FINITE_COMPLETE_NOT_JOINT_QUALITY',identity=case['identity'],
            solvers=tracks,independent_SciPy_readback=readback,output=binding(path),
            CPU_seconds=time.monotonic()-start,peak_RSS_bytes=peak,labels=0,new_models=0,
            model_parameter_updates=0,model_AD=0,motion_coordinate_AD=True,full_rescores=0,queued_actions=[]))
    except Exception as exc:
        save('failure_v1.json',dict(status='BOUNDED_BILATERAL_ARMIJO_STOP',error=repr(exc),completed_sides=tracks,
            CPU_seconds=time.monotonic()-start,labels=0,new_models=0,model_parameter_updates=0,queued_actions=[]))
        raise


def score():
    import numpy as np
    import psutil
    from utils.c010_es_bound_inputs import BoundInputs
    from utils.c010_arm_screen_metrics import produce
    from utils.c010_es_control_evaluation import _core,_costs
    assert not (OUT/'failure_v1.json').exists() and not (OUT/'quality_readout_v1.json').exists()
    plan=read(OUT/'plan_v1.json');result=read(OUT/'result_v1.json');audit=read(OUT/'independent_readback_v1.json')
    assert audit['status']=='FIXED_PILOT_QUATERNION_READBACK_PASS' and len(result['solvers'])==2
    for b in plan['input_bindings']:verified(b)
    start=time.monotonic()
    def budget():assert time.monotonic()-start<120 and psutil.Process().memory_info().rss<1<<30
    receipts=[];reader=BoundInputs(read(RUN/'enabled_protocol_v1.json'),check_budget=budget,read_receipt=receipts.append)
    identity=result['identity'];case=read(RUN/'actual_run/generation_result_v1.json')['cases'][0]
    assert case['identity']==identity==plan['identity']
    with np.load(io.BytesIO(verified(result['output'])),allow_pickle=False) as z:P=z['offline_committed']
    # Only this already-opened label, after complete generation and independent audit.
    label=reader.development_label(identity)
    metrics=produce(P,label['target'],label['statistics'],label['source'],
        conditions_sha256=case['conditions_sha256'],noise_sha256=case['noise_sha256'])
    save('case_00_metrics_v1.json',dict(identity=identity,track='offline_bilateral_Armijo',metrics=metrics))
    original=read(RUN/'actual_run/case_00_metrics_v1.json')['tracks']
    controls=dict(R=original['reference'],A=original['composite'],K=read(FINITE/'case_00_metrics_v1.json')['metrics'])
    comparisons={};costs={};clip=identity['clip'];seed=identity['seed']
    for name,control in controls.items():
        assert control['target_sha256']==metrics['target_sha256']
        rows={(clip,seed):dict(baseline=control,candidate=metrics,protected_values_equal=True)}
        core=_core(rows,[clip],{clip:[seed]});reg,diff=_costs(rows,'baseline','candidate');assert len(diff)==289
        comparisons[name]=dict(core=core,regressions=len(reg),improved=sum(d['delta']<0 for d in diff),
            exact_equal=sum(d['delta']==0 for d in diff),
            by_profile={p:sum(d['delta']>0 for d in diff if d['metric'].startswith(p+'/')) for p in ('native173','segment_errors','world_hand_errors')})
        costs[name]=dict(regressions=reg,all_cost_differences=diff)
    save('all_single_case_cost_differences_v1.json',costs)
    status='SINGLE_CASE_JOINT_COST_STOP' if comparisons['R']['regressions'] or not all(c['passed'] for c in comparisons['R']['core']) else 'SINGLE_CASE_READOUT_NO_FULL_BANK_ADMISSION'
    budget();assert reader.payload_reads==1
    save('quality_readout_v1.json',dict(status=status,scope='one fixed source/seed, not full16 bank',identity=identity,
        comparisons=comparisons,label_receipts=receipts,labels=1,new_candidate_scores=1,old_score_recomputations=0,
        new_models=0,model_parameter_updates=0,naturalness='NOT_MEASURED',default_change=False,
        CPU_seconds=time.monotonic()-start,queued_actions=[]))
    print(json.dumps(dict(status=status,comparisons=comparisons),ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['generate','score'],required=True)
    (generate if p.parse_args().mode=='generate' else score)()
