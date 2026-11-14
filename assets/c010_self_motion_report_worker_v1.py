"""CPU-only missing report fields, using existing physical/support definitions."""
from pathlib import Path
import argparse
import json
import math
import os
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets import report_c010_automatic_evaluation_v1 as common


def rms_pair(prediction_energy,target_energy):
    common.require(all(type(v) in (float,int) and math.isfinite(v) and v>=0 for v in (prediction_energy,target_energy)), 'Finite nonnegative self energies')
    p,t=math.sqrt(prediction_energy),math.sqrt(target_energy)
    return dict(prediction_energy=prediction_energy,target_energy=target_energy,prediction_RMS=p,target_RMS=t,
                RMS_ratio=None if t<=1e-12 else p/t,reference_near_numerical_zero=t<=1e-12)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True)
    args=parser.parse_args();plan=common.read(args.plan);out=args.plan.parent
    common.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and sys.flags.isolated==sys.flags.no_site==1,'Isolated CPU-only child')
    inputs=plan['input_bindings'];allowed={(ROOT/b['path']).resolve() for b in inputs if b['path'].endswith('.npz')}
    def audit(event,args):
        common.require(event not in ('subprocess.Popen','socket.__new__'),'No worker children/network')
        if event=='import':common.require(args[0].split('.')[0] not in ('models','trainers'),'No model/trainer import')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(args[0])).resolve();suffix=path.suffix.lower()
            common.require(suffix not in ('.pt','.pth','.bin','.tar','.npy','.lmdb'),'No weights or loose/raw arrays')
            if suffix=='.npz':common.require(path in allowed,'Only frozen existing output and scoring bank')
    sys.addaudithook(audit)
    for b in inputs:common.require(common.bind(ROOT/b['path'])==b,'Frozen report input '+b['path'])
    from assets.worker_platform_cache_e390_v1 import install
    install(common.read(ROOT/plan['platform_binding']['path'])['actual_metadata'],common.require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np, torch, psutil
    from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves
    route_dataset_leaves()
    from utils.rollout_objectives import _physical,_temporal,_groups,rollout_support,CANONICAL_SPINE_NECK_141_JOINTS
    from scipy.spatial.transform import Rotation
    from assets.c010_known_expression_pair_protocol_v1 import capture_contract
    torch.set_num_threads(1);torch.set_grad_enabled(False)
    start=time.monotonic();process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        common.require(time.monotonic()-start<50 and peak<2<<30,'CPU50s/2GiB cooperative bounds')
        common.require(not (out/'STOP.json').exists(),'REPORT_STOP')
        common.require(not torch.cuda.is_initialized() and not any(k.split('.')[0] in ('models','trainers') for k in sys.modules),'No model or CUDA initialization')
    def near(x,y):return abs(x-y)<=1e-8+1e-7*abs(y)
    with np.load(ROOT/plan['scoring_bank']['path'],allow_pickle=False) as archive:
        bank={k:archive[k].copy() for k in archive.files}
    stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
    gestures,faces=_groups(CANONICAL_SPINE_NECK_141_JOINTS)
    supports={order:rollout_support('cold_start',order) for order in (1,2,3)}
    tests=[]
    common.require(rms_pair(0.,0.)['RMS_ratio'] is None,'Zero denominator must not become perfect score');tests.append('zero energy remains unresolved')
    u=np.array([1.,-2.,3.]);v=-u
    P=float(np.mean(u*u));T=float(np.mean(v*v));E=float(np.mean((u-v)**2))
    common.require(rms_pair(P,T)['RMS_ratio']==1 and E>0,'Self energy differs from paired error');tests.append('equal self energy with opposite phase is not zero error')
    common.require(rms_pair(P,P)['prediction_RMS']>0 and float(np.mean((u-u)**2))==0,'Matching moving signal is not motionless');tests.append('zero matching error can have nonzero self motion')
    common.require(rms_pair(.25*P,P)['RMS_ratio']==.5,'Amplitude scaling is not quality admission');tests.append('half-amplitude reports half RMS without a pass verdict')
    common.require(rms_pair(1.,1e-30)['RMS_ratio'] is None,'Near-static ratio must be unresolved');tests.append('near-static reference retains absolute energies without ratio')
    rows=[];parity_checks=0;max_geometry_difference=0.
    for capture in plan['captures']:
        budget()
        with np.load(ROOT/capture['binding']['path'],allow_pickle=False) as archive:
            arrays={k:archive[k] for k in archive.files}
        capture_contract(arrays)
        for index in range(8):
            prediction=arrays['committed'][index:index+1].astype(np.float64)
            target=bank['gt_normalized'][index:index+1,:60].astype(np.float64)
            score_binding=next(b for b in plan['terminal_scores'] if b['recipe']==capture['recipe'] and b['seed']==capture['seed'] and b['source_index']==index)['binding']
            score=common.read(ROOT/score_binding['path'])
            rp,fp=_physical(torch.from_numpy(prediction),**stats);rt,ft=_physical(torch.from_numpy(target),**stats)
            ag,af=_temporal(rp,fp,1/15);tg,tf=_temporal(rt,ft,1/15)
            # Independent SciPy body-log vectors and explicit time differences,
            # preserving the original non-transported local-coordinate convention.
            for raw,terms in ((prediction,ag),(target,tg)):
                aa=(raw[0,:,:141]*np.maximum(bank['aa_std'].astype(np.float64),.01)+bank['aa_mean']).reshape(60,47,3)
                matrices=Rotation.from_rotvec(aa.reshape(-1,3)).as_matrix().reshape(60,47,3,3)
                rel=np.swapaxes(matrices[:-1],-1,-2)@matrices[1:]
                independent=[Rotation.from_matrix(rel.reshape(-1,3,3)).as_rotvec().reshape(1,59,47,3)*15]
                for unused in range(2):independent.append(np.diff(independent[-1],axis=1)*15)
                for genuine,other in zip(terms,independent):
                    actual=genuine.numpy();delta=float(np.max(np.abs(actual-other)))
                    max_geometry_difference=max(max_geometry_difference,delta)
                    common.require(np.allclose(actual,other,atol=1e-8,rtol=1e-7),'Independent body-log derivative parity')
            measurements={}
            for family,ps,ts,groups in (('gesture',ag,tg,gestures),('face',af[1:],tf[1:],faces)):
                for order,(pred,truth) in enumerate(zip(ps,ts),1):
                    support=supports[order]
                    for region,mask in support['masks'].items():
                        for group,ids in groups.items():
                            budget();u=pred[:,mask][:,:,ids];v=truth[:,mask][:,:,ids]
                            P=float((u.square().sum(-1) if family=='gesture' else u.square()).mean())
                            T=float((v.square().sum(-1) if family=='gesture' else v.square()).mean())
                            E=float(((u-v).square().sum(-1) if family=='gesture' else (u-v).square()).mean())
                            component=family+'_'+('velocity','acceleration','jerk')[order-1]
                            key=f'{component}/{region}/{group}'
                            common.require(near(E,score['native173']['component_mse/'+key]),'Cached paired-error parity; not a new gate')
                            parity_checks+=1
                            measurements[key]=dict(**rms_pair(P,T),unit=('rad' if family=='gesture' else 'coefficient')+'/s^'+str(order),
                                committed_endpoints=support['endpoints'][mask].tolist(),endpoint_count=int(mask.sum()),
                                old_target_error_reference=score['native173']['component_mse/'+key])
            rows.append(dict(recipe=capture['recipe'],step=240,seed=capture['seed'],source_index=index,clip=score['clip'],
                source_role='EXPOSED_DEVELOPMENT',measurements=measurements,old_score_binding=score_binding,
                existing_amplitude=score['original_metrics']['full_unit_amplitude']))
    expected={(recipe,seed,index) for recipe in ('zero','velocity','x0') for seed in (144123,244123) for index in range(8)}
    common.require(len(rows)==48 and {(r['recipe'],r['seed'],r['source_index']) for r in rows}==expected,'Complete fixed48 terminal cases')
    summaries=[]
    for recipe in ('zero','velocity','x0'):
        subset=[r for r in rows if r['recipe']==recipe]
        measurements={}
        for key in subset[0]['measurements']:
            by_source=[]
            for index in range(8):
                values=[r['measurements'][key] for r in subset if r['source_index']==index]
                common.require(len(values)==2 and values[0]['target_energy']==values[1]['target_energy'],'Two seeds nested in one GT source')
                by_source.append(rms_pair(math.fsum(v['prediction_energy'] for v in values)/2,values[0]['target_energy']))
            pooled=rms_pair(math.fsum(v['prediction_energy'] for v in by_source)/8,math.fsum(v['target_energy'] for v in by_source)/8)
            measurements[key]=dict(**pooled,unit=subset[0]['measurements'][key]['unit'],sources=by_source,
                source_means_numerically_above_GT=sum(v['prediction_energy']>v['target_energy'] for v in by_source))
        summaries.append(dict(recipe=recipe,step=240,source_count=8,nested_seed_count=2,measurements=measurements))
    for b in inputs:common.require(common.bind(ROOT/b['path'])==b,'Old input unchanged after computation')
    budget()
    common.save(out/'physical_self_motion_v1.json',dict(status='EXISTING_OUTPUT_SELF_MOTION_REPORT_FIELDS',cases=rows,summaries=summaries,
        definition='Existing preceding-body SO3 log velocity; acceleration/jerk difference its components without parallel transport. RMS gesture uses vector norm; RMS face uses coefficient mean. No new quality threshold.',
        aggregation='Mean two seed energies within each source; equal mean eight source energies; then square root. Ratio of those pooled RMS values. Not mean of per-case ratios.',
        numerical_reference_floor=1e-12,unit_kind='cold_start',dt=1/15,committed_frames=60,seams=[30,40,50],
        model_calls=0,GPU_calls=0,optimizer_updates=0,new_motion_samples=0,new_quality_gate=False,
        subjective_naturalness='NOT_MEASURED',self_motion_is_not_unwanted_jitter=True,mechanism_research_claim=False))
    common.save(out/'CPU_sidecar_receipt_v1.json',dict(status='PASS_CPU_SELF_MOTION_REPORT',case_count=48,fields_per_case=72,
        paired_error_parity_checks=parity_checks,independent_geometry_comparisons=96,maximum_derivative_element_difference=max_geometry_difference,
        synthetic_semantic_checks=tests,source_and_output_bindings_unchanged=True,CPU_seconds=time.monotonic()-start,
        peak_RSS_bytes=peak,CUDA_initialized=False,model_calls=0,optimizer_updates=0,
        input_bindings=inputs,sidecar_binding=common.bind(out/'physical_self_motion_v1.json')))


if __name__=='__main__':main()
