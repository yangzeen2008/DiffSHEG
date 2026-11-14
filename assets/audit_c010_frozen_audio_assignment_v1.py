"""Frozen-output same-speaker assignment audit; no retrieval, generation or training."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets import report_c010_automatic_evaluation_v1 as p
PREVIOUS=ROOT/'logs/c010_reference_retrieval_baseline_20261024_r3'


def assignments(pairs,count):
    result=[]
    for bits in range(1<<len(pairs)):
        donor=list(range(count))
        for j,pair in enumerate(pairs):
            if bits&(1<<j):
                a,b=pair['source_indices'];donor[a],donor[b]=donor[b],donor[a]
        p.require(sorted(donor)==list(range(count)),'Permutation must preserve all source trajectories')
        result.append(dict(mask=bits,donor_indices=donor))
    return result


def reference_rows(pairs,identity,swapped):
    """Exact descriptive reference, never a randomization p value or quality gate."""
    permutations=assignments(pairs,len(identity));result={}
    for field in ('pose_RMS_radians','face_RMSE_coefficients'):
        totals=[]
        for permutation in permutations:
            values=[identity[i][field] if donor==i else swapped[i][field] for i,donor in enumerate(permutation['donor_indices'])]
            totals.append(dict(mask=permutation['mask'],source_mean=math.fsum(values)/len(values)))
        observed=totals[0]['source_mean'];all_swap=totals[-1]['source_mean']
        better=sum(row['source_mean']<observed for row in totals)
        equal=sum(row['source_mean']==observed for row in totals)
        result[field]=dict(identity_mean=observed,all_swapped_mean=all_swap,
            identity_relative_to_all_swapped=None if all_swap==0 else observed/all_swap-1,
            reference_rank_min=better+1,reference_rank_max=better+equal,
            reference_at_least_as_low_count=better+equal,reference_total=len(totals),
            descriptive_tail_fraction=(better+equal)/len(totals),not_a_randomization_p_value=True,
            source_identity_lower=sum(identity[i][field]<swapped[i][field] for i in range(len(identity))),
            source_identity_higher=sum(identity[i][field]>swapped[i][field] for i in range(len(identity))),
            speaker_pairs=[dict(speaker=pair['speaker'],source_indices=pair['source_indices'],
                identity_mean=math.fsum(identity[i][field] for i in pair['source_indices'])/2,
                swapped_mean=math.fsum(swapped[i][field] for i in pair['source_indices'])/2,
                identity_lower=math.fsum(identity[i][field] for i in pair['source_indices'])<math.fsum(swapped[i][field] for i in pair['source_indices'])) for pair in pairs],
            all16_reference_values=totals)
    return result


def worker(plan_path):
    plan=p.read(plan_path);out=plan_path.parent
    p.require(sys.flags.isolated==sys.flags.no_site==1 and os.environ.get('CUDA_VISIBLE_DEVICES')=='','Isolated CPU worker')
    allowed={(ROOT/b['path']).resolve() for b in [plan['scoring_bank']]+[r['binding'] for r in plan['captures']]}
    def audit(event,args):
        p.require(event not in ('subprocess.Popen','socket.__new__'),'No worker network/children')
        if event=='import':p.require(args[0].split('.')[0] not in ('models','trainers'),'No model/trainer imports')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(args[0])).resolve();suffix=path.suffix.lower()
            p.require(suffix not in ('.pt','.pth','.bin','.tar','.npy','.lmdb'),'No weights/raw cache')
            if suffix=='.npz':
                writing=(isinstance(args[1],str) and any(c in args[1] for c in ('w','x','+'))) or (args[1] is None and bool(args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)))
                p.require(not writing and path in allowed,'Read-only frozen captures/scoring bank; no library or query features')
    sys.addaudithook(audit)
    for b in plan['input_bindings']:p.require(p.bind(ROOT/b['path'])==b,'Frozen input '+b['path'])
    from assets.worker_platform_cache_e390_v1 import install
    install(p.read(ROOT/plan['platform_binding']['path'])['actual_metadata'],p.require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,torch,psutil
    from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves
    route_dataset_leaves()
    from scipy.spatial.transform import Rotation
    from utils.rollout_objectives import compute_rollout_objectives
    from assets.experimental_rollout_pair_quality_v1 import profile
    from assets.saved_output_proxy_e433_v1 import primitive_values
    from assets.c010_known_expression_pair_runtime_v2 import score_function,require
    from assets.c010_known_expression_pair_protocol_v1 import capture_contract
    torch.set_num_threads(1);torch.set_grad_enabled(False)
    began=time.monotonic();process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        p.require(time.monotonic()-began<50 and peak<2<<30 and not (out/'STOP.json').exists(),'CPU50s/2GiB/STOP bounds')
        p.require(not torch.cuda.is_initialized() and not any(k.split('.')[0] in ('models','trainers') for k in sys.modules),'No model or GPU')
    permutations=assignments(plan['speaker_pairs'],8);mapping=permutations[-1]['donor_indices']
    p.require(len(permutations)==16 and mapping!=list(range(8)),'Four fixed two-source speaker groups')
    for perm in permutations:
        p.require(all(perm['donor_indices'][perm['donor_indices'][i]]==i for i in range(8)),'Swaps are involutions')
        p.require(all(plan['monitor_sources'][i]['speaker_bank_value']==plan['monitor_sources'][j]['speaker_bank_value'] for i,j in enumerate(perm['donor_indices'])),'Speaker identity preserved')
    synthetic_identity=[dict(pose_RMS_radians=0.,face_RMSE_coefficients=0.) for unused in range(8)]
    synthetic_swap=[dict(pose_RMS_radians=1.,face_RMSE_coefficients=1.) for unused in range(8)]
    test=reference_rows(plan['speaker_pairs'],synthetic_identity,synthetic_swap)
    p.require(test['pose_RMS_radians']['descriptive_tail_fraction']==1/16,'Finite best-rank resolution')
    tie=reference_rows(plan['speaker_pairs'],synthetic_swap,synthetic_swap)
    p.require(tie['face_RMSE_coefficients']['descriptive_tail_fraction']==1.,'Query-independent output has no assignment evidence')
    arrays={}
    for capture in plan['captures']:
        with np.load(ROOT/capture['binding']['path'],allow_pickle=False) as archive:
            arrays[capture['method']]={k:archive[k].copy() for k in archive.files}
        capture_contract(arrays[capture['method']])
    control=arrays['speaker_only_medoid']
    p.require(all(v.tobytes()==v[mapping].tobytes() for v in control.values()),'Speaker-only control is byte invariant under same-speaker swaps')
    frozen=arrays['audio_nearest'];swapped_arrays={k:v[mapping].copy() for k,v in frozen.items()}
    capture_contract(swapped_arrays)
    for key in frozen:
        p.require(sorted(hashlib.sha256(row.tobytes()).hexdigest() for row in frozen[key])==sorted(hashlib.sha256(row.tobytes()).hexdigest() for row in swapped_arrays[key]),'All raw trajectory marginals unchanged')
    with np.load(ROOT/plan['scoring_bank']['path'],allow_pickle=False) as archive:bank={k:archive[k].copy() for k in archive.files}
    topology=p.read(ROOT/plan['topology_binding']['path']);scorer,unused=score_function()
    swapped=[];score_bindings=[]
    for index,source in enumerate(plan['monitor_sources']):
        budget()
        row=scorer(swapped_arrays,index,bank,source,dict(recipe='frozen_same_speaker_wrong_audio_assignment',step=None,seed=None),
                   plan['numeric_contract'],budget,np,torch,Rotation,compute_rollout_objectives,profile,primitive_values,
                   type('Guards',(),{'require':staticmethod(require)}),topology)
        row.update(donor_query_source_index=mapping[index],original_output_binding=next(r['binding'] for r in plan['captures'] if r['method']=='audio_nearest'),
                   assignment_control_only=True,new_trajectory=False)
        path=out/f'wrong_assignment_source{index}_score_v1.json';p.save(path,row);score_bindings.append(p.bind(path));swapped.append(row)
    identity=[p.read(ROOT/b['path']) for b in plan['identity_scores']]
    p.require([r['source_index'] for r in identity]==list(range(8)),'Exact original identity score order')
    result=reference_rows(plan['speaker_pairs'],identity,swapped)
    native=[]
    for i,(a,b) in enumerate(zip(identity,swapped)):
        p.require(a['clip']==b['clip'] and a['definition']==b['definition'] and a['support']==b['support'],'Same target and genuine metric support')
        native.append(dict(source_index=i,clip=a['clip'],donor_query_source_index=mapping[i],
            identity_minus_wrong173={k:a['native173'][k]-b['native173'][k] for k in a['native173']}))
    # Reassigning a fixed multiset leaves pooled prediction self energy invariant.
    maximum_energy_residual=0.
    for key in identity[0]['self_motion72']:
        expected=math.fsum(r['self_motion72'][key]['prediction_energy'] for r in identity)/8
        for perm in permutations:
            actual=math.fsum(identity[j]['self_motion72'][key]['prediction_energy'] for j in perm['donor_indices'])/8
            maximum_energy_residual=max(maximum_energy_residual,abs(actual-expected))
    p.require(maximum_energy_residual==0.,'No pooled self-motion change across assignments')
    for b in plan['input_bindings']:p.require(p.bind(ROOT/b['path'])==b,'Preserved after wrong-pair scoring')
    budget()
    p.save(out/'assignment_audit_result_v1.json',dict(status='COMPLETE_FROZEN_ASSIGNMENT_DEVELOPMENT_AUDIT',primary_metrics=result,
        all_source_native_differences=native,wrong_pair_score_bindings=score_bindings,
        frozen_trajectory_marginals_unchanged=True,pooled_prediction_self_motion_invariant=True,maximum_energy_residual=maximum_energy_residual,
        speaker_only_control_byte_invariant=True,speaker_pair_groups=4,source_clips=8,reference_assignments=16,
        minimum_positive_reference_tail=1/16,formal_randomization_or_significance_claim=False,exchangeability_established=False,
        same_development_sources_not_independent_confirmation=True,primary_endpoint_selection_frozen_before_cross_scores=True,
        no_joint_quality_gate_rescue=True,previous_retrieval_REGRESSION_STOP_unchanged=True,
        synthetic_checks=['all16 bijections preserve speakers and raw marginals','swap twice restores identity','best reference rank limited to1/16','query-independent control ties all16'],
        new_trajectory_files=0,new_pairing_scores=8,new_model_calls=0,GPU_calls=0,optimizer_updates=0,
        CPU_seconds=time.monotonic()-began,peak_RSS_bytes=peak))


def run(out):
    p.require(not out.exists() and out.is_relative_to(ROOT/'logs'),'Fresh logs namespace')
    old=p.read(PREVIOUS/'plan_v1.json');selection=p.read(PREVIOUS/'selection_receipt_v1.json');scores=p.read(PREVIOUS/'CPU_score_result_v1.json')
    p.require(scores['status']=='REFERENCE_BASELINE_REGRESSION_STOP','Original fixed retrieval stays closed')
    monitors=old['monitor_sources'];speakers=sorted({r['speaker_bank_value'] for r in monitors})
    pairs=[dict(speaker=s,source_indices=[i for i,r in enumerate(monitors) if r['speaker_bank_value']==s]) for s in speakers]
    p.require(len(pairs)==4 and all(len(pair['source_indices'])==2 for pair in pairs),'Four existing same-speaker source pairs, no new selection')
    identities=sorted([b for b in scores['score_bindings'] if '/audio_nearest_source' in b['path']],key=lambda b:p.read(ROOT/b['path'])['source_index'])
    extra=[p.bind(Path(__file__).resolve()),p.bind(PREVIOUS/'plan_v1.json'),p.bind(PREVIOUS/'selection_receipt_v1.json'),p.bind(PREVIOUS/'CPU_score_result_v1.json')]
    scientific=p.read(ROOT/'logs/e580_matched_pilot_bank_and_driver_20261020/paired_pilot_launch_plan_v3.json')['source_bindings']
    inputs=list({b['path']:b for b in extra+old['source_bindings']+scientific+identities+[old['scoring_bank']]+[r['binding'] for r in selection['captures']]}.values())
    for b in inputs:p.require(p.bind(ROOT/b['path'])==b,'Bound original input '+b['path'])
    out.mkdir()
    plan=dict(status='FROZEN_SAME_OUTPUT_WRONG_AUDIO_ASSIGNMENT_AUDIT',speaker_pairs=pairs,monitor_sources=monitors,
        captures=selection['captures'],identity_scores=identities,scoring_bank=old['scoring_bank'],topology_binding=old['topology_binding'],
        platform_binding=old['platform_binding'],numeric_contract=old['numeric_contract'],input_bindings=inputs,
        primary_endpoints=['pose_RMS_radians','face_RMSE_coefficients'],aggregation='Equal source means in original units; two endpoints separate, no composite.',
        exact_reference='Exhaustive2^4 same-speaker pair swaps. Rank and tail fraction are descriptive, not a randomization p value; source exchangeability was not established.',
        precision='Report exact floating comparisons and all16 values, no adjusted quality threshold or best permutation selection.',
        scope='No new retrieval, query feature read, library read, trajectories or model. Eight extra target-assignment evaluations only; old outputs and gates untouched.',
        external_timeout_seconds=60,worker_seconds=50,worker_RSS_bytes=2<<30,maximum_attempts=1,automatic_retry=False)
    p.save(out/'assignment_audit_plan_v1.json',plan)
    environment=p.read(ROOT/old['environment_binding']['path'])
    began=time.monotonic()
    try:
        proc=subprocess.run([sys.executable,'-I','-S','-B','-X','utf8',str(Path(__file__).resolve()),'--worker','--plan',str(out/'assignment_audit_plan_v1.json')],
            cwd=ROOT,env=dict(os.environ,**environment['expected_CPU'],OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
            capture_output=True,text=True,encoding='utf8',timeout=60,creationflags=subprocess.CREATE_NO_WINDOW)
        for name,value in [('CPU_stdout.txt',proc.stdout),('CPU_stderr.txt',proc.stderr)]:
            with (out/name).open('x',encoding='utf8') as stream:stream.write(value)
        p.require(proc.returncode==0,'Assignment worker failed; preserve this attempt')
        result=p.read(out/'assignment_audit_result_v1.json')
        for b in inputs:p.require(p.bind(ROOT/b['path'])==b,'Input unchanged after worker exit')
        p.save(out/'actual_outcome_v1.json',dict(status=result['status'],worker_returncode=0,CPU_child_completed_and_reaped=True,
            total_seconds=time.monotonic()-began,model_calls=0,GPU_calls=0,optimizer_updates=0,new_trajectories=0,automatic_retry=False,
            output_binding=p.bind(out/'assignment_audit_result_v1.json')))
        print(json.dumps(dict(status=result['status'],primary_metrics={k:{n:v[n] for n in ('identity_mean','all_swapped_mean','reference_rank_min','reference_rank_max','descriptive_tail_fraction','source_identity_lower')} for k,v in result['primary_metrics'].items()},model_calls=0,optimizer_updates=0),ensure_ascii=False))
    except BaseException as exc:
        p.save(out/'failure_v1.json',dict(type=type(exc).__name__,message=str(exc),model_calls=0,optimizer_updates=0,automatic_retry=False))
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path);parser.add_argument('--worker',action='store_true');parser.add_argument('--plan',type=Path)
    args=parser.parse_args()
    if args.worker:
        p.require(args.plan is not None and args.out is None,'Explicit worker plan only');worker(args.plan.resolve())
    else:
        p.require(args.out is not None and args.plan is None,'Explicit new output only');run(args.out.resolve())
