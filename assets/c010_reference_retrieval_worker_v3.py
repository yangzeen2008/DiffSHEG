"""Two isolated CPU stages: audio-only exemplar selection, then offline scoring."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets import report_c010_automatic_evaluation_v1 as p


def normalized_means(features,np):
    means=features.astype(np.float64).mean(axis=1)
    lengths=np.linalg.norm(means,axis=1,keepdims=True)
    p.require(np.isfinite(means).all() and (lengths>1e-12).all(),'Nonzero finite mean audio features')
    return means/lengths


def choose(unit_library,unit_query,eligible,np):
    p.require(len(eligible)>0,'Same-speaker references required')
    scores=unit_library[eligible]@unit_query
    p.require(np.isfinite(scores).all(),'Finite cosine similarity')
    # Library rows are globally index sorted, so argmax's first tie is frozen.
    return int(eligible[int(np.argmax(scores))]),float(np.max(scores))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('generate','score'),required=True)
    parser.add_argument('--plan',type=Path,required=True)
    args=parser.parse_args();folder=args.plan.parent;plan=p.read(args.plan)
    p.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and sys.flags.isolated==sys.flags.no_site==1,'Isolated CPU child')
    allowed=[plan['training_bank'],plan['generation_bank']] if args.phase=='generate' else [plan['scoring_bank']]+[r['binding'] for r in p.read(folder/'selection_receipt_v1.json')['captures']]
    allowed_paths={(ROOT/b['path']).resolve() for b in allowed}
    def audit(event,args):
        p.require(event not in ('subprocess.Popen','socket.__new__'),'No child process/network')
        if event=='import':p.require(args[0].split('.')[0] not in ('models','trainers'),'No model/trainer import')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(args[0])).resolve();suffix=path.suffix.lower()
            p.require(suffix not in ('.pt','.pth','.bin','.tar','.npy','.lmdb'),'No checkpoint/raw cache')
            if suffix=='.npz':
                writing=(isinstance(args[1],str) and any(flag in args[1] for flag in ('w','x','+'))) or (args[1] is None and isinstance(args[2],int) and bool(args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_EXCL)))
                own_output=args_phase=='generate' and path.parent==folder and path.name in ('audio_nearest_capture_v1.npz','speaker_only_medoid_capture_v1.npz')
                permitted=own_output if writing else (path in allowed_paths or own_output)
                p.require(permitted,'No query GT in selection; only bound phase arrays')
    args_phase=args.phase
    sys.addaudithook(audit)
    for b in plan['source_bindings']+allowed:
        p.require(p.bind(ROOT/b['path'])==b,'Bound input unchanged '+b['path'])
    from assets.worker_platform_cache_e390_v1 import install
    install(p.read(ROOT/plan['platform_binding']['path'])['actual_metadata'],p.require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,psutil
    began=time.monotonic();process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        p.require(time.monotonic()-began<(30 if args.phase=='generate' else 80) and peak<2<<30,'CPU phase/RSS limit')
        p.require(not (folder/'STOP.json').exists(),'REFERENCE_BASELINE_STOP')
        p.require(sum(f.stat().st_size for f in folder.rglob('*') if f.is_file())<64<<20,'64MiB output cap')
    if args.phase=='generate':
        # The denied open is intercepted before any file handle/data read.
        try:
            (ROOT/plan['scoring_bank']['path']).open('rb')
        except ValueError as exc:
            p.require('No query GT' in str(exc),'Exact label-read denial')
        else:raise AssertionError('Selection must not read query scoring labels')
        def load(b):
            with np.load(ROOT/b['path'],allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
        bank=load(plan['training_bank']);query=load(plan['generation_bank'])
        p.require(bank['motion'].shape==(384,34,192) and query['pretrain_aud_feat'].shape==(8,4,34,1024),'Original bank layout')
        for key in ('aa_mean','aa_std','face_mean','face_std'):
            p.require(bank[key].tobytes()==query[key].tobytes(),'Same stored normalization')
        p.require(set(map(int,bank['indices']))=={i for r in plan['training_sources'] for i in r['window_indices']},'All and only original training rows')
        lookup={int(index):j for j,index in enumerate(bank['indices'])};library=[]
        for source in plan['training_sources']:
            indices=source['window_indices'];p.require(len(indices)==16 and all(b==a+1 for a,b in zip(indices,indices[1:])),'16 consecutive opened fit windows')
            positions=[lookup[i] for i in indices]
            p.require(np.all(bank['id'][positions].reshape(-1)==source['speaker_bank_value']),'Original speaker mapping')
            for left,right in zip(positions,positions[1:]):
                p.require(bank['motion'][left,10:34].tobytes()==bank['motion'][right,:24].tobytes(),'True contiguous library motion, no artificial seam')
            for offset in range(13):
                library.append(dict(clip=source['clip'],speaker=source['speaker_bank_value'],first_index=indices[offset],positions=positions[offset:offset+4]))
        library.sort(key=lambda row:row['first_index'])
        p.require(len(library)==312 and not ({r['clip'] for r in library}&{r['clip'] for r in plan['monitor_sources']}),'312 refs with source-disjoint query clips')
        vectors=normalized_means(np.stack([bank['pretrain_aud_feat'][r['positions'][0]] for r in library]),np)
        qvectors=normalized_means(query['pretrain_aud_feat'][:,0],np)  # Only first visible34 frames.
        test_vectors=np.array([[1.,0.],[0.,1.],[1.,0.]])
        p.require(choose(test_vectors,np.array([1.,0.]),[0,1,2],np)[0]==0,'Frozen first-index tie rule')
        p.require(choose(test_vectors,np.array([1.,0.]),[1],np)[0]==1,'Speaker restriction precedes nearest selection')
        captures=[];selected=[]
        for method in ('audio_nearest','speaker_only_medoid'):
            windows=[[] for unused in range(4)]
            for index,source in enumerate(plan['monitor_sources']):
                budget();speaker=int(query['id'][index,0,0]);p.require(speaker==source['speaker_bank_value'],'Query source/speaker order')
                eligible=[j for j,r in enumerate(library) if r['speaker']==speaker]
                target=qvectors[index] if method=='audio_nearest' else vectors[eligible].mean(axis=0)
                p.require(np.linalg.norm(target)>1e-12,'Nonzero speaker medoid query');target=target/np.linalg.norm(target)
                chosen,similarity=choose(vectors,target,eligible,np);reference=library[chosen]
                selected.append(dict(method=method,source_index=index,query_clip=source['clip'],reference_clip=reference['clip'],
                                     reference_first_index=reference['first_index'],reference_positions=reference['positions'],
                                     library_cosine=similarity,speaker=speaker,query_audio_frames=[0,34] if method=='audio_nearest' else None))
                for w,pos in enumerate(reference['positions']):windows[w].append(bank['motion'][pos])
            arrays={}
            for i in range(4):
                arrays[f'window_{i}']=np.stack(windows[i]);arrays[f'prefix_{i}']=np.zeros_like(arrays[f'window_{i}'])
                arrays[f'mask_{i}']=np.zeros_like(arrays[f'window_{i}'],dtype=bool)
                if i:
                    arrays[f'prefix_{i}'][:,:20]=arrays[f'window_{i-1}'][:,10:30];arrays[f'mask_{i}'][:,:20]=True
            arrays['committed']=np.concatenate([arrays['window_0'][:,:30]]+[arrays[f'window_{i}'][:,20:30] for i in range(1,4)],axis=1)
            from assets.c010_known_expression_pair_protocol_v1 import capture_contract
            capture_contract(arrays)
            with (folder/(method+'_capture_v1.npz')).open('xb') as stream:np.savez(stream,**arrays)
            captures.append(dict(method=method,binding=p.bind(folder/(method+'_capture_v1.npz'))))
        p.require('torch' not in sys.modules,'Selection has no Torch/model path')
        for b in allowed:p.require(p.bind(ROOT/b['path'])==b,'Selection input unchanged')
        p.save(folder/'selection_receipt_v1.json',dict(status='PASS_QUERY_AUDIO_ONLY_SELECTION_SEALED',captures=captures,selections=selected,
            library_segments=312,query_sources=8,methods=2,deterministic_output_assignments=16,generation_seeds=None,
            query_GT_read=False,query_GT_open_denial_test_passed=True,model_calls=0,optimizer_updates=0,
            CPU_seconds=time.monotonic()-began,peak_RSS_bytes=peak))
        return
    # Offline scoring process is started only after parent binds the sealed selection.
    selection=p.read(folder/'selection_receipt_v1.json')
    p.require(p.bind(folder/'selection_receipt_v1.json')==p.read(folder/'selection_binding_v1.json'),'Selection sealed before labels')
    import torch
    torch.set_num_threads(1);torch.set_grad_enabled(False)
    from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves
    route_dataset_leaves()
    from scipy.spatial.transform import Rotation
    from utils.rollout_objectives import compute_rollout_objectives,_physical,_temporal,_groups,rollout_support,CANONICAL_SPINE_NECK_141_JOINTS
    from assets.experimental_rollout_pair_quality_v1 import profile
    from assets.saved_output_proxy_e433_v1 import primitive_values
    from assets.c010_known_expression_pair_runtime_v2 import score_function,require
    from assets.c010_self_motion_report_worker_v1 import rms_pair
    from assets.c010_known_expression_pair_protocol_v1 import capture_contract
    scorer,unused=score_function()
    with np.load(ROOT/plan['scoring_bank']['path'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    topology=p.read(ROOT/plan['topology_binding']['path']);native_plan=plan['numeric_contract']
    groups,face_groups=_groups(CANONICAL_SPINE_NECK_141_JOINTS)
    stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
    records=[];scores=[]
    for item in selection['captures']:
        with np.load(ROOT/item['binding']['path'],allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
        capture_contract(arrays)
        for index,source in enumerate(plan['monitor_sources']):
            budget();row=scorer(arrays,index,bank,source,dict(recipe=item['method'],step=None,seed=None),native_plan,budget,np,torch,Rotation,compute_rollout_objectives,profile,primitive_values,
                               type('Guards',(),{'require':staticmethod(require)}),topology)
            pred=torch.from_numpy(arrays['committed'][index:index+1].astype(np.float64));truth=torch.from_numpy(bank['gt_normalized'][index:index+1,:60].astype(np.float64))
            rp,fp=_physical(pred,**stats);rt,ft=_physical(truth,**stats);ag,af=_temporal(rp,fp,1/15);tg,tf=_temporal(rt,ft,1/15)
            own={}
            for family,ps,ts,gg in (('gesture',ag,tg,groups),('face',af[1:],tf[1:],face_groups)):
                for order,(a,b) in enumerate(zip(ps,ts),1):
                    for region,mask in rollout_support('cold_start',order)['masks'].items():
                        for group,ids in gg.items():
                            u=a[:,mask][:,:,ids];v=b[:,mask][:,:,ids]
                            P=float((u.square().sum(-1) if family=='gesture' else u.square()).mean());T=float((v.square().sum(-1) if family=='gesture' else v.square()).mean())
                            own[f'{family}_{("velocity","acceleration","jerk")[order-1]}/{region}/{group}']=rms_pair(P,T)
            row['self_motion72']=own;row['reference_selection']=next(s for s in selection['selections'] if s['method']==item['method'] and s['source_index']==index)
            path=folder/f"{item['method']}_source{index}_score_v1.json";p.save(path,row);scores.append(p.bind(path));records.append(row)
    sidecar=p.read(ROOT/plan['self_motion_reference_binding']['path'])
    comparisons=[]
    for method in ('audio_nearest','speaker_only_medoid'):
        rows=[r for r in records if r['recipe']==method];references=[]
        for row in rows:
            baseline=[p.read(ROOT/b['path']) for b in plan['x0_score_bindings'] if f"source{row['source_index']}_score" in b['path']]
            p.require(len(baseline)==2,'Two original x0 seeds for a source mean, no invented baseline motion')
            differences={k:row['native173'][k]-math.fsum(b['native173'][k] for b in baseline)/2 for k in row['native173']}
            references.append(dict(source_index=row['source_index'],clip=row['clip'],all173_differences_vs_x0_seed_mean=differences,
                regressions=sum(v>0 for v in differences.values()),improvements=sum(v<0 for v in differences.values()),
                pose_difference=row['pose_RMS_radians']-math.fsum(b['pose_RMS_radians'] for b in baseline)/2,
                face_difference=row['face_RMSE_coefficients']-math.fsum(b['face_RMSE_coefficients'] for b in baseline)/2))
        pooled={}
        for key in rows[0]['self_motion72']:
            pooled[key]=rms_pair(math.fsum(r['self_motion72'][key]['prediction_energy'] for r in rows)/8,math.fsum(r['self_motion72'][key]['target_energy'] for r in rows)/8)
        comparisons.append(dict(method=method,source_comparisons=references,
            pose_RMS_mean=math.fsum(r['pose_RMS_radians'] for r in rows)/8,face_RMSE_mean=math.fsum(r['face_RMSE_coefficients'] for r in rows)/8,
            native_regressions_vs_x0_seed_means=sum(r['regressions'] for r in references),self_motion72=pooled,
            original_x0_self_motion=[s for s in sidecar['summaries'] if s['recipe']=='x0'][0]))
    nearest=next(c for c in comparisons if c['method']=='audio_nearest')
    control=next(c for c in comparisons if c['method']=='speaker_only_medoid')
    control_differences=[]
    for i in range(8):
        a=next(r for r in records if r['recipe']=='audio_nearest' and r['source_index']==i)
        b=next(r for r in records if r['recipe']=='speaker_only_medoid' and r['source_index']==i)
        control_differences.append(dict(source_index=i,clip=a['clip'],pose_difference=a['pose_RMS_radians']-b['pose_RMS_radians'],
                                       face_difference=a['face_RMSE_coefficients']-b['face_RMSE_coefficients'],all173_differences={k:a['native173'][k]-b['native173'][k] for k in a['native173']}))
    for b in plan['source_bindings']+allowed+plan['x0_score_bindings']+[plan['self_motion_reference_binding']]:p.require(p.bind(ROOT/b['path'])==b,'Bound source/output unchanged')
    p.require(not torch.cuda.is_initialized() and not any(k.split('.')[0] in ('models','trainers') for k in sys.modules),'No model/CUDA')
    p.save(folder/'CPU_score_result_v1.json',dict(status='REFERENCE_BASELINE_REGRESSION_STOP' if nearest['native_regressions_vs_x0_seed_means'] else 'REFERENCE_BASELINE_ONLY_NO_PROMOTION',
        score_bindings=scores,comparisons=comparisons,audio_vs_speaker_control=control_differences,
        scope='Deterministic exemplar references with an added deployed motion library, not a same-information FM architecture ablation or causal root-cause proof.',
        source_count=8,deterministic_reference_assignments=16,independent_training_repeats=0,native173_per_assignment=173,physical5985_per_assignment=5985,
        no_new_human_or_AI_judge=True,model_calls=0,GPU_calls=0,optimizer_updates=0,default_promotion=False,
        CPU_seconds=time.monotonic()-began,peak_RSS_bytes=peak,selection_unchanged=True))


if __name__=='__main__':main()
