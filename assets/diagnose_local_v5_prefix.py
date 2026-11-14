"""Fixed-v5 diagnostic: localize regressions, then paired frozen-history interventions.

Two chains, up to 19 batched rolling-history calls and 12 intervention calls.
Three current-window noise seeds share ONE regenerated raw-axis-angle history.
No optimizer, training, smoothing, checkpoint writes or Euler-history roundtrip.
"""
import gc
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate
import torch.nn.functional as F
import local_v5_pilot as pilot
import analyze_full_validation_transitions as m
from diagnose_principal_jitter import matrices,velocity,rms
from probe_local_prefix_modalities import MODES,intervention,metrics
from probe_local_v5_gradients import file_hash,state_hash,UniDiffuser,FlowMatching
from datasets.beat import BeatDataset
from utils.rotation_contract import validate_axis_angle_stats,validate_training_logic_checkpoint
from utils.window_stitching import audio_windows_are_consecutive

ROOT=pilot.ROOT
BASE=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA'
OUT=BASE/'targeted_prefix_diagnostic'
SEEDS=(1234,5678,9012)
MOUTH=[i for i,n in enumerate(m.FACE_COEFFICIENTS) if n.startswith(('mouth','jaw'))]


def select_windows(jerk_delta,mouth_delta):
    """Deterministic worst-delta selection before intervention, excluding no-prefix starts."""
    selected=[]
    for chain in (0,3):
        candidates=list(range(chain*20+1,chain*20+20))
        jerk=max(candidates,key=lambda i:(float(jerk_delta[i]),-i))
        mouth=max((i for i in candidates if i!=jerk),key=lambda i:(float(mouth_delta[i]),-i))
        for index,reason in ((jerk,'largest_arm_jerk_energy_delta'),(mouth,'largest_distinct_mouth_mse_delta')):
            selected.append({'chain':chain,'offset':index%20,'output_index':index,
                'cache_index':(0 if chain==0 else 3000)+index%20,'reason':reason,
                'jerk_energy_delta':float(jerk_delta[index]),'mouth_mse_delta':float(mouth_delta[index])})
    return selected


def localize():
    jobs=json.loads((BASE/'jobs.json').read_text())
    old=json.loads((BASE.parent/'principal_v4/download.json').read_text())
    stats=BASE.parent/'principal_v4/metadata/train/bvh_rot'
    mean=np.load(stats/'bvh_mean.npy');std=np.load(stats/'bvh_std.npy')
    arms=[list(m.CANONICAL_SPINE_NECK_141_JOINTS).index(n) for n in m.ARM_JOINTS]
    roots={'gt':Path(jobs[0]['root']),'v4':ROOT/old[1]['root'],'v5':Path(jobs[1]['root'])}
    faces={};jerks={}
    for label,path in roots.items():
        pose,names=m.load_windows(path/'gesture');faces[label],fn=m.load_windows(path/'expression')
        assert names==fn
        jerks[label]=np.diff(velocity(matrices(pose,mean,std)[:,20:30]),n=2,axis=1)
    energy={k:np.mean(j[:,:,arms]**2,axis=(1,2,3)) for k,j in jerks.items()}
    mouth={k:np.mean((face[:,20:30,MOUTH]-faces['gt'][:,20:30,MOUTH])**2,axis=(1,2)) for k,face in faces.items()}
    selection=select_windows(energy['v5']-energy['v4'],mouth['v5']-mouth['v4'])
    for case in selection:
        i=case['output_index']
        delta=np.mean(jerks['v5'][i]**2-jerks['v4'][i]**2,axis=(0,2))
        case['top_joint_jerk_energy_delta']=[{'joint':m.CANONICAL_SPINE_NECK_141_JOINTS[j],'delta':float(delta[j])}
            for j in np.argsort(delta)[::-1][:5]]
        case['original_mouth_mse']={k:float(v[i]) for k,v in mouth.items()}
        case['original_arm_jerk_rms']={k:float(np.sqrt(v[i])) for k,v in energy.items()}
    (OUT/'selection.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
    return selection


def grouped_metrics(pred,target,stats):
    result=metrics(pred,target,stats)
    delta=(pred[:,20:30,141:]-target[:,20:30,141:])*stats['stats__facial52__json_std.npy']
    result['mouth_jaw_mse']=float(np.mean(delta[:,:,MOUTH]**2))
    result['upper_face_mse']=float(np.mean(delta[:,:,[i for i in range(51) if i not in MOUTH]]**2))
    return result


def main():
    OUT.mkdir(exist_ok=False)
    started=time.perf_counter()
    def status(stage,**data):
        record={'stage':stage,'elapsed_seconds':time.perf_counter()-started,**data}
        (OUT/'status.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
        print(json.dumps(record),flush=True)
    try:
        assert (BASE/'complete.json').exists()
        selected=localize();status('SELECTED',cases=selected)
        torch.set_num_threads(4)
        path=ROOT/'checkpoints/beat'/pilot.PILOT/'model/ckpt_e004.tar'
        audit=json.loads((BASE/'checkpoint_audit.json').read_text())
        expected=next(x['sha256'] for x in audit['files'] if x['name']=='ckpt_e004.tar')
        assert file_hash(path)==expected
        checkpoint=torch.load(path,map_location='cpu');opt=SimpleNamespace(**checkpoint['config'])
        validate_training_logic_checkpoint(vars(opt))
        assert (opt.n_poses,opt.fm_prefix_frames,opt.fm_future_lookahead_frames)==(34,20,4)
        assert (opt.fm_solver,opt.fm_sample_steps)==('rk4',50)
        opt.mode,opt.is_train,opt.device='test',False,torch.device('cuda:0')
        opt.mean_pose_path=str(ROOT/'data/BEAT/beat_cache'/pilot.CACHE/'train')+'/'
        opt.val_data_path=str(ROOT/'data/BEAT/beat_cache'/pilot.CACHE/'val')+'/'
        opt.new_cache,opt.rebuild_motion_cache=False,False
        opt.fm_transition_blend=opt.fm_rotation_speed_limit_deg=opt.fm_rotation_smoothing_strength=0
        assert validate_axis_angle_stats(Path(opt.mean_pose_path))==opt.axis_angle_stats_id
        dataset=BeatDataset(opt,'val',build_cache=False)
        assert len(dataset)==4609
        assert json.loads((Path(opt.val_data_path)/'bvh_rot_cache_len34_stride10/motion_manifest.json').read_text())['cache_id']==opt.motion_cache_ids['val']
        stats={'stats__axis_angle_mean.npy':dataset.mean_pose_axis_angle,
            'stats__axis_angle_std.npy':dataset.std_pose_axis_angle,'stats__facial52__json_std.npy':dataset.std_facial}
        model=UniDiffuser(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,
            aud_latent_dim=opt.audio_latent_dim,style_dim=opt.style_dim,num_frames=opt.n_poses,
            num_layers=opt.num_layers,latent_dim=opt.latent_dim,no_clip=opt.no_clip,no_eff=opt.no_eff,pe_type=opt.PE)
        model.load_state_dict(checkpoint['encoder'],strict=True);del checkpoint;gc.collect()
        model.to(opt.device).eval();before=state_hash(model);sampler=FlowMatching(opt)
        def batch(indices):
            d=default_collate([dataset[i] for i in indices])
            return d,torch.cat((d['pose_axis_angle'],d['facial']),dim=-1).to(opt.device)
        @torch.inference_mode()
        def sample(data,target,history,mode,seed):
            prefix=intervention(target,history,mode)
            torch.manual_seed(seed)
            kwargs={'audio_emb':data['aud_feat'].to(opt.device),
                'person_id':F.one_hot(data['id'].long().reshape(-1),num_classes=30).float().to(opt.device),
                'length':torch.full((len(target),),34,device=opt.device,dtype=torch.long),
                'add_cond':{'pretrain_aud_feat':data['pretrain_aud_feat'].to(opt.device)},'pe_type':opt.PE,'y':prefix}
            result=sampler.sample_with_inpaint(model,target.shape,kwargs,prefix,progress=False,device=opt.device)
            assert torch.isfinite(result).all()
            torch.testing.assert_close(result[prefix['outpainting_mask']],prefix['gt'][prefix['outpainting_mask']],rtol=0,atol=0)
            return result
        # Do NOT invert archived Euler exports into conditioning history: that
        # would lose the model's original axis-angle branch representative.
        history=[];previous_data=None;previous_target=None
        for offset in range(max(c['offset'] for c in selected)):
            data,target=batch([offset,3000+offset])
            if previous_data is not None:
                torch.testing.assert_close(previous_target[:,10:],target[:,:24],rtol=0,atol=1e-5)
                for chain in range(2):assert audio_windows_are_consecutive(previous_data['audio'][chain],data['audio'][chain],pose_stride=10,pose_fps=15,audio_fps=16000)
            history.append(sample(data,target,history[-1] if history else None,'rolling',1234+offset*100003))
            previous_data,previous_target=data,target
            status('RAW_HISTORY',windows_per_chain=offset+1)
        data,target=batch([c['cache_index'] for c in selected])
        frozen=torch.stack([history[c['offset']-1][0 if c['chain']==0 else 1] for c in selected])
        history_snapshot=frozen.clone();arrays={'target':target.cpu().numpy(),'history':frozen.cpu().numpy(),
            'rolling_history':torch.stack(history).cpu().numpy()}
        rows=[]
        for seed in SEEDS:
            end_rng=None
            for mode in MODES:
                result=sample(data,target,frozen,mode,seed)
                rng=torch.cuda.get_rng_state()
                if end_rng is None:end_rng=rng
                else:assert torch.equal(rng,end_rng)
                torch.testing.assert_close(frozen,history_snapshot,rtol=0,atol=0)
                values=result.cpu().numpy();arrays[f'{seed}__{mode}']=values
                for i,case in enumerate(selected):
                    rows.append({'seed':seed,'mode':mode,'cache_index':case['cache_index'],'chain':case['chain'],
                        'metrics':grouped_metrics(values[i:i+1],arrays['target'][i:i+1],stats)})
                status('INTERVENTION',seed=seed,mode=mode)
        after=state_hash(model);assert after==before and file_hash(path)==expected
        assert all(p.grad is None for p in model.parameters())
        report={'scope':'Four selected regression windows; one regenerated raw-axis-angle rolling history for two chains; three current-window noise seeds. Not an unbiased benchmark or closed-loop oracle.',
            'selection':selected,'seeds':SEEDS,'checkpoint_sha256':expected,'state_sha256_before':before,'state_sha256_after':after,
            'history_protocol':'Batched Wayne/Solomon, seed 1234+offset*100003; different from archived 100-window sampler noise. Frozen across all interventions.',
            'postprocessing':False,'known_prefix_exact':True,'rng_paired':True,'evaluated_region':'20:30 only','rows':rows,'aggregate':{}}
        targets=np.concatenate([arrays['target']]*len(SEEDS))
        for mode in MODES:
            values=np.concatenate([arrays[f'{seed}__{mode}'] for seed in SEEDS])
            report['aggregate'][mode]=grouped_metrics(values,targets,stats)
        raw=OUT/'outputs.npz';np.savez_compressed(raw,**arrays)
        report['outputs_sha256']=file_hash(raw)
        (OUT/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        status('COMPLETE',seconds=time.perf_counter()-started)
        print(json.dumps(report['aggregate'],indent=2),flush=True)
    except Exception as error:
        status('FAILED',error=repr(error));raise


if __name__=='__main__':main()
