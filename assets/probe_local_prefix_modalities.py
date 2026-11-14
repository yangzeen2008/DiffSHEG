"""Paired, frozen-history prefix interventions; no training or postprocessing."""
import json
import time
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from probe_local_v5_gradients import (OUT, ROOT, CHECKPOINT, EXPECTED_HASH,
    file_hash, state_hash, cached_batch, UniDiffuser, FlowMatching)
from datasets.beat_bvh_layout import CANONICAL_SPINE_NECK_141_JOINTS
from utils.window_stitching import audio_windows_are_consecutive

MODES = ('rolling', 'gt_gesture', 'gt_expression', 'gt_both')
SEEDS = (1234, 5678, 9012)


def intervention(target, previous, mode):
    """All known frames remain known; change values, not availability masks."""
    if mode not in MODES:
        raise ValueError(mode)
    context = torch.zeros_like(target)
    mask = torch.zeros_like(target, dtype=torch.bool)
    if previous is not None:
        context[:, :20] = previous[:, 10:30]
        mask[:, :20] = True
        if mode in ('gt_gesture', 'gt_both'):
            context[:, :20, :141] = target[:, :20, :141]
        if mode in ('gt_expression', 'gt_both'):
            context[:, :20, 141:] = target[:, :20, 141:]
    return {'gt': context, 'outpainting_mask': mask}


def metrics(prediction, target, bundle):
    mean = bundle['stats__axis_angle_mean.npy']
    std = np.maximum(bundle['stats__axis_angle_std.npy'], .01)
    face_std = bundle['stats__facial52__json_std.npy']
    def rotations(x):
        aa = (x[..., :141] * std + mean).reshape(*x.shape[:-1], 47, 3)
        return Rotation.from_rotvec(aa.reshape(-1, 3)).as_matrix().reshape(*aa.shape[:-1], 3, 3)
    def velocity(r):
        relative = r[:, :-1].swapaxes(-1, -2) @ r[:, 1:]
        return np.rad2deg(Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec()).reshape(*relative.shape[:-2], 3)
    def rms(x):
        return float(np.sqrt(np.mean(x*x, dtype=np.float64)))
    names = list(CANONICAL_SPINE_NECK_141_JOINTS)
    arms = [names.index(n) for n in ('RShoulder','RArm','RArm1','RHand','LShoulder','LArm','LArm1','LHand')]
    # Only new committed frames, never known prefix or four-frame lookahead.
    p, g = rotations(prediction[:, 20:30]), rotations(target[:, 20:30])
    relative = g.swapaxes(-1, -2) @ p
    error = Rotation.from_matrix(relative.reshape(-1, 3, 3)).magnitude().reshape(relative.shape[:-2])
    pj, gj = np.diff(velocity(p), n=2, axis=1), np.diff(velocity(g), n=2, axis=1)
    pf, gf = prediction[:, 20:30, 141:]*face_std, target[:, 20:30, 141:]*face_std
    return {'rotation_geodesic_mse_rad2': float(np.mean(error*error)),
        'arm_geodesic_rms_deg': rms(np.rad2deg(error[..., arms])),
        'expression_mse': float(np.mean((pf-gf)**2)),
        'arm_interior_jerk_rms_deg_per_frame3': rms(pj[..., arms, :]),
        'gt_arm_interior_jerk_rms_deg_per_frame3': rms(gj[..., arms, :]),
        'arm_interior_jerk_ratio_to_gt': rms(pj[..., arms, :])/max(rms(gj[..., arms, :]),1e-12),
        'expression_interior_jerk_rms': rms(np.diff(pf,n=3,axis=1)),
        'gt_expression_interior_jerk_rms': rms(np.diff(gf,n=3,axis=1))}


def main():
    destination = OUT/'prefix_modalities_report.json'
    raw = OUT/'prefix_modalities_outputs.npz'
    if destination.exists() or raw.exists():
        raise FileExistsError('Preserve previous evidence')
    assert torch.cuda.is_available() and file_hash(CHECKPOINT)==EXPECTED_HASH
    download = json.loads((OUT/'download.json').read_text())
    assert file_hash(OUT/'samples.npz')==download['bundle_sha256']
    bundle = np.load(OUT/'samples.npz',allow_pickle=False)
    manifest = json.loads(bundle['manifest'].tobytes())
    checkpoint = torch.load(CHECKPOINT,map_location='cpu')
    opt = SimpleNamespace(**checkpoint['config'])
    assert opt.axis_angle_stats_id==manifest['splits']['val']['motion']['axis_angle_stats_id']
    assert opt.beat_cache_name==manifest['cache']
    opt.device,opt.mode,opt.is_train = torch.device('cuda:0'),'test',False
    opt.mean_pose_path = str(ROOT/'bvh_output/root_motion_validation/principal_v4/metadata/train')
    opt.fm_transition_blend=0
    opt.fm_rotation_speed_limit_deg=0
    opt.fm_rotation_smoothing_strength=0
    assert opt.fm_sample_steps==50 and opt.fm_solver=='rk4'
    torch.set_num_threads(4)
    model=UniDiffuser(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,
        aud_latent_dim=opt.audio_latent_dim,style_dim=opt.style_dim,num_frames=opt.n_poses,
        num_layers=opt.num_layers,latent_dim=opt.latent_dim,no_clip=opt.no_clip,no_eff=opt.no_eff,pe_type=opt.PE)
    model.load_state_dict(checkpoint['encoder'],strict=True)
    del checkpoint
    model.to(opt.device).eval()
    before=state_hash(model)
    sampler=FlowMatching(opt)
    batches=[]
    for window in range(4):
        batch,cond,_=cached_batch(bundle,'val',[window,2000+window],opt.device)
        if window:
            previous=batches[-1][0][1]
            torch.testing.assert_close(previous[:,10:],batch[1][:,:24],rtol=0,atol=1e-6)
            for start in (0,2000):
                assert audio_windows_are_consecutive(torch.from_numpy(bundle[f'val__{start+window-1:05d}__audio']),
                    torch.from_numpy(bundle[f'val__{start+window:05d}__audio']),pose_stride=10,pose_fps=15,audio_fps=16000)
        batches.append((batch,cond))
    arrays={'target':np.stack([b[0][1].cpu().numpy() for b in batches])}
    rows=[]
    torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter()
    for seed in SEEDS:
        baseline=[]
        expected_rng=[]
        outputs={mode:[] for mode in MODES}
        for mode in MODES:
            for window,(batch,cond) in enumerate(batches):
                if mode!='rolling' and window==0:
                    outputs[mode].append(baseline[0])
                    continue
                # Every intervention sees the SAME rolling history, not its own repaired output.
                prefix=intervention(batch[1],None if window==0 else baseline[window-1],mode)
                torch.manual_seed(seed+window*100003)
                kwargs={'audio_emb':batch[0],'person_id':batch[2],'length':torch.full((2,),34,device=opt.device,dtype=torch.long),
                        'add_cond':cond,'pe_type':opt.PE,'y':prefix}
                result=sampler.sample_with_inpaint(model,batch[1].shape,kwargs,prefix,progress=False,device=opt.device)
                assert torch.isfinite(result).all()
                torch.testing.assert_close(result[prefix['outpainting_mask']],prefix['gt'][prefix['outpainting_mask']],rtol=0,atol=0)
                rng=torch.cuda.get_rng_state()
                if mode=='rolling':
                    baseline.append(result)
                    expected_rng.append(rng)
                else:
                    assert torch.equal(rng,expected_rng[window])
                outputs[mode].append(result)
            values=torch.stack(outputs[mode]).cpu().numpy()
            arrays[f'{seed}__{mode}']=values
            # Later windows only, pair each chain/seed before aggregation.
            for chain in range(2):
                rows.append({'seed':seed,'chain_start':chain*2000,'mode':mode,
                    'metrics':metrics(values[1:,chain],arrays['target'][1:,chain],bundle)})
            print(json.dumps({'seed':seed,'mode':mode,'elapsed_seconds':time.perf_counter()-started}),flush=True)
        for mode in MODES:
            assert np.array_equal(arrays[f'{seed}__{mode}'][0],arrays[f'{seed}__rolling'][0])
    report={'scope':'Two four-window validation excerpts, three seeds, frozen rolling-history interventions; not closed-loop oracle evaluation or full validation',
        'checkpoint_sha256':EXPECTED_HASH,'bundle_sha256':download['bundle_sha256'],
        'solver':'rk4','steps':50,'nfe_per_window':200,'postprocessing':False,
        'seeds':SEEDS,'chain_starts':[0,2000],'windows_per_chain':4,
        'evaluated_region':'20:30, only later windows; 180 paired new frames per mode across seeds, 60 unique physical frames',
        'rng_end_states_paired':True,'first_window_outputs_identical':True,'rows':rows,
        'seconds':time.perf_counter()-started,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20}
    report['aggregate']={}
    target=np.concatenate([arrays['target'][1:].reshape(-1,34,192)]*len(SEEDS))
    for mode in MODES:
        values=np.concatenate([arrays[f'{seed}__{mode}'][1:].reshape(-1,34,192) for seed in SEEDS])
        report['aggregate'][mode]=metrics(values,target,bundle)
    report['state_sha256_before']=before
    report['state_sha256_after']=state_hash(model)
    assert report['state_sha256_after']==before and file_hash(CHECKPOINT)==EXPECTED_HASH
    np.savez_compressed(raw,**arrays)
    report['output_sha256']=file_hash(raw)
    destination.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report['aggregate'],indent=2),flush=True)


if __name__=='__main__':
    main()
