"""Frozen-weight, train-only BatchNorm-buffer counterfactual. No optimizer."""
import gc
import json
import os
import time
from types import SimpleNamespace
import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate
from probe_v5_generated_history import ROOT, OUT as SCREEN, batch
from audit_v5_offline_repair import OUT
import local_v5_pilot as pilot
from datasets.beat import BeatDataset
from probe_local_v5_gradients import UniDiffuser, FlowMatching, file_hash, state_hash
from probe_local_prefix_modalities import intervention
from train_local_v5_paired_short import extra_metrics
from diagnose_local_v5_prefix import grouped_metrics
from utils.rotation_contract import validate_axis_angle_stats


def snapshot_buffers(module):
    return {name: value.detach().cpu().clone() for name, value in module.named_buffers()}


@torch.no_grad()
def restore_buffers(module, snapshot):
    current = dict(module.named_buffers())
    if set(current) != set(snapshot):
        raise ValueError('Buffer names changed')
    for name, value in current.items():
        if value.shape != snapshot[name].shape or value.dtype != snapshot[name].dtype:
            raise ValueError('Buffer contract changed: ' + name)
    for name, value in current.items():
        value.copy_(snapshot[name].to(value.device))


@torch.no_grad()
def update_audio_buffers(encoders, features):
    """Only Conv/BatchNorm/GELU paths; all learned parameters must be frozen."""
    for encoder in encoders:
        if any(p.requires_grad for p in encoder.parameters()):
            raise ValueError('Freeze learned parameters before BN-only intervention')
        modes = {module: module.training for module in encoder.modules()}
        try:
            encoder.eval()
            for module in encoder.modules():
                if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                    module.train()
            result = encoder(features.transpose(-1, -2))
            if not torch.isfinite(result).all():
                raise ValueError('Nonfinite audio encoder output')
        finally:
            for module, mode in modes.items():
                module.training = mode


def main():
    OUT.mkdir(exist_ok=True)
    paths = [OUT/name for name in ('bn_only.json', 'bn_only_outputs.npz', 'bn_only_buffers.pt', 'bn_only_status.json')]
    if any(path.exists() for path in paths):
        raise FileExistsError('Preserve existing BN audit; inspect before retry')
    started = time.perf_counter()
    def status(stage, **extra):
        value = dict(stage=stage, seconds=time.perf_counter()-started, **extra)
        paths[3].write_text(json.dumps(value, indent=2), encoding='utf-8')
        print(json.dumps(value), flush=True)
    try:
        status('PREFLIGHT')
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        protocol = json.loads((SCREEN/'protocol.json').read_text())
        checkpoint = ROOT/'checkpoints/beat'/pilot.PILOT/'model/ckpt_e004.tar'
        assert file_hash(checkpoint) == protocol['checkpoint_sha256']
        assert pilot.code_fingerprint() == protocol['source_code_sha256']
        source = torch.load(checkpoint, map_location='cpu')
        weights = source['encoder']; opt = SimpleNamespace(**source['config'])
        del source; gc.collect()
        opt.device, opt.mode, opt.is_train, opt.resume = torch.device('cuda:0'), 'test', False, False
        opt.mean_pose_path = str(ROOT/'data/BEAT/beat_cache'/pilot.CACHE/'train')+'/'
        opt.train_data_path = opt.mean_pose_path
        opt.val_data_path = str(ROOT/'data/BEAT/beat_cache'/pilot.CACHE/'val')+'/'
        opt.new_cache = opt.rebuild_motion_cache = False
        assert (opt.n_poses,opt.fm_prefix_frames,opt.fm_future_lookahead_frames)==(34,20,4)
        assert (opt.fm_solver,opt.fm_sample_steps)==('rk4',50)
        assert (opt.fm_transition_blend,opt.fm_rotation_speed_limit_deg,opt.fm_rotation_smoothing_strength)==(0,0,0)
        datasets = {split: BeatDataset(opt,split,build_cache=False) for split in ('train','val')}
        from pathlib import Path
        for split in datasets:
            root = Path(getattr(opt, split+'_data_path'))
            assert validate_axis_angle_stats(root)==opt.axis_angle_stats_id
            assert json.loads((root/'bvh_rot_cache_len34_stride10/motion_manifest.json').read_text())['cache_id']==opt.motion_cache_ids[split]
        train_rows = [datasets['train'][chain['start']+offset] for offset in range(1,9) for chain in protocol['chains']['train']]
        val_rows = [[datasets['val'][chain['indices'][offset]] for chain in protocol['chains']['val']] for offset in range(6)]
        stats = {'stats__axis_angle_mean.npy':datasets['train'].mean_pose_axis_angle,
                 'stats__axis_angle_std.npy':datasets['train'].std_pose_axis_angle,
                 'stats__facial52__json_std.npy':datasets['train'].std_facial}
        torch.manual_seed(2468)
        model = UniDiffuser(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,
            aud_latent_dim=opt.audio_latent_dim,style_dim=opt.style_dim,num_frames=opt.n_poses,
            num_layers=opt.num_layers,latent_dim=opt.latent_dim,no_clip=opt.no_clip,no_eff=opt.no_eff,pe_type=opt.PE)
        model.load_state_dict(weights,strict=True); model.to(opt.device).eval().requires_grad_(False)
        initial_hash = state_hash(model); original_buffers = snapshot_buffers(model)
        encoders = [model.encoder_exp.hubert_encoder,model.encoder_ges.hubert_encoder]
        bn_names = {name for name,module in model.named_modules() if isinstance(module,torch.nn.modules.batchnorm._BatchNorm)}
        assert bn_names=={'encoder_exp.hubert_encoder.1','encoder_ges.hubert_encoder.1'}
        sampler = FlowMatching(opt)
        @torch.inference_mode()
        def sample(offset, previous):
            data,cond,_ = batch(val_rows[offset],opt.device)
            prefix = intervention(data[1],previous,'rolling')
            torch.manual_seed(1234+offset*100003)
            kwargs = {'audio_emb':data[0],'person_id':data[2],
                'length':torch.full((4,),34,device=opt.device,dtype=torch.long),
                'add_cond':cond,'pe_type':opt.PE,'y':prefix}
            result = sampler.sample_with_inpaint(model,data[1].shape,kwargs,prefix,progress=False,device=opt.device)
            assert torch.isfinite(result).all()
            known = prefix['outpainting_mask']
            torch.testing.assert_close(result[known],prefix['gt'][known],atol=0,rtol=0)
            return result,data[1]
        arrays = {}; metrics = {}
        def evaluate(label):
            before = state_hash(model); previous = None; predictions = []; targets = []
            for offset in range(6):
                previous,target = sample(offset,previous)
                predictions.append(previous.cpu().numpy()); targets.append(target.cpu().numpy())
                status('EVALUATING',arm=label,windows_per_chain=offset+1)
            assert state_hash(model)==before
            pred,target = np.stack(predictions),np.stack(targets)
            arrays[label]=pred; arrays['target']=target
            def measure(p,t):
                values=extra_metrics(p,t,stats); values.update(grouped_metrics(p,t,stats)); return values
            metrics[label]={'aggregate':measure(pred[1:].reshape(-1,34,192),target[1:].reshape(-1,34,192)),
                'chains':[{'start':chain['start'],'metrics':measure(pred[1:,i],target[1:,i])} for i,chain in enumerate(protocol['chains']['val'])]}
        evaluate('original')
        with np.load(SCREEN/'outputs.npz',allow_pickle=False) as archived:
            baseline_difference=float(np.max(np.abs(arrays['original']-archived['unmodified__1234'])))
            np.testing.assert_array_equal(arrays['original'],archived['unmodified__1234'])
            np.testing.assert_array_equal(arrays['target'],archived['target'])
        status('UPDATING_BN_ONLY',mini_batches=64)
        assert len(protocol['schedule'])==64
        for ids in protocol['schedule']:
            features=default_collate([train_rows[i]['pretrain_aud_feat'] for i in ids]).to(opt.device)
            update_audio_buffers(encoders,features)
        changed = snapshot_buffers(model); buffer_changes=[]
        for name,value in changed.items():
            if not torch.equal(value,original_buffers[name]):
                assert name.rsplit('.',1)[0] in bn_names
                buffer_changes.append({'name':name,'max_abs_change':float((value.double()-original_buffers[name].double()).abs().max())})
        for name in bn_names:
            assert int(changed[name+'.num_batches_tracked']-original_buffers[name+'.num_batches_tracked'])==64
        for name,param in model.named_parameters():
            assert param.grad is None and torch.equal(param.detach().cpu(),weights[name]),name
        altered_hash=state_hash(model)
        evaluate('bn_only')
        restore_buffers(model,original_buffers)
        assert state_hash(model)==initial_hash
        restored,_=sample(5,torch.from_numpy(arrays['original'][4]).to(opt.device))
        np.testing.assert_array_equal(restored.cpu().numpy(),arrays['original'][5])
        assert state_hash(model)==initial_hash
        assert file_hash(checkpoint)==protocol['checkpoint_sha256']
        assert pilot.code_fingerprint()==protocol['source_code_sha256']
        np.savez_compressed(paths[1],**arrays)
        torch.save({'original':original_buffers,'bn_only':changed,'checkpoint_sha256':protocol['checkpoint_sha256']},paths[2])
        report={'scope':'Frozen-weight counterfactual: same 64 train mini-batches update only two audio BN running-stat sets; NOT an exact reconstruction of E-020 where conv weights also changed.',
            'checkpoint_sha256':protocol['checkpoint_sha256'],'protocol_source':str(SCREEN/'protocol.json'),
            'seed':1234,'unique_scored_val_frames':200,'mini_batches':64,'learned_parameters_changed':False,
            'optimizer_created_or_step_called':False,'original_archived_output_max_abs_difference':baseline_difference,
            'initial_state_sha256':initial_hash,'bn_only_state_sha256':altered_hash,
            'buffer_changes':buffer_changes,'metrics':metrics,'buffers_restored':True,
            'restored_final_window_bitwise_matches':True,'postprocessing':False,
            'limitations':'Four fixed val chains, one sampling seed; coefficient/rotation metrics only, no visual or generalization claim.',
            'seconds':time.perf_counter()-started}
        with paths[0].open('x',encoding='utf-8') as stream:json.dump(report,stream,indent=2)
        status('COMPLETE',metrics={k:v['aggregate'] for k,v in metrics.items()})
    except Exception as error:
        status('FAILED',error=repr(error)); raise


if __name__=='__main__':main()
