"""Fixed 64-step fresh-model paired screening on 16 windows, not full-data training."""
import os

import gc
import hashlib
import json
import time
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from probe_local_v5_gradients import (OUT,ROOT,CHECKPOINT,EXPECTED_HASH,file_hash,state_hash,
    cached_batch,UniDiffuser,FlowMatching,DDPMTrainer_beat)
from probe_local_prefix_modalities import intervention,metrics
from utils.cache_versions import TRAINING_LOGIC_VERSION
from utils.temporal_training import validate_auxiliary_options

RUN=OUT/'paired_short_64steps'
STEPS=64
SEEDS=(1234,5678)
WEIGHT_FIELDS=('vel_loss_weight','acc_loss_weight','jerk_loss_weight','temporal_tail_loss_weight',
    'expression_vel_loss_weight','expression_acc_loss_weight','expression_jerk_loss_weight')


def tensor_hash(*values):
    h=hashlib.sha256()
    for value in values:
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def configure(source,arm):
    if arm not in ('baseline','candidate_a'):
        raise ValueError(arm)
    opt=SimpleNamespace(**source)
    opt.name='local_v5_paired64_'+arm
    opt.training_logic_version=TRAINING_LOGIC_VERSION
    opt.device,opt.mode,opt.is_train,opt.resume=torch.device('cuda:0'),'train',True,False
    opt.batch_size,opt.workers,opt.persistent_workers=8,0,False
    opt.gradient_diagnostics_every=0
    opt.fm_joint_expression_temporal=True
    opt.expression_vel_loss_weight,opt.expression_acc_loss_weight,opt.expression_jerk_loss_weight=100.,50.,10.
    opt.mean_pose_path=str(ROOT/'bvh_output/root_motion_validation/principal_v4/metadata/train')
    opt.fm_transition_blend,opt.fm_rotation_speed_limit_deg,opt.fm_rotation_smoothing_strength=0,0,0
    if arm=='candidate_a':
        for field in WEIGHT_FIELDS:
            setattr(opt,field,10*getattr(opt,field))
    validate_auxiliary_options(opt)
    return opt


def extra_metrics(prediction,target,bundle):
    result=metrics(prediction,target,bundle)
    def stats(x):
        aa=(x[:,20:30,:141]*np.maximum(bundle['stats__axis_angle_std.npy'],.01)+bundle['stats__axis_angle_mean.npy'])
        rot=Rotation.from_rotvec(aa.reshape(-1,3)).as_matrix().reshape(len(x),10,47,3,3)
        rel=rot[:,:-1].swapaxes(-1,-2)@rot[:,1:]
        speed=np.rad2deg(Rotation.from_matrix(rel.reshape(-1,3,3)).magnitude())
        face=x[:,20:30,141:]*bundle['stats__facial52__json_std.npy']
        return float(np.sqrt(np.mean(speed**2))),float(np.sqrt(np.mean(np.diff(face,axis=1)**2)))
    p,g=stats(prediction),stats(target)
    result.update(gesture_speed_rms_deg_per_frame=p[0],gt_gesture_speed_rms_deg_per_frame=g[0],
        gesture_speed_ratio_to_gt=p[0]/max(g[0],1e-12),expression_speed_rms=p[1],gt_expression_speed_rms=g[1])
    return result


def main():
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    if RUN.exists():
        raise FileExistsError('Existing or partial paired run preserved; inspect before any retry')
    assert torch.cuda.is_available() and file_hash(CHECKPOINT)==EXPECTED_HASH
    download=json.loads((OUT/'download.json').read_text())
    assert file_hash(OUT/'samples.npz')==download['bundle_sha256']
    bundle=np.load(OUT/'samples.npz',allow_pickle=False)
    manifest=json.loads(bundle['manifest'].tobytes())
    checkpoint=torch.load(CHECKPOINT,map_location='cpu')
    source=checkpoint['config']
    del checkpoint
    assert source['beat_cache_name']==manifest['cache']
    for split in ('train','val'):
        motion=manifest['splits'][split]['motion']
        assert motion['axis_angle_stats_id']==source['axis_angle_stats_id']
        assert manifest['splits'][split]['hubert']['source_motion_cache_id']==motion['cache_id']
    assert (source['n_poses'],source['fm_prefix_frames'],source['fm_future_lookahead_frames'])==(34,20,4)
    assert source['fm_solver']=='rk4' and source['fm_sample_steps']==50
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    schedule=[]
    shuffle=np.random.default_rng(20260923)
    train_ids=np.array(manifest['indices']['train'])
    for _ in range(STEPS//2):
        order=shuffle.permutation(train_ids)
        schedule.extend([order[:8].tolist(),order[8:].tolist()])
    RUN.mkdir()
    protocol={'scope':'Tiny-data 64-step numerical and pure-output screening only; 16 train/8 val windows; not five-epoch pilot',
        'source_config_checkpoint_sha256':EXPECTED_HASH,'bundle_sha256':download['bundle_sha256'],
        'initialization':'fresh seed 2468; never restore v4 weights or optimizer',
        'steps_per_arm':STEPS,'batch_size':8,'seed_per_train_step':'100000 + step',
        'generation_seeds':SEEDS,'schedule':schedule,'precision':'FP32 deterministic, TF32 disabled',
        'solver':'rk4','sample_steps':50,'postprocessing':False,
        'screen_policy':'Compare identical generated frames and all fidelity/dynamic metrics; no default promotion from tiny-data screening',
        'weights_saved':False}
    (RUN/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    summary={'protocol':protocol,'arms':{}}
    arrays={}
    pairing=[]
    inference_rng={}
    initial_hash=None
    for arm in ('baseline','candidate_a'):
        opt=configure(source,arm)
        torch.manual_seed(2468)
        model=UniDiffuser(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,
            aud_latent_dim=opt.audio_latent_dim,style_dim=opt.style_dim,num_frames=opt.n_poses,
            num_layers=opt.num_layers,latent_dim=opt.latent_dim,no_clip=opt.no_clip,no_eff=opt.no_eff,pe_type=opt.PE).to(opt.device)
        current_initial=state_hash(model)
        if initial_hash is None:
            initial_hash=current_initial
        assert initial_hash==current_initial
        trainer=DDPMTrainer_beat.__new__(DDPMTrainer_beat)
        trainer.opt,trainer.device,trainer.epoch=opt,opt.device,0
        trainer.encoder,trainer.diffusion=model,FlowMatching(opt)
        trainer.mse_criterion=torch.nn.MSELoss(reduction='none')
        trainer.axis_angle_mean=torch.from_numpy(bundle['stats__axis_angle_mean.npy']).float()
        trainer.axis_angle_std=torch.from_numpy(bundle['stats__axis_angle_std.npy']).float().clamp_min(.01)
        trainer.face_std=bundle['stats__facial52__json_std.npy']
        trainer.opt_encoder=torch.optim.Adam(model.parameters(),lr=opt.lr)
        record={'initial_state_sha256':current_initial,'weights':{k:getattr(opt,k) for k in WEIGHT_FIELDS},
            'config':{k:v if isinstance(v,(str,int,float,bool,list,dict,type(None))) else str(v) for k,v in vars(opt).items()},
            'steps':[],'inference':[]}
        torch.cuda.reset_peak_memory_stats()
        started=time.perf_counter()
        for step,indices in enumerate(schedule):
            model.train()
            data,cond,trainer.in_sem=cached_batch(bundle,'train',indices,opt.device)
            torch.manual_seed(100000+step)
            trainer.forward(data,add_cond=cond,inpaint_dict={})
            pair=tensor_hash(trainer.fm_training_times,trainer.real_noise,
                trainer.fm_prefix_condition['gt'],trainer.fm_prefix_condition['outpainting_mask'])
            if arm=='baseline':
                pairing.append(pair)
            assert pairing[step]==pair
            logs=trainer.update()
            assert all(np.isfinite(v) for v in logs.values())
            assert all(torch.isfinite(p).all() for p in model.parameters())
            row={'step':step+1,'pairing_sha256':pair,'losses':logs}
            record['steps'].append(row)
            with (RUN/(arm+'_training.jsonl')).open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(row)+'\n')
            if (step+1)%16==0:
                print(json.dumps({'arm':arm,'step':step+1,'main_loss':logs['loss_model_pred'],'seconds':time.perf_counter()-started}),flush=True)
        torch.cuda.synchronize()
        record['train_seconds']=time.perf_counter()-started
        record['peak_training_allocated_mib']=torch.cuda.max_memory_allocated()/2**20
        trained_hash=state_hash(model)
        assert trained_hash!=initial_hash
        model.eval()
        for seed in SEEDS:
            previous=None
            predictions=[]
            targets=[]
            for window in range(4):
                data,cond,_=cached_batch(bundle,'val',[window,2000+window],opt.device)
                if targets:
                    np.testing.assert_allclose(targets[-1][:,10:],data[1].cpu().numpy()[:,:24],atol=1e-6,rtol=0)
                prefix=intervention(data[1],previous,'rolling')
                torch.manual_seed(seed+window*100003)
                kwargs={'audio_emb':data[0],'person_id':data[2],'length':torch.full((2,),34,dtype=torch.long,device=opt.device),
                    'add_cond':cond,'pe_type':opt.PE,'y':prefix}
                previous=trainer.diffusion.sample_with_inpaint(model,data[1].shape,kwargs,prefix,progress=False,device=opt.device)
                assert torch.isfinite(previous).all()
                torch.testing.assert_close(previous[prefix['outpainting_mask']],prefix['gt'][prefix['outpainting_mask']],rtol=0,atol=0)
                rng=tensor_hash(torch.cuda.get_rng_state())
                if arm=='baseline':
                    inference_rng[(seed,window)]=rng
                assert inference_rng[(seed,window)]==rng
                predictions.append(previous.cpu().numpy())
                targets.append(data[1].cpu().numpy())
            prediction,target=np.stack(predictions),np.stack(targets)
            arrays[arm+'__'+str(seed)]=prediction
            arrays['target']=target
            for chain in range(2):
                record['inference'].append({'seed':seed,'chain_start':chain*2000,
                    'metrics':extra_metrics(prediction[1:,chain],target[1:,chain],bundle)})
            print(json.dumps({'arm':arm,'sampling_seed':seed,'completed':True}),flush=True)
        prediction=np.concatenate([arrays[arm+'__'+str(s)][1:].reshape(-1,34,192) for s in SEEDS])
        target=np.concatenate([arrays['target'][1:].reshape(-1,34,192)]*len(SEEDS))
        record['aggregate']=extra_metrics(prediction,target,bundle)
        record['final_state_sha256']=state_hash(model)
        assert record['final_state_sha256']==trained_hash
        (RUN/(arm+'_report.json')).write_text(json.dumps(record,indent=2),encoding='utf-8')
        summary['arms'][arm]=record
        del trainer,model,data,cond,previous
        gc.collect()
        torch.cuda.empty_cache()
    assert file_hash(CHECKPOINT)==EXPECTED_HASH
    summary['initialization_and_all_training_rng_paired']=True
    summary['generation_rng_paired']=True
    np.savez_compressed(RUN/'outputs.npz',**arrays)
    summary['outputs_sha256']=file_hash(RUN/'outputs.npz')
    (RUN/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps({k:v['aggregate'] for k,v in summary['arms'].items()},indent=2),flush=True)


if __name__=='__main__':
    main()
