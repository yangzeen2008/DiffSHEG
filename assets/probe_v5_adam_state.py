"""Bounded E-020 GT-history replay with the source Adam state preserved.

The fresh-Adam and unmodified controls are the archived E-020 outputs. Never
saves adapted weights or changes the production checkpoint/configuration.
"""
import gc
import json
import os
from contextlib import nullcontext
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

import local_v5_pilot as pilot
from datasets.beat import BeatDataset
from diagnose_local_v5_prefix import grouped_metrics
from probe_local_prefix_modalities import intervention
from probe_local_v5_gradients import DDPMTrainer_beat, FlowMatching, UniDiffuser, file_hash, state_hash
from probe_v5_generated_history import BASE, OUT as SCREEN, ROOT, batch, history_condition
from train_local_v5_paired_short import extra_metrics, tensor_hash
from utils.rotation_contract import validate_axis_angle_stats, validate_training_logic_checkpoint
from v5_time_balance import balanced_gesture_derivatives, time_balance_factors

OUT = BASE / 'optimizer_state_screen'
METRICS = ('rotation_geodesic_mse_rad2', 'arm_interior_jerk_rms_deg_per_frame3',
           'mouth_jaw_mse', 'expression_mse', 'gesture_speed_ratio_to_gt')


def paired_direction(candidate, reference, metric):
    a = [(r['seed'], r['chain_start']) for r in candidate]
    b = [(r['seed'], r['chain_start']) for r in reference]
    if a != b:
        raise ValueError('Cannot compare unpaired validation rows')
    lower = sum(c['metrics'][metric] < r['metrics'][metric] for c,r in zip(candidate,reference))
    equal = sum(c['metrics'][metric] == r['metrics'][metric] for c,r in zip(candidate,reference))
    return {'lower':lower,'equal':equal,'higher':len(a)-lower-equal,'total':len(a)}


def main(diverse_targets=False, gesture_x4=False, time_balance=False, low_lr=False,
         gesture_only=False, jerk_x4=False, isolated_low_t=False):
    global OUT
    if isolated_low_t:
        OUT=BASE/'gesture_only_low_t_screen'
    elif jerk_x4:
        OUT=BASE/'gesture_only_jerk_x4_screen'
    elif gesture_only:
        OUT=BASE/'gesture_only_low_lr_screen'
    elif low_lr:
        OUT=BASE/'low_lr_screen'
    elif time_balance:
        OUT=BASE/'time_balance_screen'
    elif gesture_x4:
        OUT=BASE/'temporal_weight_screen'
    elif diverse_targets:
        OUT=BASE/'optimizer_state_diverse_screen'
    if ((gesture_x4 or time_balance or low_lr) and not diverse_targets
            or (sum((gesture_x4,time_balance,low_lr))>1 and not isolated_low_t)
            or gesture_only and not (low_lr and diverse_targets)
            or jerk_x4 and not (gesture_only and low_lr and diverse_targets)
            or jerk_x4 and (gesture_x4 or time_balance)
            or isolated_low_t and not (diverse_targets and time_balance and low_lr
                                       and gesture_only and not gesture_x4 and not jerk_x4)):
        raise ValueError('Candidates must exclusively share the diverse-target control')
    if OUT.exists():
        raise FileExistsError('Preserve existing optimizer-state screen; inspect before retry: '+str(OUT))
    OUT.mkdir()
    started = time.perf_counter()
    def save(name,value):
        with (OUT/name).open('x',encoding='utf-8') as stream:
            json.dump(value,stream,indent=2)
    def status(stage,**extra):
        value={'stage':stage,'seconds':time.perf_counter()-started,**extra}
        (OUT/'status.json').write_text(json.dumps(value,indent=2),encoding='utf-8')
        print(json.dumps(value),flush=True)
    try:
        status('PREFLIGHT')
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        assert torch.cuda.is_available()

        protocol=json.loads((SCREEN/'protocol.json').read_text())
        archived=json.loads((SCREEN/'summary.json').read_text())
        logged=[json.loads(line) for line in (SCREEN/'gt_history_training.jsonl').read_text().splitlines()]
        assert protocol['steps']==64 and protocol['effective_batch']==8 and len(logged)==64
        assert protocol['sampling_seeds']==[1234,5678]
        assert archived['status']=='BOUNDED_SCREEN_COMPLETE_NOT_PILOT_APPROVAL'
        assert len(protocol['schedule'])==64 and all(len(ids)==8 for ids in protocol['schedule'])
        checkpoint=ROOT/'checkpoints/beat'/pilot.PILOT/'model/ckpt_e004.tar'
        assert file_hash(checkpoint)==protocol['checkpoint_sha256']
        assert pilot.code_fingerprint()==protocol['source_code_sha256']
        source=torch.load(checkpoint,map_location='cpu')
        validate_training_logic_checkpoint(source['config'])
        opt=SimpleNamespace(**source['config'])
        if low_lr:
            opt.lr=.00002
        original_temporal_weights={name:float(getattr(opt,name)) for name in
            ('vel_loss_weight','acc_loss_weight','jerk_loss_weight','temporal_tail_loss_weight')}
        if gesture_x4:
            for name,value in original_temporal_weights.items():
                setattr(opt,name,4*value)
        if jerk_x4:
            opt.jerk_loss_weight=4*original_temporal_weights['jerk_loss_weight']
        opt.device,opt.mode,opt.is_train,opt.resume=torch.device('cuda:0'),'test',False,False
        opt.mean_pose_path=str(ROOT/'data/BEAT/beat_cache'/pilot.CACHE/'train')+'/'
        opt.train_data_path=opt.mean_pose_path
        opt.val_data_path=str(ROOT/'data/BEAT/beat_cache'/pilot.CACHE/'val')+'/'
        opt.new_cache=opt.rebuild_motion_cache=False
        opt.gradient_diagnostics_every=0; opt.batch_size=8; opt.grad_accum_steps=1
        assert (opt.fm_prefix_frames,opt.fm_future_lookahead_frames,opt.n_poses)==(20,4,34)
        assert (opt.fm_solver,opt.fm_sample_steps,opt.lr)==('rk4',50,.00002 if low_lr else .0002)
        assert (opt.fm_prefix_unconditional_prob,opt.fm_prefix_context_noise_std)==(.2,.02)
        assert (opt.fm_transition_blend,opt.fm_rotation_speed_limit_deg,opt.fm_rotation_smoothing_strength)==(0,0,0)

        datasets={split:BeatDataset(opt,split,build_cache=False) for split in ('train','val')}
        for split in datasets:
            root=Path(getattr(opt,split+'_data_path'))
            assert validate_axis_angle_stats(root)==opt.axis_angle_stats_id
            manifest=json.loads((root/'bvh_rot_cache_len34_stride10/motion_manifest.json').read_text())
            assert manifest['cache_id']==opt.motion_cache_ids[split]
        assert (len(datasets['train']),len(datasets['val']))==(38468,4609)
        original_train_indices=[chain['start']+offset
                    for offset in range(1,9) for chain in protocol['chains']['train']]
        train_rows=[datasets['train'][i] for i in original_train_indices]
        row_banks=[train_rows]
        additional_indices=[]
        if diverse_targets:
            eligible=np.setdiff1d(np.arange(len(datasets['train']),dtype=np.int64),
                                  np.asarray(original_train_indices,dtype=np.int64))
            additional_indices=np.random.default_rng(20260924).choice(eligible,size=448,replace=False).tolist()
            assert len(set(original_train_indices+additional_indices))==512
            row_banks.extend([[datasets['train'][i] for i in additional_indices[epoch*64:(epoch+1)*64]]
                              for epoch in range(7)])
        else:
            row_banks=[train_rows]*8
        val_rows=[[datasets['val'][chain['indices'][offset]] for chain in protocol['chains']['val']]
                  for offset in range(6)]
        assert len(train_rows)==64 and all(len(rows)==4 for rows in val_rows)
        stats={'stats__axis_angle_mean.npy':datasets['train'].mean_pose_axis_angle,
               'stats__axis_angle_std.npy':datasets['train'].std_pose_axis_angle,
               'stats__facial52__json_std.npy':datasets['train'].std_facial}
        torch.manual_seed(2468)
        model=UniDiffuser(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,
            aud_latent_dim=opt.audio_latent_dim,style_dim=opt.style_dim,num_frames=opt.n_poses,
            num_layers=opt.num_layers,latent_dim=opt.latent_dim,no_clip=opt.no_clip,
            no_eff=opt.no_eff,pe_type=opt.PE)
        model.load_state_dict(source['encoder'],strict=True)
        model.to(opt.device)
        initial_hash=state_hash(model)
        assert initial_hash==archived['initial_weights_sha256']
        original_non_gesture=(
            {name:value.detach().cpu().clone() for name,value in model.state_dict().items()
             if not name.startswith('encoder_ges.')}
            if gesture_only else None)
        source_config=dict(source['config']) if gesture_only else None
        gesture_param_count=sum(param.numel() for name,param in model.named_parameters()
                                if name.startswith('encoder_ges.'))
        assert gesture_param_count>0
        optimizer=torch.optim.Adam(model.parameters(),lr=opt.lr)
        saved_opt=source['opt_encoder']
        assert len(saved_opt['param_groups'])==1 and len(optimizer.param_groups)==1
        saved_group=saved_opt['param_groups'][0]
        assert len(saved_group['params'])==len(list(model.parameters()))==len(saved_opt['state'])
        assert (saved_group['lr'],tuple(saved_group['betas']),saved_group['eps'],saved_group['weight_decay'],saved_group['amsgrad'])==(.0002,(.9,.999),1e-8,0,False)
        assert {int(v['step']) for v in saved_opt['state'].values()}=={755}
        for (_,param),identifier in zip(model.named_parameters(),saved_group['params']):
            state=saved_opt['state'][identifier]
            assert state['exp_avg'].shape==param.shape and state['exp_avg_sq'].shape==param.shape
        optimizer.load_state_dict(saved_opt)
        assert {int(v['step']) for v in optimizer.state.values()}=={755}
        if low_lr:
            optimizer.param_groups[0]['lr']=opt.lr
        assert optimizer.param_groups[0]['lr']==opt.lr
        del source,saved_opt; gc.collect()
        assert state_hash(model)==initial_hash
        save('protocol.json',{'scope':('Paired 64-update E-030 gesture-only low-LR screen: only bounded FM-time weighting of gesture velocity, acceleration and jerk differs from gesture_only_low_lr_screen. E4/Adam, 512 train targets, RNG and branch isolation unchanged.'
                                           if isolated_low_t else
                                           'Paired 64-update gesture-only low-LR anti-jitter screen: only gesture jerk supervision weight 100 -> 400 differs from gesture_only_low_lr_screen. All other weights, data, RNG and branch isolation unchanged.'
                                           if jerk_x4 else
                                           'Diverse 512-target 64-update, source-Adam, LR 0.00002, gesture-branch-only screen. Full backward/global clipping retained; only encoder_ges optimizer steps. Shared/expression parameters and buffers are invariant.'
                                           if gesture_only else
                                           'Diverse 512-target 64-update preserved-Adam low-LR screen; only LR 0.0002 -> 0.00002 differs from the diverse-data control.'
                                           if low_lr else
                                           'Diverse 512-target 64-update bounded FM-time weighting of gesture velocity, acceleration and jerk only; all model/configured loss weights unchanged.'
                                           if time_balance else
                                           'Diverse 512-target 64-update gesture-temporal x4 screen; only four gesture loss weights differ from preserved-Adam diverse-data control.'
                                           if gesture_x4 else
                                           'E-020 GT-history 64-update preserved-Adam control, first 8 batches identical; subsequent 56 batches use new train targets.'
                                           if diverse_targets else
                                           'E-020 GT-history 64-update control with source E4 Adam state retained; only optimizer initialization differs from archived fresh-Adam control.'),
            'checkpoint_sha256':protocol['checkpoint_sha256'],'source_code_sha256':protocol['source_code_sha256'],
            'source_optimizer_previous_steps':755,'optimizer_lr':opt.lr,'steps':64,'effective_batch':8,
            'train_schedule_source':str(SCREEN/'protocol.json'),'archived_fresh_control':str(SCREEN/'summary.json'),
            'seeds':[1234,5678],'postprocessing':False,
            'weights_saved_only_if_short_screen_gate_passes':gesture_only,'full_pilot':False,
            'gesture_only':gesture_only,'gesture_parameter_count':gesture_param_count,
            'jerk_x4':jerk_x4,'isolated_low_t':isolated_low_t,
            'short_screen_reference':'gesture_only_low_lr' if (jerk_x4 or isolated_low_t) else 'unmodified' if gesture_only else None,
            'short_screen_gate':({'rotation_mse_at_most_reference':True,
                                  ('arm_jerk_at_most_reference_fraction' if isolated_low_t
                                   else 'arm_jerk_at_most_reference'):0.95 if isolated_low_t else True,
                                  'all_expression_predictions_bitwise_equal_unmodified':True,
                                  'gesture_speed_ratio_to_gt_range':
                                      ['at_least_95pct_of_reference',1.2] if isolated_low_t else [0.9,1.2]}
                                 if gesture_only else None),
            'original_train_indices':original_train_indices,
            'additional_unique_train_indices':additional_indices,
            'first_8_batches_identical_to_prior_screen':True,
            'gesture_temporal_loss_multiplier':4 if gesture_x4 else 1,
            'gesture_derivative_time_balance':('factor=(0.5/max(t,0.1))^2, range [0.25,25], detached; top-k tail unchanged'
                                               if time_balance else None),
            'original_gesture_temporal_weights':original_temporal_weights,
            'effective_gesture_temporal_weights':{name:float(getattr(opt,name)) for name in original_temporal_weights}})

        trainer=DDPMTrainer_beat.__new__(DDPMTrainer_beat)
        trainer.opt,trainer.device,trainer.epoch=opt,opt.device,4
        trainer.encoder,trainer.diffusion=model,FlowMatching(opt)
        trainer.mse_criterion=torch.nn.MSELoss(reduction='none')
        trainer.axis_angle_mean=torch.from_numpy(stats['stats__axis_angle_mean.npy']).float()
        trainer.axis_angle_std=torch.from_numpy(stats['stats__axis_angle_std.npy']).float().clamp_min(.01)
        trainer.face_std=stats['stats__facial52__json_std.npy']
        trainer.opt_encoder=optimizer
        previous_preserved_logs=(
            [json.loads(line) for line in (BASE/'optimizer_state_screen/training.jsonl').read_text().splitlines()]
            if diverse_targets and not gesture_x4 else None)
        diverse_control_logs=(
            [json.loads(line) for line in (BASE/'optimizer_state_diverse_screen/training.jsonl').read_text().splitlines()]
            if gesture_x4 or time_balance or low_lr else None)
        gesture_control_logs=(
            [json.loads(line) for line in (BASE/'gesture_only_low_lr_screen/training.jsonl').read_text().splitlines()]
            if isolated_low_t else None)
        if isolated_low_t:
            assert len(gesture_control_logs)==64
        if diverse_targets:
            assert len(diverse_control_logs if gesture_x4 or time_balance or low_lr else previous_preserved_logs)==64
        status('TRAINING',total_steps=64)
        for step,ids in enumerate(protocol['schedule']):
            model.train()
            data,cond,trainer.in_sem=batch([row_banks[step//8][i] for i in ids],opt.device)
            torch.manual_seed(100000+step)
            prefix=history_condition(data[1],torch.zeros_like(data[1]),False)
            paired=tensor_hash(prefix['outpainting_mask'],prefix['gt'][...,141:],torch.cuda.get_rng_state())
            trainer.forward(data,add_cond=cond,inpaint_dict=prefix)
            paired+=tensor_hash(trainer.fm_training_times,torch.cuda.get_rng_state())
            if gesture_x4 or time_balance or low_lr:
                assert paired==diverse_control_logs[step]['paired_rng_mask_face_sha256'],('Candidate condition/RNG drift',step)
                if isolated_low_t:
                    assert paired==gesture_control_logs[step]['paired_rng_mask_face_sha256'],('E-030 control RNG drift',step)
            elif not diverse_targets or step<8:
                assert paired==logged[step]['paired_rng_mask_face_sha256'],('RNG or condition drift',step)
            with balanced_gesture_derivatives(trainer) if time_balance else nullcontext():
                losses=trainer.update(step_optimizer=not gesture_only)
            if gesture_only:
                # Match the full-model first-step gradient scale, then keep only
                # the gesture Adam update. None gradients prevent Adam state drift.
                trainer.clip_norm([model])
                for name,param in model.named_parameters():
                    if not name.startswith('encoder_ges.'):
                        param.grad=None
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                # Train-mode BatchNorm may mutate running statistics even when
                # parameters have no optimizer step; preserve the source model.
                with torch.no_grad():
                    for name,buf in model.named_buffers():
                        if name in original_non_gesture:
                            buf.copy_(original_non_gesture[name].to(buf.device))
            if step==0 and not gesture_x4 and not time_balance and not jerk_x4:
                diff=max(abs(losses[k]-logged[0]['losses'][k]) for k in logged[0]['losses'])
                assert diff<1e-5,('First-loss mismatch',diff)
            if step==0 and gesture_x4:
                reference=diverse_control_logs[0]['losses']
                for key in ('loss_model_pred','loss_x0_rec','loss_expression_vel','loss_expression_acc','loss_expression_jerk'):
                    assert abs(losses[key]-reference[key])<1e-5,(key,'unexpected first-step change')
                for key in ('loss_vel_rec','loss_acc_rec','loss_jerk_rec','loss_temporal_tail'):
                    assert abs(losses[key]-4*reference[key])<1e-4,(key,'gesture multiplier mismatch')
            if step==0 and time_balance:
                reference=(gesture_control_logs if isolated_low_t else diverse_control_logs)[0]['losses']
                for key in ('loss_model_pred','loss_x0_rec','loss_temporal_tail',
                            'loss_expression_vel','loss_expression_acc','loss_expression_jerk'):
                    assert abs(losses[key]-reference[key])<1e-5,(key,'unexpected first-step change')
                if isolated_low_t:
                    assert any(abs(losses[key]-reference[key])>1e-5
                               for key in ('loss_vel_rec','loss_acc_rec','loss_jerk_rec'))
            if step==0 and low_lr and not jerk_x4 and not time_balance:
                reference=diverse_control_logs[0]['losses']
                assert max(abs(losses[key]-reference[key]) for key in reference)<1e-5
            if step==0 and jerk_x4:
                control_logs=[json.loads(line) for line in
                    (BASE/'gesture_only_low_lr_screen/training.jsonl').read_text().splitlines()]
                assert len(control_logs)==64 and paired==control_logs[step]['paired_rng_mask_face_sha256']
                reference=control_logs[0]['losses']
                assert abs(losses['loss_jerk_rec']-4*reference['loss_jerk_rec'])<1e-4
                for key in reference:
                    if key not in ('loss_jerk_rec','final_loss'):
                        assert abs(losses[key]-reference[key])<1e-5,(key,'unexpected first-step change')
            if diverse_targets and not gesture_x4 and not time_balance and not low_lr and step<8:
                diff=max(abs(losses[k]-previous_preserved_logs[step]['losses'][k])
                         for k in previous_preserved_logs[step]['losses'])
                assert diff<1e-5,('First 8 batches did not replay',step,diff)
            assert all(np.isfinite(value) for value in losses.values())
            assert all(torch.isfinite(param).all() for param in model.parameters())
            time_factors=(time_balance_factors(trainer.fm_training_times).cpu().tolist()
                          if time_balance else None)
            with (OUT/'training.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps({'step':step+1,'paired_rng_mask_face_sha256':paired,
                                         'time_factors':time_factors,'losses':losses})+'\n')
            if step==0 or (step+1)%16==0:
                status('TRAINING',step=step+1,loss=losses['final_loss'])
        if gesture_only:
            for name,param in model.named_parameters():
                assert int(optimizer.state[param]['step'])==(819 if name.startswith('encoder_ges.') else 755)
            for name,value in model.state_dict().items():
                if name in original_non_gesture:
                    assert torch.equal(value.cpu(),original_non_gesture[name]),('Non-gesture state drift',name)
        else:
            assert {int(v['step']) for v in optimizer.state.values()}=={819}
        model.zero_grad(set_to_none=True)
        model.eval(); adapted_hash=state_hash(model)

        sampler=FlowMatching(opt)
        arrays={}; rows=[]
        @torch.inference_mode()
        def sample(offset,previous,seed):
            data,cond,_=batch(val_rows[offset],opt.device)
            prefix=intervention(data[1],previous,'rolling')
            torch.manual_seed(seed+offset*100003)
            kwargs={'audio_emb':data[0],'person_id':data[2],
                'length':torch.full((4,),34,device=opt.device,dtype=torch.long),
                'add_cond':cond,'pe_type':opt.PE,'y':prefix}
            pred=sampler.sample_with_inpaint(model,data[1].shape,kwargs,prefix,progress=False,device=opt.device)
            assert torch.isfinite(pred).all()
            known=prefix['outpainting_mask']
            torch.testing.assert_close(pred[known],prefix['gt'][known],atol=0,rtol=0)
            return pred,data[1]
        def metrics(pred,target):
            result=extra_metrics(pred,target,stats)
            result.update(grouped_metrics(pred,target,stats))
            return result
        label='gesture_only_low_t' if isolated_low_t else 'gesture_only_jerk_x4' if jerk_x4 else 'gesture_only_low_lr' if gesture_only else 'low_lr' if low_lr else 'time_balance' if time_balance else 'gesture_x4' if gesture_x4 else 'unique_data' if diverse_targets else 'preserved_adam'
        for seed in (1234,5678):
            previous=None; predictions=[]; targets=[]
            for offset in range(6):
                previous,target=sample(offset,previous,seed)
                predictions.append(previous.cpu().numpy()); targets.append(target.cpu().numpy())
                status('EVALUATING',seed=seed,windows_per_chain=offset+1)
            pred,target=np.stack(predictions),np.stack(targets)
            arrays[f'{label}__{seed}']=pred
            if 'target' in arrays:
                np.testing.assert_array_equal(arrays['target'],target)
            else:
                arrays['target']=target
            for chain,selected in enumerate(protocol['chains']['val']):
                rows.append({'seed':seed,'chain_start':selected['start'],
                             'metrics':metrics(pred[1:,chain],target[1:,chain])})
        assert state_hash(model)==adapted_hash
        with np.load(SCREEN/'outputs.npz',allow_pickle=False) as saved:
            np.testing.assert_array_equal(arrays['target'],saved['target'])
            if gesture_only:
                for seed in (1234,5678):
                    np.testing.assert_array_equal(
                        arrays[f'{label}__{seed}'][...,141:],
                        saved[f'unmodified__{seed}'][...,141:])
        pred=np.concatenate([arrays[f'{label}__{seed}'][1:].reshape(-1,34,192) for seed in (1234,5678)])
        target=np.concatenate([arrays['target'][1:].reshape(-1,34,192)]*2)
        aggregate=metrics(pred,target)
        references={name:archived['arms'][name] for name in ('unmodified','gt_history')}
        if diverse_targets:
            prior=json.loads((BASE/'optimizer_state_screen/report.json').read_text())
            assert prior['status']=='BOUNDED_SCREEN_COMPLETE_NOT_PILOT_APPROVAL'
            references['preserved_adam']={'aggregate':prior['aggregate'],'rows':prior['rows']}
        if gesture_x4 or time_balance or low_lr:
            control=json.loads((BASE/'optimizer_state_diverse_screen/report.json').read_text())
            assert control['status']=='BOUNDED_SCREEN_COMPLETE_NOT_PILOT_APPROVAL'
            references['unique_data']={'aggregate':control['aggregate'],'rows':control['rows']}
        if gesture_only:
            control=json.loads((BASE/'low_lr_screen/report.json').read_text())
            assert control['status']=='BOUNDED_SCREEN_COMPLETE_NOT_PILOT_APPROVAL'
            references['low_lr']={'aggregate':control['aggregate'],'rows':control['rows']}
        if jerk_x4 or isolated_low_t:
            control=json.loads((BASE/'gesture_only_low_lr_screen/report.json').read_text())
            assert control['status']=='BOUNDED_SCREEN_COMPLETE_NOT_PILOT_APPROVAL'
            references['gesture_only_low_lr']={'aggregate':control['aggregate'],'rows':control['rows']}
        comparisons={}
        for name in references:
            reference=references[name]
            comparisons[f'{label}_vs_{name}']={
                'percent_change':{key:100*(aggregate[key]/max(reference['aggregate'][key],1e-12)-1) for key in METRICS},
                'paired_directions':{key:paired_direction(rows,reference['rows'],key) for key in METRICS}}
        np.savez_compressed(OUT/'outputs.npz',**arrays)
        short_screen_gate=None
        saved_candidate=False
        if gesture_only:
            baseline=references['gesture_only_low_lr' if (jerk_x4 or isolated_low_t) else 'unmodified']['aggregate']
            jerk_limit=(.95 if isolated_low_t else 1.)*baseline['arm_interior_jerk_rms_deg_per_frame3']
            speed_min=(.95*baseline['gesture_speed_ratio_to_gt'] if isolated_low_t else .9)
            short_screen_gate={
                'rotation_mse_at_most_reference':aggregate['rotation_geodesic_mse_rad2']<=baseline['rotation_geodesic_mse_rad2'],
                ('arm_jerk_at_most_95pct_reference' if isolated_low_t else 'arm_jerk_at_most_reference'):
                    aggregate['arm_interior_jerk_rms_deg_per_frame3']<=jerk_limit,
                'all_expression_predictions_bitwise_equal_unmodified':True,
                'gesture_speed_ratio_to_gt_in_range':speed_min<=aggregate['gesture_speed_ratio_to_gt']<=1.2}
            if all(short_screen_gate.values()):
                torch.save({'encoder':{name:value.detach().cpu().clone()
                                       for name,value in model.state_dict().items()},
                            'config':source_config,
                            'source_checkpoint_sha256':protocol['checkpoint_sha256'],
                            'status':'SCREEN_CANDIDATE_NOT_PRODUCTION'},
                           OUT/'screen_candidate_weights.pt')
                saved_candidate=True
        save('report.json',{'status':'BOUNDED_SCREEN_COMPLETE_NOT_PILOT_APPROVAL',
            'initial_state_sha256':initial_hash,'adapted_state_sha256':adapted_hash,
            'optimizer_steps_before':755,'optimizer_steps_after':819,
            'optimizer_steps_after_non_gesture':755 if gesture_only else 819,
            'short_screen_gate':short_screen_gate,'screen_candidate_weights_saved':saved_candidate,
            'archived_fresh_control_source':str(SCREEN/'summary.json'),
            'aggregate':aggregate,'rows':rows,'references':{name:value['aggregate'] for name,value in references.items()},
            'comparisons':comparisons,'source_checkpoint_unchanged':file_hash(checkpoint)==protocol['checkpoint_sha256'],
            'training_source_unchanged':pilot.code_fingerprint()==protocol['source_code_sha256'],
            'limitations':('One pretrained initialization; 512 targets and 64 updates; compared with gesture-only low-LR control, only bounded FM-time weighting of gesture velocity/acceleration/jerk differs. Shared/expression state frozen. Four selected validation chains/two seeds; saved weights, if any, are not production. This does not establish the cause of jitter or long-form quality.'
                           if isolated_low_t else
                           'One pretrained initialization; 512 targets and 64 updates; compared with gesture-only low-LR control, only gesture jerk weight is x4. Shared/expression state frozen. Four selected validation chains/two seeds; candidate weights if saved are not production. Reversal, motion spread and full100 must be checked before any promotion.'
                           if jerk_x4 else
                           'One pretrained initialization; 512 unique train indices, same schedule/RNG and loss as low-LR full-model control; only gesture branch receives optimizer updates, while non-gesture BatchNorm buffers are restored each step. Four selected validation chains and two seeds; saved weights, if any, are short-screen candidates only, not production or generalization evidence.'
                           if gesture_only else
                           'One pretrained initialization; 512 unique train indices, same schedule/RNG and loss as diverse-data control; only LR is one tenth. Four selected validation chains and two seeds; no adapted weights saved or generalization claim.'
                           if low_lr else
                           'One pretrained initialization; 512 unique train indices, same schedule and RNG as diverse-data control. Only three gesture derivative losses receive bounded time weighting; top-k tail, expression, x0 and main terms unchanged. Four selected validation chains and two seeds; no adapted weights saved or generalization claim.'
                           if time_balance else
                           'One pretrained initialization; 512 unique train indices, same schedule and RNG as unique-data control; four gesture temporal weights jointly multiplied by four. Four selected validation chains and two seeds. This is a bounded weight-group screen, not a single-loss attribution or generalization claim. No adapted weights saved.'
                           if gesture_x4 else
                           'One pretrained initialization; 512 unique train indices but data distribution/selection also differs from repeated subset; 4 selected validation chains and 2 seeds. First 8 batches and random stream match prior; later GT condition values necessarily differ. No adapted weights saved or generalization claim.'
                           if diverse_targets else
                           'One pretrained initialization; 64 reused training targets, 4 selected validation chains and 2 noise seeds. Archived fresh arm was not rerun; first loss and all training RNG/conditions were paired to its log. No adapted weights saved or generalization claim.'),
            'seconds':time.perf_counter()-started})
        status('COMPLETE',aggregate=aggregate,comparisons=comparisons)
    except Exception as error:
        status('FAILED',error=repr(error))
        raise


if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--diverse-targets']:
        main(diverse_targets=True)
    elif sys.argv[1:]==['--gesture-x4']:
        main(diverse_targets=True,gesture_x4=True)
    elif sys.argv[1:]==['--time-balance']:
        main(diverse_targets=True,time_balance=True)
    elif sys.argv[1:]==['--low-lr']:
        main(diverse_targets=True,low_lr=True)
    elif sys.argv[1:]==['--gesture-only-low-lr']:
        main(diverse_targets=True,low_lr=True,gesture_only=True)
    elif sys.argv[1:]==['--gesture-only-jerk-x4']:
        main(diverse_targets=True,low_lr=True,gesture_only=True,jerk_x4=True)
    elif sys.argv[1:]==['--gesture-only-low-t']:
        main(diverse_targets=True,low_lr=True,gesture_only=True,time_balance=True,isolated_low_t=True)
    elif not sys.argv[1:]:
        main()
    else:
        raise SystemExit('Usage: probe_v5_adam_state.py [--diverse-targets|--gesture-x4|--time-balance|--low-lr|--gesture-only-low-lr|--gesture-only-jerk-x4|--gesture-only-low-t]')
