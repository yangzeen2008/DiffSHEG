"""Exact first E-020 batch: loss-term gradient audit without optimizer updates."""
import json
import os
import time
from types import SimpleNamespace
import numpy as np
import torch

from probe_v5_generated_history import ROOT, OUT as SCREEN, batch, history_condition
from probe_v5_adam_state import OUT
import local_v5_pilot as pilot
from datasets.beat import BeatDataset
from probe_local_v5_gradients import DDPMTrainer_beat, FlowMatching, UniDiffuser, file_hash, state_hash
from utils.gradient_diagnostics import loss_gradient_report


def main(groups=False,times=False,balance=False):
    path=OUT/('first_batch_time_balance_report.json' if balance else
              'first_batch_time_gradient_report.json' if times else
              'first_batch_group_gradient_report.json' if groups else
              'first_batch_gradient_report.json')
    if path.exists():
        raise FileExistsError(path)
    started=time.perf_counter()
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    protocol=json.loads((SCREEN/'protocol.json').read_text())
    checkpoint=ROOT/'checkpoints/beat'/pilot.PILOT/'model/ckpt_e004.tar'
    assert file_hash(checkpoint)==protocol['checkpoint_sha256']
    assert pilot.code_fingerprint()==protocol['source_code_sha256']
    source=torch.load(checkpoint,map_location='cpu')
    opt=SimpleNamespace(**source['config'])
    opt.device,opt.mode,opt.is_train,opt.resume=torch.device('cuda:0'),'test',False,False
    opt.mean_pose_path=str(ROOT/'data/BEAT/beat_cache'/pilot.CACHE/'train')+'/'
    opt.train_data_path=opt.mean_pose_path
    opt.new_cache=opt.rebuild_motion_cache=False
    opt.gradient_diagnostics_every=0; opt.batch_size=8; opt.grad_accum_steps=1
    dataset=BeatDataset(opt,'train',build_cache=False)
    indices=[protocol['chains']['train'][i%8]['start']+1+i//8 for i in protocol['schedule'][0]]
    data,cond,sem=batch([dataset[i] for i in indices],opt.device)
    torch.manual_seed(2468)
    model=UniDiffuser(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,
        aud_latent_dim=opt.audio_latent_dim,style_dim=opt.style_dim,num_frames=opt.n_poses,
        num_layers=opt.num_layers,latent_dim=opt.latent_dim,no_clip=opt.no_clip,
        no_eff=opt.no_eff,pe_type=opt.PE)
    model.load_state_dict(source['encoder'],strict=True); model.to(opt.device).train()
    initial=state_hash(model)
    trainer=DDPMTrainer_beat.__new__(DDPMTrainer_beat)
    trainer.opt,trainer.device,trainer.epoch=opt,opt.device,4
    trainer.encoder,trainer.diffusion=model,FlowMatching(opt)
    trainer.mse_criterion=torch.nn.MSELoss(reduction='none')
    trainer.axis_angle_mean=torch.from_numpy(dataset.mean_pose_axis_angle).float()
    trainer.axis_angle_std=torch.from_numpy(dataset.std_pose_axis_angle).float().clamp_min(.01)
    trainer.face_std=dataset.std_facial; trainer.in_sem=sem
    torch.manual_seed(100000)
    prefix=history_condition(data[1],torch.zeros_like(data[1]),False)
    if times or balance:
        from unittest.mock import patch
        from v5_time_balance import balanced_gesture_derivatives, time_balance_factors
        snapshots={}
        original_rand=torch.rand
        for fixed_time in (.1,.5,.9):
            torch.manual_seed(100000)
            calls=[]
            def fixed_rand(*args,**kwargs):
                if args==(len(indices),) and kwargs=={'device':opt.device}:
                    calls.append(True)
                    return torch.full((len(indices),),fixed_time,device=opt.device)
                return original_rand(*args,**kwargs)
            with patch('models.flow_matching.torch.rand',side_effect=fixed_rand):
                trainer.forward(data,add_cond=cond,inpaint_dict=prefix)
            assert len(calls)==1
            torch.testing.assert_close(trainer.fm_training_times,
                torch.full((len(indices),),fixed_time,device=opt.device))
            losses=trainer.backward_G()
            terms=trainer.loss_terms
            gesture=sum(terms[name] for name in ('loss_vel_rec','loss_temporal_tail','loss_acc_rec','loss_jerk_rec'))
            expression=sum(terms[name] for name in ('loss_expression_vel','loss_expression_acc','loss_expression_jerk'))
            selected={'loss_model_pred':terms['loss_model_pred'],
                      'gesture_temporal_group':gesture,
                      'expression_temporal_group':expression,
                      'loss_x0_rec':terms['loss_x0_rec'],
                      'current_total':trainer.final_loss}
            gradients=loss_gradient_report(selected,model.named_parameters())
            main_norm=gradients['loss_model_pred']['gradient_l2']
            for value in gradients.values():
                value['gradient_l2_ratio_to_main']=value['gradient_l2']/main_norm
            assert all(p.grad is None for p in model.parameters())
            snapshots[str(fixed_time)]={'losses':losses,'gradients':gradients}
            if balance:
                with balanced_gesture_derivatives(trainer):
                    adjusted=trainer.backward_G()
                    adjusted_terms=trainer.loss_terms
                    adjusted_gesture=sum(adjusted_terms[name] for name in
                        ('loss_vel_rec','loss_temporal_tail','loss_acc_rec','loss_jerk_rec'))
                    adjusted_expression=sum(adjusted_terms[name] for name in
                        ('loss_expression_vel','loss_expression_acc','loss_expression_jerk'))
                    adjusted_gradients=loss_gradient_report({
                        'loss_model_pred':adjusted_terms['loss_model_pred'],
                        'gesture_temporal_group':adjusted_gesture,
                        'expression_temporal_group':adjusted_expression,
                        'loss_x0_rec':adjusted_terms['loss_x0_rec'],
                        'current_total':trainer.final_loss},model.named_parameters())
                factor=float(time_balance_factors(trainer.fm_training_times)[0])
                assert 0.25<=factor<=25.
                for name in ('loss_model_pred','loss_temporal_tail','loss_x0_rec',
                             'loss_expression_vel','loss_expression_acc','loss_expression_jerk'):
                    assert abs(adjusted[name]-losses[name])<1e-4,name
                for name in ('loss_vel_rec','loss_acc_rec','loss_jerk_rec'):
                    assert abs(adjusted[name]-factor*losses[name])<1e-3,(name,fixed_time)
                for value in adjusted_gradients.values():
                    value['gradient_l2_ratio_to_main']=value['gradient_l2']/adjusted_gradients['loss_model_pred']['gradient_l2']
                assert all(torch.isfinite(torch.tensor(v['gradient_l2'])) for v in adjusted_gradients.values())
                snapshots[str(fixed_time)]['balanced']={'factor':factor,'losses':adjusted,'gradients':adjusted_gradients}
        with torch.no_grad():
            for name,buffer in model.named_buffers():
                buffer.copy_(source['encoder'][name].to(buffer.device))
        assert state_hash(model)==initial
        assert file_hash(checkpoint)==protocol['checkpoint_sha256']
        result={'scope':('Exact E-020 first GT-history batch at E4 weights, fixed noise/dropout and t=.1,.5,.9; bounded time weighting of gesture derivatives only, no optimizer step.'
                          if balance else
                          'Exact E-020 first GT-history batch at E4 weights, fixed identical endpoint noise/dropout for t=.1,.5,.9; train-mode gradients, no optimizer step.'),
                'checkpoint_sha256':protocol['checkpoint_sha256'],'train_indices':indices,
                'cases':snapshots,'model_state_restored':True,'optimizer_step_called':False,
                'seconds':time.perf_counter()-started,
                'limitations':'Three controlled times on one batch; not a distributional measure of loss influence or closed-loop quality. Top-k tail, expression, x0 and main losses are unchanged.'}
        with path.open('x',encoding='utf-8') as stream:json.dump(result,stream,indent=2)
        print(json.dumps({t:{name:{'ratio':v['gradient_l2_ratio_to_main'],
                                  'cosine':v['cosine_to_first_loss']}
                            for name,v in case['gradients'].items()}
                          for t,case in snapshots.items()},indent=2))
        return
    trainer.forward(data,add_cond=cond,inpaint_dict=prefix)
    losses=trainer.backward_G()
    logged=json.loads((SCREEN/'gt_history_training.jsonl').read_text().splitlines()[0])['losses']
    assert max(abs(losses[name]-logged[name]) for name in logged)<1e-5
    if groups:
        terms=trainer.loss_terms
        gesture=sum(terms[name] for name in ('loss_vel_rec','loss_temporal_tail','loss_acc_rec','loss_jerk_rec'))
        expression=sum(terms[name] for name in ('loss_expression_vel','loss_expression_acc','loss_expression_jerk'))
        grouped={'loss_model_pred':terms['loss_model_pred'],
                 'gesture_temporal_group':gesture,
                 'expression_temporal_group':expression,
                 'loss_x0_rec':terms['loss_x0_rec'],
                 'current_total':trainer.final_loss,
                 'gesture_x2_total':trainer.final_loss+gesture,
                 'gesture_x4_total':trainer.final_loss+3*gesture}
        gradients=loss_gradient_report(grouped,model.named_parameters())
    else:
        gradients=loss_gradient_report(trainer.loss_terms,model.named_parameters())
    main=gradients['loss_model_pred']['gradient_l2']
    for value in gradients.values():
        value['gradient_l2_ratio_to_main']=value['gradient_l2']/main
    trainer.final_loss.backward()
    total=float(torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True))
    prior=json.loads((OUT.parent/'offline_repair_audit/adam_reset.json').read_text())
    assert abs(total-prior['gradient_norm_before_clip'])<1e-3
    for name,param in model.named_parameters():
        assert torch.equal(param.detach().cpu(),source['encoder'][name])
    with torch.no_grad():
        for name,buffer in model.named_buffers():
            buffer.copy_(source['encoder'][name].to(buffer.device))
    assert state_hash(model)==initial
    assert file_hash(checkpoint)==protocol['checkpoint_sha256']
    result={'scope':('Exact first E-020 GT-history batch: grouped counterfactual gradient directions at fixed E4 weights; no optimizer step or model quality conclusion.'
                     if groups else
                     'Exact first E-020 GT-history batch at E4 weights, train-mode forward; per-loss gradients before clipping, no optimizer step.'),
            'checkpoint_sha256':protocol['checkpoint_sha256'],'train_indices':indices,
            'losses':losses,'per_loss':gradients,'total_gradient_norm_before_clip':total,
            'global_clip_limit':.5,'global_clip_scale':min(1.,.5/total),
            'model_state_restored':True,'optimizer_step_called':False,
            'seconds':time.perf_counter()-started,
            'limitations':'One batch at pretrained E4 weights; gradient ratios/cosines do not prove which loss causes 64-step output jitter.'}
    with path.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,indent=2)
    print(json.dumps({'seconds':result['seconds'],'total_gradient_norm_before_clip':total,
        'terms':{name:{k:value[k] for k in ('gradient_l2_ratio_to_main','cosine_to_first_loss')}
                 for name,value in gradients.items()}},indent=2))


if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--groups']:
        main(groups=True)
    elif sys.argv[1:]==['--times']:
        main(times=True)
    elif sys.argv[1:]==['--time-balance']:
        main(balance=True)
    elif not sys.argv[1:]:
        main()
    else:
        raise SystemExit('Usage: audit_v5_loss_gradients.py [--groups|--times|--time-balance]')
