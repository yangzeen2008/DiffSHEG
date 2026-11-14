"""One fixed E-020 gradient; analytic Adam deltas only. Never calls optimizer.step."""
import gc
import json
import os
import time
from types import SimpleNamespace
import numpy as np
import torch
from probe_v5_generated_history import ROOT, BASE, OUT as SCREEN, batch, history_condition
from audit_v5_offline_repair import OUT
import local_v5_pilot as pilot
from datasets.beat import BeatDataset
from probe_local_v5_gradients import UniDiffuser, FlowMatching, DDPMTrainer_beat, file_hash, state_hash


def adam_delta(gradient, state, lr=.0002, betas=(.9,.999), eps=1e-8):
    """Non-mutating Adam equation for zero weight decay and no AMSGrad."""
    b1,b2=betas
    m=state.get('exp_avg',torch.zeros_like(gradient))
    v=state.get('exp_avg_sq',torch.zeros_like(gradient))
    step=int(state.get('step',0))+1
    next_m=b1*m+(1-b1)*gradient
    next_v=b2*v+(1-b2)*gradient.square()
    return -(lr/(1-b1**step))*next_m/(next_v.sqrt()/np.sqrt(1-b2**step)+eps)


def main():
    OUT.mkdir(exist_ok=True); path=OUT/'adam_reset.json'
    assert not path.exists()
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
        num_layers=opt.num_layers,latent_dim=opt.latent_dim,no_clip=opt.no_clip,no_eff=opt.no_eff,pe_type=opt.PE)
    model.load_state_dict(source['encoder'],strict=True); model.to(opt.device).train()
    before=state_hash(model)
    trainer=DDPMTrainer_beat.__new__(DDPMTrainer_beat)
    trainer.opt,trainer.device,trainer.epoch=opt,opt.device,4
    trainer.encoder,trainer.diffusion=model,FlowMatching(opt)
    trainer.mse_criterion=torch.nn.MSELoss(reduction='none')
    trainer.axis_angle_mean=torch.from_numpy(dataset.mean_pose_axis_angle).float()
    trainer.axis_angle_std=torch.from_numpy(dataset.std_pose_axis_angle).float().clamp_min(.01)
    trainer.face_std=dataset.std_facial; trainer.in_sem=sem
    torch.manual_seed(100000)
    prefix=history_condition(data[1],torch.zeros_like(data[1]),False)
    trainer.forward(data,add_cond=cond,inpaint_dict=prefix)
    losses=trainer.backward_G()
    original=json.loads((SCREEN/'gt_history_training.jsonl').read_text().splitlines()[0])['losses']
    difference=max(abs(losses[k]-original[k]) for k in original)
    assert difference<1e-5,('First E-020 loss not reproduced',difference)
    trainer.final_loss.backward()
    norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True))
    groups=source['opt_encoder']['param_groups']; assert len(groups)==1
    group=groups[0]
    assert group['weight_decay']==0 and not group['amsgrad']
    assert group['lr']==.0002 and tuple(group['betas'])==(.9,.999) and group['eps']==1e-8
    params=list(model.named_parameters()); assert len(params)==len(group['params'])
    stats={}; used_steps=set(); missing_grad=0
    def accum(key,g,p,fresh,resumed):
        item=stats.setdefault(key,{'count':0,'parameter_sq':0.,'fresh_sq':0.,'resumed_sq':0.,'dot':0.})
        item['count']+=g.numel()
        item['parameter_sq']+=float(p.double().square().sum())
        item['fresh_sq']+=float(fresh.double().square().sum())
        item['resumed_sq']+=float(resumed.double().square().sum())
        item['dot']+=float((fresh.double()*resumed.double()).sum())
    for (name,param),identifier in zip(params,group['params']):
        if param.grad is None: missing_grad+=1; continue
        g=param.grad.detach().cpu(); p=param.detach().cpu()
        state=source['opt_encoder']['state'].get(identifier,{})
        if state:
            assert state['exp_avg'].shape==g.shape and state['exp_avg_sq'].shape==g.shape
            used_steps.add(int(state['step']))
        fresh=adam_delta(g,{})
        resumed=adam_delta(g,state,lr=group['lr'],betas=group['betas'],eps=group['eps'])
        assert torch.isfinite(fresh).all() and torch.isfinite(resumed).all()
        branch='gesture' if 'encoder_ges' in name else 'expression' if 'encoder_exp' in name else 'other_shared'
        accum('all',g,p,fresh,resumed); accum(branch,g,p,fresh,resumed)
    assert used_steps=={755},used_steps
    report_groups={}
    for name,s in stats.items():
        f,r=np.sqrt(s['fresh_sq']),np.sqrt(s['resumed_sq'])
        report_groups[name]={'parameter_count_with_gradient':s['count'],
            'fresh_update_l2':float(f),'preserved_state_update_l2':float(r),
            'fresh_to_preserved_update_norm_ratio':float(f/max(r,1e-30)),
            'update_direction_cosine':float(s['dot']/max(f*r,1e-30)),
            'fresh_update_relative_parameter_norm':float(f/np.sqrt(s['parameter_sq'])),
            'preserved_update_relative_parameter_norm':float(r/np.sqrt(s['parameter_sq']))}
    # Train-mode BatchNorm updates buffers even without optimizer.step. Audit
    # and restore those buffers; never misreport them as parameter updates.
    changed_buffers=[]
    for name,param in model.named_parameters():
        assert torch.equal(param.detach().cpu(),source['encoder'][name]),name
    with torch.no_grad():
        for name,buffer in model.named_buffers():
            original_buffer=source['encoder'][name]
            if not torch.equal(buffer.cpu(),original_buffer):
                changed_buffers.append({'name':name,'max_abs_change':float((buffer.cpu().double()-original_buffer.double()).abs().max())})
                buffer.copy_(original_buffer.to(buffer.device))
    assert state_hash(model)==before and file_hash(checkpoint)==protocol['checkpoint_sha256']
    model.zero_grad(set_to_none=True)
    report={'scope':'Exact first E-020 GT-history batch, one gradient, analytic Adam deltas without parameter updates. Does not establish 64-step causal degradation or quality of a resumed run.',
        'checkpoint_sha256':protocol['checkpoint_sha256'],'train_indices':indices,
        'first_logged_losses_max_abs_difference':difference,'losses':losses,
        'gradient_norm_before_clip':norm,'gradient_clip_limit':.5,
        'preserved_optimizer_previous_steps':sorted(used_steps),'parameters_without_gradient':missing_grad,
        'groups':report_groups,'model_weights_unchanged':True,'optimizer_step_called':False,
        'train_forward_changed_buffers_restored':changed_buffers,
        'seconds':time.perf_counter()-started}
    with path.open('x',encoding='utf-8') as stream:json.dump(report,stream,indent=2)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
