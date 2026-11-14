"""Bounded counterfactual group-gradient screening; never updates model weights."""
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from probe_local_v5_gradients import (OUT,ROOT,CHECKPOINT,EXPECTED_HASH,file_hash,
    state_hash,cached_batch,UniDiffuser,FlowMatching,DDPMTrainer_beat,loss_gradient_report,
    make_ground_truth_prefix_condition)


def grouped_objectives(terms):
    gesture=sum(terms[n] for n in ('loss_vel_rec','loss_acc_rec','loss_jerk_rec','loss_temporal_tail'))
    expression=sum(terms[n] for n in ('loss_expression_vel','loss_expression_acc','loss_expression_jerk'))
    base=sum(terms.values())
    # Keep main and reconstruction weights unchanged; scale groups, not a sum of norms.
    return {'baseline_total':base,'main':terms['loss_model_pred'],
        'gesture_temporal_group':gesture,'expression_temporal_group':expression,
        'candidate_g10_e10':base+9*gesture+9*expression,
        'candidate_g10_e100':base+9*gesture+99*expression}


def main():
    destination=OUT/'temporal_candidates_report.json'
    if destination.exists():
        raise FileExistsError(destination)
    assert file_hash(CHECKPOINT)==EXPECTED_HASH
    download=json.loads((OUT/'download.json').read_text())
    assert file_hash(OUT/'samples.npz')==download['bundle_sha256']
    bundle=np.load(OUT/'samples.npz',allow_pickle=False)
    manifest=json.loads(bundle['manifest'].tobytes())
    checkpoint=torch.load(CHECKPOINT,map_location='cpu')
    opt=SimpleNamespace(**checkpoint['config'])
    assert opt.axis_angle_stats_id==manifest['splits']['train']['motion']['axis_angle_stats_id']
    opt.device,opt.mode,opt.is_train=torch.device('cuda:0'),'test',False
    opt.mean_pose_path=str(ROOT/'bvh_output/root_motion_validation/principal_v4/metadata/train')
    opt.fm_joint_expression_temporal=True
    opt.expression_vel_loss_weight,opt.expression_acc_loss_weight,opt.expression_jerk_loss_weight=100.,50.,10.
    torch.set_num_threads(4)
    model=UniDiffuser(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,
        aud_latent_dim=opt.audio_latent_dim,style_dim=opt.style_dim,num_frames=opt.n_poses,
        num_layers=opt.num_layers,latent_dim=opt.latent_dim,no_clip=opt.no_clip,no_eff=opt.no_eff,pe_type=opt.PE)
    model.load_state_dict(checkpoint['encoder'],strict=True)
    del checkpoint
    model.to(opt.device).eval()
    before=state_hash(model)
    trainer=DDPMTrainer_beat.__new__(DDPMTrainer_beat)
    trainer.opt,trainer.device,trainer.epoch=opt,opt.device,4
    trainer.encoder,trainer.diffusion=model,FlowMatching(opt)
    trainer.mse_criterion=torch.nn.MSELoss(reduction='none')
    trainer.axis_angle_mean=torch.from_numpy(bundle['stats__axis_angle_mean.npy']).float()
    trainer.axis_angle_std=torch.from_numpy(bundle['stats__axis_angle_std.npy']).float().clamp_min(.01)
    trainer.face_std=bundle['stats__facial52__json_std.npy']
    report={'scope':'Read-only counterfactual gradients at v4 parameters; grouped objectives, no optimizer or default change',
        'checkpoint_sha256':EXPECTED_HASH,'bundle_sha256':download['bundle_sha256'],
        'candidates':{'baseline':[1,1],'g10_e10':[10,10],'g10_e100':[10,100]},
        'candidate_units':'multipliers for existing gesture temporal group including tail, and expression temporal group; primary/x0 unchanged',
        'cosine_reference':'baseline_total, before optimizer/clipping','rows':[]}
    # Same noisy-GT or no-prefix batch used by the previous probe, at each t.
    for split,indices,prefix_length in [('train',[0,1000],20),('train',[10000,30000],0),('val',[0,2000],20)]:
        data,cond,trainer.in_sem=cached_batch(bundle,split,indices,opt.device)
        torch.manual_seed(1234)
        prefix=make_ground_truth_prefix_condition(data[1],prefix_length)
        if prefix_length:
            prefix['gt']=torch.where(prefix['outpainting_mask'],data[1]+.02*torch.randn_like(data[1]),data[1])
        for t in (.1,.5,.9):
            torch.manual_seed(5678)
            original_rand=torch.rand
            calls=[]
            def controlled_rand(*args,**kwargs):
                if args==(2,) and kwargs=={'device':opt.device}:
                    calls.append(True)
                    return torch.full((2,),t,device=opt.device)
                return original_rand(*args,**kwargs)
            with patch('models.flow_matching.torch.rand',side_effect=controlled_rand):
                trainer.forward(data,add_cond=cond,inpaint_dict=prefix)
            assert len(calls)==1
            trainer.backward_G()
            gradients=loss_gradient_report(grouped_objectives(trainer.loss_terms),model.named_parameters())
            assert all(p.grad is None for p in model.parameters())
            report['rows'].append({'split':split,'indices':indices,'prefix_length':prefix_length,'time':t,'gradients':gradients})
            print(json.dumps({'split':split,'time':t,'prefix_length':prefix_length,
                'candidate_cosines':{k:v['cosine_to_first_loss'] for k,v in gradients.items() if k.startswith('candidate')}}),flush=True)
    report['state_sha256_before'],report['state_sha256_after']=before,state_hash(model)
    assert report['state_sha256_after']==before and file_hash(CHECKPOINT)==EXPECTED_HASH
    destination.write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
