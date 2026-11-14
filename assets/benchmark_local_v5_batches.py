"""Bounded full-model batch capacity test; effective batch 256, no saved weights."""
import gc
import json
import time
import numpy as np
import torch
from train_local_v5_paired_short import configure
from probe_local_v5_gradients import (OUT,CHECKPOINT,EXPECTED_HASH,file_hash,cached_batch,
    UniDiffuser,DDPMTrainer_beat,FlowMatching)


def main():
    output=OUT/'batch_capacity.json'
    if output.exists():raise FileExistsError(output)
    assert torch.cuda.is_available() and file_hash(CHECKPOINT)==EXPECTED_HASH
    c=torch.load(CHECKPOINT,map_location='cpu')
    source=c['config'];del c
    bundle=np.load(OUT/'samples.npz',allow_pickle=False)
    report={'scope':'Cached repeated real samples, capacity/compute only; not loader throughput or quality',
        'effective_batch':256,'optimizer_steps_per_size':2,'device':torch.cuda.get_device_name(),
        'precision':'FP32','rows':[]}
    torch.set_num_threads(4)
    for size in (32,64,128,256):
        opt=configure(source,'candidate_a')
        opt.batch_size,opt.grad_accum_steps=size,256//size
        torch.manual_seed(1234)
        model=UniDiffuser(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,
            aud_latent_dim=opt.audio_latent_dim,style_dim=opt.style_dim,num_frames=opt.n_poses,
            num_layers=opt.num_layers,latent_dim=opt.latent_dim,no_clip=opt.no_clip,no_eff=opt.no_eff,pe_type=opt.PE).to(opt.device)
        trainer=DDPMTrainer_beat.__new__(DDPMTrainer_beat)
        trainer.opt,trainer.device,trainer.epoch=opt,opt.device,0
        trainer.encoder,trainer.diffusion=model,FlowMatching(opt)
        trainer.mse_criterion=torch.nn.MSELoss(reduction='none')
        trainer.axis_angle_mean=torch.from_numpy(bundle['stats__axis_angle_mean.npy']).float()
        trainer.axis_angle_std=torch.from_numpy(bundle['stats__axis_angle_std.npy']).float().clamp_min(.01)
        trainer.face_std=bundle['stats__facial52__json_std.npy']
        trainer.opt_encoder=torch.optim.Adam(model.parameters(),lr=opt.lr)
        data,cond,trainer.in_sem=cached_batch(bundle,'train',[0,1000,10000,30000]*(size//4),opt.device)
        torch.cuda.reset_peak_memory_stats()
        times=[]
        free_before,total=torch.cuda.mem_get_info()
        try:
            for step in range(2):
                torch.cuda.synchronize();started=time.perf_counter()
                for micro in range(opt.grad_accum_steps):
                    trainer.forward(data,add_cond=cond,inpaint_dict={})
                    logs=trainer.update(loss_divisor=opt.grad_accum_steps,step_optimizer=micro+1==opt.grad_accum_steps)
                torch.cuda.synchronize();times.append(time.perf_counter()-started)
                assert all(np.isfinite(x) for x in logs.values())
            row={'batch':size,'accumulation':opt.grad_accum_steps,'optimizer_seconds':times,
                'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
                'peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20,'finite':True}
        except torch.cuda.OutOfMemoryError:
            row={'batch':size,'out_of_memory':True}
        report['rows'].append(row)
        print(json.dumps(row),flush=True)
        del trainer,model,data,cond
        gc.collect();torch.cuda.empty_cache()
        output.write_text(json.dumps(report,indent=2),encoding='utf-8')
        if row.get('out_of_memory'):break
        # Leave meaningful headroom for Windows/user applications; don't deliberately fill VRAM.
        free_now,_=torch.cuda.mem_get_info()
        if row['peak_allocated_mib']*1.7*2**20>free_now-1024**3:
            report['larger_batch_skipped_for_headroom']=True
            output.write_text(json.dumps(report,indent=2),encoding='utf-8')
            break
    assert file_hash(CHECKPOINT)==EXPECTED_HASH


if __name__=='__main__':main()
