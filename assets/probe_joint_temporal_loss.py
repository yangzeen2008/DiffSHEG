"""Synthetic loss-coverage probe, without a model update or remote execution."""
import ast
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tests.regression.motion_repair_checks import PrefixConditioningArchitectureTests
from trainers.ddpm_beat_trainer import DDPMTrainer_beat
from utils.prefix_conditioning import make_ground_truth_prefix_condition


def main():
    out_dir = ROOT / 'bvh_output/root_motion_validation/principal_v4'
    output = out_dir / 'temporal_loss_coverage_probe.json'
    if output.exists():
        raise FileExistsError(output)
    opt = PrefixConditioningArchitectureTests._small_opt()
    for line in (ROOT/'checkpoints/beat/beat_FM_aa_principal_v4_lookahead4_pilot_v1/opt.txt').read_text().splitlines():
        if ': ' not in line:
            continue
        key,value = line.split(': ',1)
        try:
            value = ast.literal_eval(value)
        except (ValueError,SyntaxError):
            pass
        setattr(opt,key,value)
    # Runtime-derived fields are absent from opt.txt. No semantic input in this probe.
    opt.split_pos,opt.sem_rep = 141,None
    # Historical v4 coverage diagnosis, not the new v5 objective.
    opt.fm_joint_expression_temporal = False
    stats = out_dir/'metadata/train'
    trainer = DDPMTrainer_beat.__new__(DDPMTrainer_beat)
    trainer.opt,trainer.epoch = opt,4
    trainer.mse_criterion = torch.nn.MSELoss(reduction='none')
    trainer.axis_angle_mean = torch.from_numpy(np.load(stats/'axis_angle_mean.npy')).float()
    trainer.axis_angle_std = torch.from_numpy(np.maximum(np.load(stats/'axis_angle_std.npy'),.01)).float()
    torch.manual_seed(1234)
    torch.set_num_threads(2)
    trainer.real_x0 = torch.randn(2,34,192)*.1
    trainer.src_mask = torch.ones(2,34)
    trainer.fm_prefix_condition = make_ground_truth_prefix_condition(trainer.real_x0,20)
    trainer.real_noise = torch.zeros_like(trainer.real_x0)
    trainer.fake_noise = torch.zeros_like(trainer.real_x0)
    base = trainer.real_x0+torch.randn_like(trainer.real_x0)*.03
    result = []
    for jitter in (False,True):
        x = base.clone()
        if jitter:
            x[:,20:,141:] += torch.where(torch.arange(14)%2==0,.5,-.5)[None,:,None]
        trainer.fake_x0 = x.requires_grad_()
        logs = trainer.backward_G()
        temporal = trainer.loss_vel_rec+trainer.loss_acc_rec+trainer.loss_jerk_rec+trainer.loss_temporal_tail
        grad = torch.autograd.grad(temporal,trainer.fake_x0)[0]
        result.append({'injected_expression_jitter':jitter,'temporal':float(temporal),
                       'face_gradient_max':float(grad[:,:,141:].abs().max()),
                       'gesture_gradient_max':float(grad[:,:,:141].abs().max()),
                       'x0_loss':logs['loss_x0_rec']})
    assert result[0]['temporal']==result[1]['temporal'] and result[1]['face_gradient_max']==0
    report = {'scope':'Synthetic x0 tensors passed to the actual joint backward_G; not a trained-model parameter-gradient measurement',
              'no_model_or_optimizer_update':True,'results':result}
    output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
