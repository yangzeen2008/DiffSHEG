"""v5 joint expression temporal coverage and non-mutating gradient audits."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from models.flow_matching import FlowMatching
from models.transformer import UniDiffuser
from options.train_options import TrainCompOptions
from tests.regression import motion_repair_checks as baseline
from trainers.ddpm_beat_trainer import DDPMTrainer_beat
from utils.gradient_diagnostics import loss_gradient_report
from utils.prefix_conditioning import make_ground_truth_prefix_condition
from utils.temporal_training import expression_temporal_errors, validate_auxiliary_options


def trainer_fixture():
    torch.manual_seed(1234)
    opt = baseline.PrefixConditioningArchitectureTests._small_opt()
    opt.fm_joint_expression_temporal = True
    opt.fm_prefix_frames,opt.fm_future_lookahead_frames = 20,4
    opt.jerk_loss_weight = 10.
    trainer = DDPMTrainer_beat.__new__(DDPMTrainer_beat)
    trainer.opt,trainer.device,trainer.epoch = opt,torch.device('cpu'),4
    trainer.mse_criterion = nn.MSELoss(reduction='none')
    trainer.face_std = np.full(51,.2,dtype=np.float32)
    trainer.axis_angle_mean,trainer.axis_angle_std = torch.zeros(141),torch.ones(141)
    trainer.real_x0 = torch.randn(2,34,192)*.1
    trainer.fake_x0 = (trainer.real_x0+torch.randn(2,34,192)*.03).requires_grad_()
    trainer.real_noise = torch.zeros(2,34,192)
    trainer.fake_noise = torch.ones(2,34,192,requires_grad=True)*.1
    trainer.src_mask = torch.ones(2,34)
    trainer.fm_prefix_condition = make_ground_truth_prefix_condition(trainer.real_x0,20)
    return trainer


class JointExpressionTests(unittest.TestCase):
    def test_coefficient_scaling_and_no_gesture_gradient(self):
        target = torch.zeros(1,7,5)
        pred = torch.randn_like(target,requires_grad=True)
        a = expression_temporal_errors(pred,target,3,[.1,.2])
        b = expression_temporal_errors(pred,target,3,[.2,.4])
        for one,two in zip(a,b):
            torch.testing.assert_close(two,one*4)
        sum(x.sum() for x in a).backward()
        self.assertEqual(pred.grad[...,:3].abs().max().item(),0)
        self.assertGreater(pred.grad[...,3:].abs().max().item(),0)

    def test_statistics_fail_closed(self):
        pred = torch.zeros(1,7,5)
        for std in ([1.], [0.,1.],[-1.,1.],[float('nan'),1.],[float('inf'),1.]):
            with self.assertRaises(ValueError):
                expression_temporal_errors(pred,pred,3,std)

    def test_joint_loss_detects_expression_jitter_and_keeps_primary_separate(self):
        trainer = trainer_fixture()
        first = trainer.backward_G()
        baseline = sum(first['loss_expression_'+n] for n in ('vel','acc','jerk'))
        x = trainer.fake_x0.detach().clone()
        x[:,20:,141:] += torch.where(torch.arange(14)%2==0,.5,-.5)[None,:,None]
        trainer.fake_x0 = x.requires_grad_()
        logs = trainer.backward_G()
        temporal = sum(trainer.loss_terms['loss_expression_'+n] for n in ('vel','acc','jerk'))
        self.assertGreater(float(temporal),baseline*10)
        grad = torch.autograd.grad(temporal,trainer.fake_x0)[0]
        self.assertGreater(grad[:,20:,141:].abs().max().item(),0)
        self.assertEqual(grad[:,:20].abs().max().item(),0)
        self.assertEqual(grad[:,:,:141].abs().max().item(),0)
        self.assertAlmostEqual(float(trainer.loss_terms['loss_model_pred']),logs['loss_model_pred'],places=6)
        self.assertAlmostEqual(float(sum(trainer.loss_terms.values())),logs['final_loss'],places=4)

    def test_known_prefix_and_padding_do_not_leak(self):
        trainer = trainer_fixture()
        trainer.src_mask[:,30:] = 0
        before = trainer.backward_G()
        x = trainer.fake_x0.detach().clone()
        x[:,:20,141:] = 999
        x[:,30:,141:] = -999
        trainer.fake_x0 = x.requires_grad_()
        after = trainer.backward_G()
        for name in ('vel','acc','jerk'):
            self.assertEqual(before['loss_expression_'+name],after['loss_expression_'+name])

    def test_missing_stats_and_invalid_weights_fail(self):
        trainer = trainer_fixture()
        del trainer.face_std
        with self.assertRaisesRegex(RuntimeError,'statistics'):
            trainer.backward_G()
        for weight in (-1,float('nan'),float('inf')):
            trainer = trainer_fixture()
            trainer.opt.expression_vel_loss_weight = weight
            with self.assertRaises(ValueError):
                trainer.backward_G()

    def test_disabled_ablation_and_zero_weights_agree(self):
        a,b = trainer_fixture(),trainer_fixture()
        a.opt.fm_joint_expression_temporal = False
        for name in ('vel','acc','jerk'):
            setattr(b.opt,'expression_'+name+'_loss_weight',0)
        la,lb = a.backward_G(),b.backward_G()
        self.assertEqual(la,lb)
        self.assertFalse(any(k.startswith('loss_expression_') for k in la))

    def test_old_training_weights_cannot_resume_v5(self):
        trainer = trainer_fixture()
        trainer.opt.mode = 'train'
        with patch('torch.load',return_value={'config':{'training_logic_version':4}}):
            with self.assertRaisesRegex(RuntimeError,'predates'):
                trainer.load('not-opened.tar')

    def test_v4_inference_is_still_available(self):
        trainer = trainer_fixture()
        trainer.opt.mode,trainer.opt.is_train = 'test',False
        trainer.encoder = nn.Linear(2,2)
        checkpoint = {'config':{'training_logic_version':4},
                      'encoder':trainer.encoder.state_dict(),'ep':4}
        with patch('torch.load',return_value=checkpoint):
            self.assertEqual(trainer.load('not-opened.tar')[0],4)

    def test_resume_cannot_silently_change_expression_weight(self):
        from utils.cache_versions import TRAINING_LOGIC_VERSION
        trainer = trainer_fixture()
        trainer.opt.mode,trainer.opt.resume = 'train',True
        checkpoint = {'config':{'training_logic_version':TRAINING_LOGIC_VERSION,
                                 'expression_jerk_loss_weight':999.}}
        with patch('torch.load',return_value=checkpoint):
            with self.assertRaisesRegex(RuntimeError,'expression_jerk_loss_weight'):
                trainer.load('not-opened.tar')

    def test_fresh_cli_enables_v5_and_diagnostics_are_opt_in(self):
        parser = TrainCompOptions()
        parser.initialize()
        opt = parser.parser.parse_args([])
        self.assertTrue(opt.fm_joint_expression_temporal)
        self.assertEqual(opt.gradient_diagnostics_every,0)

    def test_startup_configuration_guards(self):
        trainer = trainer_fixture()
        validate_auxiliary_options(trainer.opt)
        trainer.opt.add_vel_loss = False
        with self.assertRaises(ValueError):
            validate_auxiliary_options(trainer.opt)
        trainer.opt.add_vel_loss = True
        trainer.opt.gradient_diagnostics_every = -1
        with self.assertRaises(ValueError):
            validate_auxiliary_options(trainer.opt)
        trainer.opt.gradient_diagnostics_every = 1
        trainer.opt.multiprocessing_distributed = True
        with self.assertRaises(ValueError):
            validate_auxiliary_options(trainer.opt)

    def test_real_joint_model_three_updates_and_bounded_audit(self):
        trainer = trainer_fixture()
        opt = trainer.opt
        opt.gradient_diagnostics_every,opt.gradient_diagnostics_max_batches = 1,1
        trainer.encoder = UniDiffuser(opt=opt,input_feats=192,audio_dim=128,
            aud_latent_dim=16,style_dim=30,num_frames=34,num_layers=1,latent_dim=32,pe_type=opt.PE)
        trainer.diffusion = FlowMatching(opt)
        trainer.opt_encoder = torch.optim.Adam(trainer.encoder.parameters(),lr=2e-4)
        with tempfile.TemporaryDirectory() as directory:
            opt.model_dir = directory
            for _ in range(3):
                trainer.forward([torch.randn(2,34,128),torch.randn(2,34,192)*.1,torch.zeros(2,30)],inpaint_dict={})
                logs = trainer.update()
                self.assertGreater(logs['loss_expression_jerk'],0)
                self.assertTrue(all(torch.isfinite(p).all() for p in trainer.encoder.parameters()))
            rows = (Path(directory)/'gradient_diagnostics.jsonl').read_text().splitlines()
            self.assertEqual(len(rows),1)
            record = json.loads(rows[0])
            self.assertGreater(record['losses']['loss_expression_jerk']['gradient_l2'],0)
            self.assertEqual(sum(record['flow_time_counts_0_25_50_75_100']),2)


class GradientDiagnosticTests(unittest.TestCase):
    def test_gradients_parameters_and_rng_are_not_mutated(self):
        w = nn.Parameter(torch.tensor([2.]))
        w.grad = torch.tensor([7.])
        rng = torch.random.get_rng_state().clone()
        report = loss_gradient_report({'main':w.square().sum(),'opposite':-w.square().sum()},[('branch.w',w)])
        self.assertEqual(report['main']['gradient_l2'],4.)
        self.assertEqual(report['opposite']['cosine_to_first_loss'],-1.)
        torch.testing.assert_close(w,torch.tensor([2.]))
        torch.testing.assert_close(w.grad,torch.tensor([7.]))
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))

    def test_nonfinite_gradient_is_blocked(self):
        w = nn.Parameter(torch.tensor([0.]))
        with self.assertRaises(FloatingPointError):
            loss_gradient_report({'bad':w.sqrt().sum()},[('w',w)])


if __name__ == '__main__':
    unittest.main()
