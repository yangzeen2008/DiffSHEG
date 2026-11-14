"""Ensure paired diagnostics do not leak future GT, shift RNG, or mis-scale groups."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import numpy as np

with patch.object(sys,'path',[str(Path(__file__).resolve().parents[2]/'assets')]+sys.path):
    from probe_local_prefix_modalities import intervention,MODES,metrics
    from probe_local_temporal_candidates import grouped_objectives
    from train_local_v5_paired_short import configure,WEIGHT_FIELDS,extra_metrics


class PairedLocalProbeTests(unittest.TestCase):
    def test_short_training_changes_only_declared_candidate_fields(self):
        source={'vel_loss_weight':100.,'acc_loss_weight':50.,'jerk_loss_weight':10.,
                'temporal_tail_loss_weight':25.,'x0_rec_weight':100.,'lr':.0002,
                'fm_prefix_context_noise_std':.02,'net_dim_pose':192,'split_pos':141,
                'flow_matching':True,'add_vel_loss':True}
        saved=source.copy()
        baseline,candidate=configure(source,'baseline'),configure(source,'candidate_a')
        self.assertEqual(source,saved)
        differing={k for k in vars(baseline) if getattr(baseline,k)!=getattr(candidate,k)}
        self.assertEqual(differing,set(WEIGHT_FIELDS)|{'name'})
        for field in WEIGHT_FIELDS:
            self.assertEqual(getattr(candidate,field),10*getattr(baseline,field))
        self.assertFalse(baseline.resume or candidate.resume)
        with self.assertRaises(ValueError):
            configure(source,'invalid_candidate')

    def test_extra_motion_metrics_do_not_reward_known_or_lookahead_motion(self):
        bundle={'stats__axis_angle_mean.npy':np.zeros(141),
                'stats__axis_angle_std.npy':np.ones(141),
                'stats__facial52__json_std.npy':np.ones(51)}
        target=np.random.default_rng(2468).normal(0,.1,(2,34,192))
        before=extra_metrics(target,target,bundle)
        self.assertAlmostEqual(before['gesture_speed_ratio_to_gt'],1.)
        changed=target.copy()
        changed[:,:20]=500
        changed[:,30:]=-500
        self.assertEqual(extra_metrics(changed,target,bundle),before)

    def test_first_window_is_unknown_for_all_modes_and_rng_unchanged(self):
        target=torch.ones(2,34,192)
        rng=torch.random.get_rng_state().clone()
        for mode in MODES:
            condition=intervention(target,None,mode)
            self.assertFalse(condition['outpainting_mask'].any())
            self.assertEqual(condition['gt'].abs().max(),0)
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))

    def test_paired_intervention_uses_committed_history_and_only_named_modality(self):
        target=torch.ones(2,34,192)
        previous=torch.arange(34.).reshape(1,34,1).expand(2,34,192)
        for mode in MODES:
            condition=intervention(target,previous,mode)
            self.assertTrue(condition['outpainting_mask'][:,:20].all())
            self.assertFalse(condition['outpainting_mask'][:,20:].any())
            self.assertEqual(condition['gt'][:,20:].abs().max(),0)
            expected=previous[:,10:30].clone()
            if mode in ('gt_gesture','gt_both'):
                expected[...,:141]=1
            if mode in ('gt_expression','gt_both'):
                expected[...,141:]=1
            torch.testing.assert_close(condition['gt'][:,:20],expected)

    def test_future_gt_and_input_tensors_are_not_modified_or_leaked(self):
        target=torch.randn(2,34,192)
        previous=torch.randn_like(target)
        saved=previous.clone()
        rng=torch.random.get_rng_state().clone()
        for mode in MODES:
            before=intervention(target,previous,mode)
            changed=target.clone()
            changed[:,20:]=999
            after=intervention(changed,previous,mode)
            torch.testing.assert_close(before['gt'],after['gt'])
        torch.testing.assert_close(previous,saved)
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))

    def test_candidate_group_scaling_is_exact_and_differentiable(self):
        keys=('loss_model_pred','loss_x0_rec','loss_vel_rec','loss_acc_rec','loss_jerk_rec',
              'loss_temporal_tail','loss_expression_vel','loss_expression_acc','loss_expression_jerk')
        values=torch.arange(1.,10.,requires_grad=True)
        terms=dict(zip(keys,values.unbind()))
        losses=grouped_objectives(terms)
        gradient=torch.autograd.grad(losses['candidate_g10_e100'],values)[0]
        torch.testing.assert_close(gradient,torch.tensor([1.,1.,10.,10.,10.,10.,100.,100.,100.]))
        self.assertEqual(float(losses['baseline_total']),45.)

    def test_metrics_exclude_known_prefix_and_lookahead(self):
        bundle={'stats__axis_angle_mean.npy':np.zeros(141),
                'stats__axis_angle_std.npy':np.ones(141),
                'stats__facial52__json_std.npy':np.ones(51)}
        target=np.random.default_rng(1234).normal(0,.1,(2,34,192))
        before=metrics(target,target,bundle)
        self.assertLess(before['rotation_geodesic_mse_rad2'],1e-25)
        self.assertEqual(before['expression_mse'],0.)
        changed=target.copy()
        changed[:,:20]=999
        changed[:,30:]=-999
        self.assertEqual(metrics(changed,target,bundle),before)


if __name__=='__main__':
    unittest.main()
