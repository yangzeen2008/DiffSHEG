"""Contract tests for the isolated E-038 training/sampling source experiment."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'assets'))
from v5_matched_temporal_prior import (  # noqa: E402
    GESTURE_DIM, RHO, MatchedTemporalPriorFlowMatching, correlate_gesture,
)


class ZeroField(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.first_input = None

    def forward(self, x, timesteps, **kwargs):
        if self.first_input is None:
            self.first_input = x.detach().clone()
        return torch.zeros_like(x)


def options():
    return SimpleNamespace(split_pos=141, fm_prefix_condition=True,
                           fm_sample_steps=1, fm_solver='euler', fm_transition_blend=0,
                           fm_rotation_speed_limit_deg=0,
                           fm_rotation_smoothing_strength=0, axis_angle=True,
                           rot_6d=False)


class MatchedPriorChecks(unittest.TestCase):
    def test_marginal_and_lag_one_contract(self):
        torch.manual_seed(6001)
        white = torch.randn(256, 34, 192)
        colored = correlate_gesture(white)
        self.assertTrue(torch.equal(colored[:, :, GESTURE_DIM:],
                                    white[:, :, GESTURE_DIM:]))
        self.assertTrue(torch.equal(colored[:, 0, :GESTURE_DIM],
                                    white[:, 0, :GESTURE_DIM]))
        flattened = colored[:, :, :GESTURE_DIM]
        self.assertAlmostEqual(float(flattened.var(unbiased=False)), 1.0, delta=.02)
        self.assertAlmostEqual(float((flattened[:, 1:] * flattened[:, :-1]).mean()),
                               RHO, delta=.02)

    def test_training_bridge_uses_matched_source_without_new_rng_draws(self):
        shape = (2, 34, 192)
        x0 = torch.zeros(shape)
        mask = torch.zeros(shape, dtype=torch.bool)
        mask[:, :20] = True
        prefix = {'gt': x0.clone(), 'outpainting_mask': mask}
        torch.manual_seed(8123)
        white = torch.randn_like(x0)
        expected_times = torch.rand(2)
        expected_next_random = torch.rand(2)
        torch.manual_seed(8123)
        flow = MatchedTemporalPriorFlowMatching(options())
        result = flow.training_losses(ZeroField(), x0, None, {'y': prefix})
        torch.testing.assert_close(result['target'][:, :, :GESTURE_DIM],
                                   correlate_gesture(white)[:, :, :GESTURE_DIM], rtol=0, atol=0)
        self.assertTrue(torch.equal(result['target'][:, :, GESTURE_DIM:],
                                    white[:, :, GESTURE_DIM:]))
        self.assertTrue(torch.equal(result['flow_time'], expected_times))
        self.assertTrue(torch.equal(torch.rand(2), expected_next_random))

    def test_inpaint_known_and_free_gesture_share_one_source_field(self):
        shape = (2, 34, 192)
        gt = torch.zeros(shape)
        mask = torch.zeros(shape, dtype=torch.bool)
        mask[:, :20] = True
        prefix = {'gt': gt, 'outpainting_mask': mask}
        torch.manual_seed(9901)
        white_initial = torch.randn(*shape)
        white_known = torch.randn_like(gt)
        expected_next_random = torch.randn(3)
        expected = correlate_gesture(white_initial)
        torch.manual_seed(9901)
        model = ZeroField()
        flow = MatchedTemporalPriorFlowMatching(options())
        result = flow.sample_with_inpaint(
            model, shape, {'y': prefix}, prefix, progress=False, device='cpu')
        self.assertTrue(torch.equal(model.first_input[:, :, :GESTURE_DIM],
                                    expected[:, :, :GESTURE_DIM]))
        self.assertTrue(torch.equal(model.first_input[:, :20, GESTURE_DIM:],
                                    white_known[:, :20, GESTURE_DIM:]))
        self.assertTrue(torch.equal(model.first_input[:, 20:, GESTURE_DIM:],
                                    white_initial[:, 20:, GESTURE_DIM:]))
        self.assertTrue(torch.equal(result[mask], gt[mask]))
        self.assertTrue(torch.equal(torch.randn(3), expected_next_random))


if __name__ == '__main__':
    unittest.main()
