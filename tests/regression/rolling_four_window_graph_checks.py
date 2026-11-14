"""Synthetic prefix slicing and gradient routing for a rolling 20+10+4 chain."""

import unittest

import torch

from utils.window_stitching import (inference_commit_end, make_prefix_inpaint,
                                    resolve_overlap_len)


class RollingFourWindowGraphChecks(unittest.TestCase):
    def test_checkpoint_zero_overlap_resolves_to_twenty_only_for_sequential_inference(self):
        self.assertEqual(resolve_overlap_len(34, 10, 0, auto_overlap=True,
                                             sequential=True, lookahead_frames=4), 20)
        self.assertEqual(resolve_overlap_len(34, 10, 0, auto_overlap=True,
                                             sequential=False, lookahead_frames=4), 0)

    def test_next_prefix_uses_committed_tail_not_lookahead(self):
        previous = torch.arange(34, dtype=torch.float32).view(1, 34, 1).expand(1, 34, 192)
        template = torch.zeros_like(previous)
        condition = make_prefix_inpaint(template, previous, 20, lookahead_frames=4)
        torch.testing.assert_close(condition["gt"][:, :20], previous[:, 10:30])
        self.assertTrue(condition["outpainting_mask"][:, :20].all())
        self.assertFalse(condition["outpainting_mask"][:, 20:].any())
        self.assertTrue(torch.count_nonzero(condition["gt"][:, 20:]) == 0)
        self.assertEqual(float(condition["gt"][0, 19, 0]), 29)

    def test_helper_alone_retains_gradient_to_previous_committed_tail(self):
        previous = torch.randn(1, 34, 192, requires_grad=True)
        condition = make_prefix_inpaint(torch.zeros_like(previous), previous, 20,
                                        lookahead_frames=4)
        condition["gt"][:, :20].sum().backward()
        expected = torch.zeros_like(previous)
        expected[:, 10:30] = 1
        torch.testing.assert_close(previous.grad, expected)

    def test_four_window_units_have_distinct_commits(self):
        self.assertEqual(inference_commit_end(34, 10, 4, final=False), 10)
        self.assertEqual(inference_commit_end(34, 10, 4, final=True), 30)
        outputs = [torch.full((1, 34, 192), float(index)) for index in range(4)]
        for index in range(1, 4):
            condition = make_prefix_inpaint(outputs[index], outputs[index - 1], 20,
                                            lookahead_frames=4)
            torch.testing.assert_close(condition["gt"][:, :20],
                                       outputs[index - 1][:, 10:30])
        committed = torch.cat([output[:, 20:30] for output in outputs], dim=1)
        self.assertEqual(committed.shape, (1, 40, 192))


if __name__ == "__main__":
    unittest.main()
