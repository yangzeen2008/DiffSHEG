"""Training-history intervention contract, without GPU or cached data access."""
import sys
import unittest
from pathlib import Path
import torch
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'assets'))
from probe_v5_generated_history import history_condition, train_history_rows
from analyze_v5_history_screen import compare_rows, METRICS
from audit_v5_history_targets import target_seam_stats


class GeneratedHistoryChecks(unittest.TestCase):
    def test_only_known_gesture_base_changes_with_paired_rng(self):
        target = torch.ones(8,34,192)
        previous = torch.full_like(target, 3., requires_grad=True)
        torch.manual_seed(1234); base = history_condition(target, previous, False)
        end = torch.get_rng_state()
        torch.manual_seed(1234); candidate = history_condition(target, previous, True)
        self.assertTrue(torch.equal(end, torch.get_rng_state()))
        self.assertTrue(torch.equal(base['outpainting_mask'], candidate['outpainting_mask']))
        self.assertTrue(torch.equal(base['gt'][...,141:], candidate['gt'][...,141:]))
        mask = base['outpainting_mask'][...,:141]
        torch.testing.assert_close((candidate['gt']-base['gt'])[...,:141][mask], torch.full_like(base['gt'][...,:141][mask],2.))
        self.assertFalse(candidate['gt'].requires_grad)
        self.assertTrue((previous == 3).all())

    def test_future_and_lookahead_do_not_enter_condition(self):
        target = torch.zeros(8,34,192); previous = torch.ones_like(target)
        torch.manual_seed(42); first = history_condition(target, previous, True)
        target[:,20:] = 100; previous[:,30:] = -100
        torch.manual_seed(42); second = history_condition(target, previous, True)
        self.assertTrue(torch.equal(first['gt'], second['gt']))
        self.assertTrue((second['gt'][:,20:] == 0).all())

    def test_training_rows_reject_validation_split(self):
        with self.assertRaises(ValueError): train_history_rows([], 'val')

    def test_history_flatten_order_matches_offset_then_chain(self):
        chains = [{'rows':[(chain,offset) for offset in range(9)]} for chain in range(8)]
        rows = train_history_rows(chains, 'train')
        self.assertEqual(len(rows),64)
        self.assertEqual(rows[:8],[(chain,1) for chain in range(8)])
        self.assertEqual(rows[-1],(7,8))

    def test_bad_history_shape_rejected(self):
        with self.assertRaises(ValueError): history_condition(torch.zeros(8,34,192),torch.zeros(8,30,192),True)

    def test_comparison_requires_matching_seed_and_chain_order(self):
        baseline = [{'seed':1234,'chain_start':500,'metrics':{m:1. for m in METRICS}}]
        candidate = [{'seed':5678,'chain_start':500,'metrics':{m:.5 for m in METRICS}}]
        with self.assertRaises(ValueError): compare_rows(candidate, baseline)
        candidate[0]['seed'] = 1234
        self.assertTrue(all(row['lower']==1 for row in compare_rows(candidate,baseline).values()))

    def test_target_audit_detects_seam_without_changing_interior(self):
        target = np.zeros((2,34,192))
        baseline = target_seam_stats(target,np.zeros(141),np.ones(141))
        target[:,:20,:141:3] = .5
        changed = target_seam_stats(target,np.zeros(141),np.ones(141))
        self.assertAlmostEqual(changed['arm_entry_step_mean_deg'],np.rad2deg(.5))
        self.assertEqual(changed['arm_strict_interior_jerk_rms'],baseline['arm_strict_interior_jerk_rms'])


if __name__=='__main__': unittest.main()
