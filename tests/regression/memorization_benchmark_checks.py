"""Guard the capacity benchmark against future leakage and metric corruption."""
import ast
import unittest
import numpy as np
import torch
from assets import run_v5_memorization_benchmark as bench


class MemorizationBenchmarkChecks(unittest.TestCase):
    def test_conditions_never_expose_unknown_future(self):
        gt = torch.randn(2,34,192)
        changed = gt.clone()
        changed[:,20:] += 100
        for previous in (None,torch.randn_like(gt)):
            first,second = bench.condition(gt,previous),bench.condition(changed,previous)
            for key in first:
                self.assertTrue(torch.equal(first[key],second[key]))
            self.assertEqual(torch.count_nonzero(first['gt'][:,20:]).item(),0)
            self.assertFalse(first['outpainting_mask'][:,20:].any())
            if previous is not None:
                self.assertTrue(torch.equal(first['gt'][:,:20],previous[:,10:30]))

    def test_physical_metrics_identity_and_temporal_perturbation(self):
        bank={'aa_mean':np.zeros(141),'aa_std':np.ones(141),'face_std':np.ones(51)}
        gt=np.zeros((2,34,192))
        t=np.arange(34)
        for j in range(47):
            gt[:,:,3*j]=.12*np.sin(t*.3)
        identical=bench.score(gt,gt,bank)
        self.assertLess(identical['arm_pose_rms_deg'],1e-7)
        self.assertAlmostEqual(identical['arm_jerk_ratio'],1)
        self.assertAlmostEqual(identical['arm_speed_ratio'],1)
        self.assertTrue(identical['pass'])
        bad=gt.copy()
        for j in bench.ARMS:
            bad[:,20:30,3*j]+=.1*np.where(np.arange(10)%2,1,-1)
        self.assertGreater(bench.score(bad,gt,bank)['arm_jerk_ratio'],3)
        # Metrics must ignore the four discarded lookahead frames.
        tail=gt.copy(); tail[:,30:]+=50
        self.assertEqual(bench.score(tail,gt,bank),identical)

    def test_loaded_trainer_method_bodies_are_current_source(self):
        cls=bench.trainer_class()
        self.assertEqual({name for name in cls.__dict__ if name in bench.METHODS},bench.METHODS)
        for name in bench.METHODS:
            self.assertEqual(getattr(cls,name).__code__.co_filename,str(bench.TRAINER))


if __name__=='__main__': unittest.main()
