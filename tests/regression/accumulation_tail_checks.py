"""Microbatch grouping must preserve the sample mean and optimizer step count."""
import unittest
import torch
from utils.training_safety import accumulation_batch_plan,validate_accumulation_checkpoint


class AccumulationTailTests(unittest.TestCase):
    def test_old_accumulation_resume_requires_explicit_binding(self):
        validate_accumulation_checkpoint({'grad_accum_steps':1},1)
        validate_accumulation_checkpoint({'grad_accum_steps':4,'gradient_accumulation_weighting':'sample_mean_v1'},4)
        for config,current in (({'grad_accum_steps':4},4),({'grad_accum_steps':1},4),({'grad_accum_steps':4},1)):
            with self.assertRaises(RuntimeError):validate_accumulation_checkpoint(config,current)
    def test_unequal_microbatches_match_full_batch_gradient(self):
        weight=torch.tensor(1.,requires_grad=True)
        samples=torch.arange(1.,69.)
        direct=torch.autograd.grad(((weight-samples)**2).mean(),weight)[0]
        accumulated=torch.zeros_like(weight)
        for i,start in enumerate(range(0,68,32)):
            part=samples[start:start+32]
            divisor,step=accumulation_batch_plan(i,68,32,8,len(part))
            accumulated+=torch.autograd.grad(((weight-part)**2).mean()/divisor,weight)[0]
            self.assertEqual(step,i==2)
        torch.testing.assert_close(accumulated,direct)

    def test_real_dataset_microbatch_plans_keep_151_steps(self):
        for size in (16,32,64,128,256):
            steps=0
            group_weight=0.
            for i,start in enumerate(range(0,38468,size)):
                count=min(size,38468-start)
                divisor,step=accumulation_batch_plan(i,38468,size,256//size,count)
                group_weight+=1/divisor
                if step:
                    self.assertAlmostEqual(group_weight,1.)
                    group_weight=0.
                    steps+=1
            self.assertEqual(steps,151)

    def test_single_batch_and_equal_groups_are_unchanged(self):
        self.assertEqual(accumulation_batch_plan(0,68,256,1,68),(1.,True))
        self.assertEqual(accumulation_batch_plan(0,256,32,8,32),(8.,False))
        self.assertEqual(accumulation_batch_plan(7,256,32,8,32),(8.,True))

    def test_invalid_dimensions_and_unexpected_batch_fail(self):
        for values in ((-1,68,32,8,32),(0,0,32,8,32),(3,68,32,8,4),
                       (2,68,32,8,32),(0,68,32,0,32)):
            with self.assertRaises(ValueError):accumulation_batch_plan(*values)


if __name__=='__main__':unittest.main()
