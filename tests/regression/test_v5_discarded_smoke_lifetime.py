"""Regression: a loop variable must not retain discarded smoke parameters."""
import gc
import unittest
import weakref
import torch


class LifetimeTest(unittest.TestCase):
    def test_optimizer_group_loop_variable_retains_parameters(self):
        model = torch.nn.Linear(4, 2)
        optimizer = torch.optim.Adam(model.parameters())
        reference = weakref.ref(model.weight)
        for group in optimizer.param_groups:
            group['lr'] = .00002
        del model, optimizer
        gc.collect()
        self.assertIsNotNone(reference())
        del group
        gc.collect()
        self.assertIsNone(reference())


if __name__ == '__main__':
    unittest.main()
