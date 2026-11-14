"""Check exact Adam continuation and unchanged inherited numerical helpers."""
import copy
from pathlib import Path
import sys
import unittest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'assets'))
import continue_v5_memorization_benchmark as continuation


class ContinuationChecks(unittest.TestCase):
    def test_adam_resume_matches_uninterrupted_next_update(self):
        torch.manual_seed(71)
        first=torch.nn.Linear(3,2)
        optimizer=torch.optim.Adam(first.parameters(),lr=.0002)
        x=torch.randn(4,3);y=torch.randn(4,2)
        def step(model,opt):
            opt.zero_grad();(model(x)-y).square().mean().backward();opt.step()
        for _ in range(3):step(first,optimizer)
        saved_model=copy.deepcopy(first.state_dict());saved_adam=copy.deepcopy(optimizer.state_dict())
        second=torch.nn.Linear(3,2);second.load_state_dict(saved_model)
        resumed=torch.optim.Adam(second.parameters(),lr=.0002);resumed.load_state_dict(saved_adam)
        self.assertEqual(continuation.nested_hash(optimizer.state_dict()),continuation.nested_hash(resumed.state_dict()))
        step(first,optimizer);step(second,resumed)
        self.assertEqual(continuation.nested_hash(first.state_dict()),continuation.nested_hash(second.state_dict()))
        self.assertEqual(continuation.nested_hash(optimizer.state_dict()),continuation.nested_hash(resumed.state_dict()))

    def test_helpers_are_compiled_from_parent_source(self):
        helpers=continuation.bound_helpers({})
        self.assertEqual(set(helpers),continuation.HELPERS)
        for name,fn in helpers.items():
            original=getattr(fn,'__wrapped__',fn)
            self.assertEqual(original.__code__.co_filename,str(Path(continuation.b.__file__)))
        self.assertEqual(helpers['update'].__globals__['OUT'],continuation.OUT)
        self.assertIs(helpers['evaluate'].__wrapped__.__globals__['save_json'],continuation.save_json)


if __name__=='__main__':unittest.main()
