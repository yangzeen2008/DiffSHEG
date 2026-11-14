"""Verify LR intervention preserves Adam history and paired first-step gradients."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'assets'))
import run_v5_memorization_lr_pair as p

torch = p.torch


class LearningRatePairChecks(unittest.TestCase):
    def test_only_lr_changes_and_first_adam_step_scales_tenfold(self):
        torch.manual_seed(982)
        model = torch.nn.Linear(3, 2).double()
        optimizer = torch.optim.Adam(model.parameters(), lr=.0002)
        x, y = torch.randn(4, 3, dtype=torch.float64), torch.randn(4, 2, dtype=torch.float64)
        def update(m, o):
            o.zero_grad()
            loss = (m(x)-y).square().mean()
            loss.backward()
            gradients = torch.cat([v.grad.flatten() for v in m.parameters()]).clone()
            o.step()
            return loss.item(), gradients
        for _ in range(3):
            update(model, optimizer)
        initial = copy.deepcopy(model.state_dict())
        saved = copy.deepcopy(optimizer.state_dict())
        branches = []
        for lr in (.0002, .00002):
            m = torch.nn.Linear(3, 2).double()
            m.load_state_dict(initial)
            o = torch.optim.Adam(m.parameters(), lr=.0002)
            o.load_state_dict(copy.deepcopy(saved))
            moments = p.set_lr_only(o, lr)
            self.assertEqual(moments, p.c.nested_hash(saved['state']))
            before = torch.cat([v.detach().flatten() for v in m.parameters()])
            loss, gradient = update(m, o)
            delta = torch.cat([v.detach().flatten() for v in m.parameters()])-before
            branches.append((loss, gradient, delta, o.state_dict()))
        self.assertEqual(branches[0][0], branches[1][0])
        torch.testing.assert_close(branches[0][1], branches[1][1], rtol=0, atol=0)
        torch.testing.assert_close(branches[0][2], 10*branches[1][2], rtol=1e-9, atol=1e-15)
        self.assertEqual(p.c.nested_hash(branches[0][3]['state']), p.c.nested_hash(branches[1][3]['state']))
        self.assertEqual({int(v['step']) for v in branches[0][3]['state'].values()}, {4})
        self.assertEqual({int(v['step']) for v in saved['state'].values()}, {3})


if __name__ == '__main__':
    unittest.main()
