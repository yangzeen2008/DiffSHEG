"""Check Adam and train-mode buffer isolation across accumulated updates."""
import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'assets'))
import torch
from v5_gesture_isolation_contract import install, verify, is_gesture


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder_aud = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.BatchNorm1d(4))
        self.encoder_exp = torch.nn.Linear(4, 2)
        self.encoder_ges = torch.nn.Linear(6, 3)

    def forward(self, x):
        audio = self.encoder_aud(x)
        face = self.encoder_exp(audio)
        return self.encoder_ges(torch.cat((audio, face.detach()), -1)), face


class IsolationTest(unittest.TestCase):
    def test_moments_buffers_clipping_and_face_survive_accumulation(self):
        torch.manual_seed(138)
        model = Toy()
        optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.01)
        x = torch.randn(8, 3)
        sum(value.square().mean() for value in model(x)).backward()
        optimizer.step(); optimizer.zero_grad(set_to_none=True)
        control = copy.deepcopy(model)
        trainer = SimpleNamespace(encoder=model, opt_encoder=optimizer)
        install(trainer)
        original_gesture = {n: p.detach().clone() for n, p in model.named_parameters() if is_gesture(n)}
        for step in (2, 3):
            for batch in (x[:4], x[4:]):
                sum(value.square().mean() for value in model(batch)).div(2).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), .5)
            optimizer.step(); optimizer.zero_grad(set_to_none=True)
            self.assertEqual(verify(trainer, step)['status'], 'PASS_EXACT')
        self.assertTrue(any(not torch.equal(p, original_gesture[n])
                            for n, p in model.named_parameters() if is_gesture(n)))
        model.eval(); control.eval()
        self.assertTrue(torch.equal(model(x)[1], control(x)[1]))

    def test_first_clipped_gradient_matches_unisolated_control(self):
        torch.manual_seed(139)
        model = Toy(); control = copy.deepcopy(model)
        optimizer = torch.optim.Adam(model.parameters())
        # Initialize all Adam entries before installing a resumed-state policy.
        for parameter in model.parameters():
            optimizer.state[parameter] = {'step': torch.tensor(1.),
                'exp_avg': torch.zeros_like(parameter), 'exp_avg_sq': torch.zeros_like(parameter)}
        install(SimpleNamespace(encoder=model, opt_encoder=optimizer))
        x = torch.randn(8, 3)
        for current in (model, control):
            for batch in (x[:4], x[4:]):
                sum(value.square().mean() for value in current(batch)).div(2).backward()
            torch.nn.utils.clip_grad_norm_(current.parameters(), .5)
        for a, b in zip(model.parameters(), control.parameters()):
            self.assertTrue(torch.equal(a.grad, b.grad))


if __name__ == '__main__':
    unittest.main()
