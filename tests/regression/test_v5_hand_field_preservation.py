"""Verify E140 loss support and identical-RNG teacher isolation."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'assets'))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
# Importing this pure layout must not initialize raw-audio dataset dependencies.
import importlib.util
import types
package=types.ModuleType('datasets');package.__path__=[str(Path(__file__).resolve().parents[2]/'datasets')]
sys.modules.setdefault('datasets',package)
import v5_hand_field_preservation as h


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.opt=SimpleNamespace(expression_only=False,expCondition_gesture_only='pred',gesture_only=True,gesCondition_expression_only=False)
        self.linear=torch.nn.Linear(141,141)
        self.bn=torch.nn.BatchNorm1d(141)
        self.dropout=torch.nn.Dropout(.3)
    def forward(self,x):
        return self.dropout(self.bn(self.linear(x).transpose(1,2)).transpose(1,2))


class PreservationTest(unittest.TestCase):
    def test_gradient_only_free_hand_channels(self):
        x=torch.ones(2,34,192,requires_grad=True)
        teacher=torch.zeros(2,34,141,requires_grad=True)
        mask=torch.ones(2,34);mask[0,:20]=0
        loss=h.field_penalty(x,teacher,mask)
        self.assertAlmostEqual(float(loss),1000*114/192,places=5)
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertEqual(float(x.grad[0,:20].abs().sum()),0)
        others=sorted(set(range(192))-set(h.COLUMNS))
        self.assertEqual(float(x.grad[...,others].abs().sum()),0)
        self.assertGreater(float(x.grad[1,:,list(h.COLUMNS)].abs().sum()),0)

    def test_teacher_does_not_advance_rng_or_buffers(self):
        torch.manual_seed(73)
        model=Toy();plain=copy.deepcopy(model)
        trainer=SimpleNamespace(encoder=SimpleNamespace(encoder_ges=model),backward_G=lambda:{})
        h.install(trainer)
        original={k:v.clone() for k,v in trainer._hand_teacher.state_dict().items()}
        x=torch.randn(2,34,141)
        torch.manual_seed(191);expected=plain(x);expected_rng=torch.get_rng_state()
        torch.manual_seed(191);actual=model(x)
        self.assertTrue(torch.equal(expected_rng,torch.get_rng_state()))
        self.assertTrue(torch.equal(expected,actual))
        self.assertTrue(torch.equal(actual,trainer._hand_teacher_reference))
        self.assertTrue(all(torch.equal(v,trainer._hand_teacher.state_dict()[k]) for k,v in original.items()))
        self.assertTrue(all(not p.requires_grad for p in trainer._hand_teacher.parameters()))
        self.assertEqual(len(model.state_dict()),len(plain.state_dict()))


if __name__=='__main__':unittest.main()
