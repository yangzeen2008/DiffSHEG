"""Only the new asymmetric frozen composition; no legacy suites or real models."""
import copy
import time
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from utils.c010_arm_dual_executor import ExecutorError,arm_coordinates,make_noise_schedule
from utils.c010_frozen_field_composition_v1 import FrozenFieldComposition

A=arm_coordinates()[0]
P=next(i for i in range(192) if i not in arm_coordinates())


class FixedField(nn.Module):
    calls=0
    instances=0
    def __init__(self,coefficients,*,trace=False,damage=None):
        super().__init__();FixedField.instances+=1
        self.coefficients=nn.Parameter(torch.tensor(coefficients,dtype=torch.float32))
        self.register_buffer('fixed_buffer',torch.tensor([.75]))
        self.opt=SimpleNamespace(fm_prefix_condition=True,split_pos=141,visualize_unify_x0_step=False,
            classifier_free=False,expression_only=False,gesture_only=False,expCondition_gesture_only=None)
        self.trace=trace;self.seen=[];self.damage=damage;self.damaged=False

    def forward(self,x,timesteps,audio_emb,person_id,length,y,**kwargs):
        FixedField.calls+=1
        if self.trace:
            self.seen.append(dict(state=x[0][:,[A,P]].clone(),prefix=y['gt'][0][:,[A,P]].clone(),
                                  t=timesteps.item()))
        if self.damage and not self.damaged:
            self.damaged=True
            if self.damage=='input':x.add_(1)
            elif self.damage=='rng':torch.rand(1)
            elif self.damage=='buffer':self.fixed_buffer.add_(1)
            elif self.damage=='parameter_data':self.coefficients.data[1].add_(.1)
            elif self.damage=='exception':raise RuntimeError('Deliberate synthetic field exception')
            elif self.damage=='nonfinite':return torch.full_like(x,float('nan'))
        c=self.coefficients
        history=y['gt'][...,[A,P]].mean(dim=(1,2),keepdim=True)
        output=c[0]*x+c[1]+c[4]*history
        output[...,A]+=c[2]*x[...,P]
        output[...,P]+=c[3]*x[...,A]
        return output


def parents(r=(.1,-.07,.3,-.2,.04),n=(.35,.21,-.6,.8,.12),**kwargs):
    return FixedField(r,**kwargs),FixedField(n,**kwargs),FixedField(n,**kwargs)


def inputs():
    return [dict(audio_emb=torch.zeros(1,34,2),person_id=torch.zeros(1,1,dtype=torch.long),
                 length=torch.tensor([34]),pe_type='pe_sinu') for _ in range(4)]


def run(executor,**kwargs):
    return executor.run(inputs(),make_noise_schedule(1,271027),deadline_monotonic=time.monotonic()+90,**kwargs)


class CompositionChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_constant_fields_match_closed_form_and_own_prefixes(self):
        models=parents(r=(0,.25,0,0,0),n=(0,-.5,0,0,0))
        executor=FrozenFieldComposition(*models)
        noises=make_noise_schedule(1,271027)
        expected=torch.cat([z.initial[:,0 if i==0 else 20:30] for i,z in enumerate(noises)],dim=1)
        rng=torch.random.get_rng_state().clone()
        output=run(executor)
        r,n,a=[output['tracks'][key] for key in ('reference','native','composite')]
        # dx/dt=constant over descending time1->0 has the analytic solution z-c.
        # Bound forward error instead of a fixed absolute tolerance:50 state
        # additions plus rounded increments and the final analytic comparison.
        # gamma_(2N+8)*(|z|+|c|) conservatively covers those FP32 operations.
        # It is not a motion-quality tolerance and changes no solver arithmetic.
        unit=torch.finfo(torch.float32).eps/2
        operations=2*50+8
        gamma=operations*unit/(1-operations*unit)
        for track,c in [(r,.25),(n,-.5)]:
            bound=gamma*(expected.abs()+abs(c))
            self.assertTrue(torch.all((track['committed']-(expected-c)).abs()<=bound))
        self.assertTrue(torch.equal(a['committed'][...,executor.arm],n['committed'][...,executor.arm]))
        self.assertTrue(torch.equal(a['committed'][...,executor.protected],r['committed'][...,executor.protected]))
        for track in (r,n,a):
            self.assertEqual(track['committed'].shape,(1,60,192))
            self.assertFalse(track['committed'].requires_grad)
            for window in range(1,4):
                self.assertTrue(torch.equal(track['prefix_history'][window]['gt'][:,:20],track['windows'][window-1][:,10:30]))
                self.assertTrue(torch.equal(track['windows'][window][:,:20],track['prefix_history'][window]['gt'][:,:20]))
        self.assertEqual(output['counts'],{key:dict(entered=800,returned=800) for key in ('reference','native','composite')})
        self.assertEqual(output['ownership'],dict(stage_protected_values=4569600,history_protected_values=10080,committed_protected_values=10080))
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
        self.assertTrue(all(not p.requires_grad and p.grad is None for model in models for p in model.parameters()))

    def test_coupled_stage_ownership_is_not_endpoint_splice_and_reference_is_independent(self):
        models=parents(trace=True);executor=FrozenFieldComposition(*models)
        output=run(executor);r,n,a=[output['tracks'][key] for key in ('reference','native','composite')]
        for index in range(800):
            self.assertEqual(models[0].seen[index]['t'],models[2].seen[index]['t'])
            self.assertTrue(torch.equal(models[0].seen[index]['state'][:,1],models[2].seen[index]['state'][:,1]))
        # Equal time does not make k2/k3 the same reference state.
        self.assertEqual(models[0].seen[1]['t'],models[0].seen[2]['t'])
        self.assertFalse(torch.equal(models[0].seen[1]['state'][:,1],models[0].seen[2]['state'][:,1]))
        self.assertTrue(torch.equal(models[2].seen[2]['state'][:,1],models[0].seen[2]['state'][:,1]))
        self.assertFalse(torch.equal(models[2].seen[2]['state'][:,1],models[0].seen[1]['state'][:,1]))
        self.assertFalse(torch.equal(a['committed'][...,executor.arm],n['committed'][...,executor.arm]))
        self.assertFalse(torch.equal(n['committed'][...,executor.protected],r['committed'][...,executor.protected]))
        for i in range(1,4):
            self.assertTrue(torch.equal(models[2].seen[200*i]['prefix'][:20],a['windows'][i-1][0,10:30][:,[A,P]]))
        # Null unlike-field intervention: three independently owned identical
        # fields must reproduce the same native sequence, not a zero-head proxy.
        coeff=models[0].coefficients.detach().tolist()
        same=FrozenFieldComposition(*parents(r=coeff,n=coeff))
        null=run(same)['tracks']
        self.assertTrue(torch.equal(null['reference']['committed'],null['native']['committed']))
        self.assertTrue(torch.equal(null['reference']['committed'],null['composite']['committed']))
        self.assertTrue(torch.equal(null['reference']['committed'],r['committed']))

    def test_native_pair_and_model_ownership_are_strict(self):
        r,n,a=parents();a.coefficients.data[0].add_(.1)
        with self.assertRaisesRegex(ExecutorError,'Native/composite'):FrozenFieldComposition(r,n,a)
        r,n,a=parents();a.coefficients=n.coefficients
        with self.assertRaisesRegex(ExecutorError,'storage'):FrozenFieldComposition(r,n,a)
        r,n,a=parents();a.opt=n.opt
        with self.assertRaisesRegex(ExecutorError,'options'):FrozenFieldComposition(r,n,a)

    def test_graph_deadline_and_cancel_reject_before_fields(self):
        for kind in ('graph','deadline','cancel'):
            with self.subTest(kind=kind):
                ex=FrozenFieldComposition(*parents());before=FixedField.calls
                with self.assertRaises(ExecutorError):
                    ex.run(inputs(),make_noise_schedule(1,271027),
                        deadline_monotonic=time.monotonic()+(-1 if kind=='deadline' else 90),
                        cancelled=(lambda:True) if kind=='cancel' else None,build_graph=(kind=='graph'))
                self.assertEqual(FixedField.calls,before);self.assertTrue(ex.poisoned)
                self.assertFalse(ex._lock.locked())

    def test_bad_fields_are_rejected_and_inputs_or_rng_do_not_leak(self):
        for damage in ('input','buffer','rng','nonfinite','exception'):
            with self.subTest(damage=damage):
                models=parents();models[0].damage=damage;ex=FrozenFieldComposition(*models)
                row=inputs();noises=make_noise_schedule(1,271027);noise=noises[0].initial.clone()
                rng=torch.random.get_rng_state().clone()
                with self.assertRaises((ExecutorError,RuntimeError)):
                    ex.run(row,noises,deadline_monotonic=time.monotonic()+90)
                self.assertTrue(torch.equal(noises[0].initial,noise))
                self.assertTrue(torch.equal(torch.random.get_rng_state(),rng))
                self.assertEqual(ex.last_counts['reference']['entered'],1)
                self.assertEqual(ex.last_counts['reference']['returned'],0)
                self.assertEqual(ex.last_counts['native']['entered'],0)
                self.assertTrue(ex.poisoned);self.assertFalse(ex._lock.locked())
                if damage=='buffer':self.assertEqual(models[0].fixed_buffer.item(),.75)
                saved=copy.deepcopy(ex.last_counts)
                with self.assertRaisesRegex(ExecutorError,'cannot be reused'):run(ex)
                self.assertEqual(ex.last_counts,saved)

    def test_parameter_data_writes_cannot_publish_a_success_receipt(self):
        models=parents();models[0].damage='parameter_data';ex=FrozenFieldComposition(*models)
        with self.assertRaisesRegex(ExecutorError,'content mutated'):run(ex)
        self.assertEqual(ex.last_counts['reference'],dict(entered=800,returned=800))
        self.assertTrue(ex.poisoned);self.assertFalse(ex._lock.locked())
        # Parameter restoration is not promised; no output or success receipt
        # may escape, and this owned instance cannot be retried.
        self.assertIsNotNone(ex.last_failure)
