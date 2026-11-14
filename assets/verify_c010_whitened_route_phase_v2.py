"""Targeted regression for the newly observed in-forward option-phase fault.

Models reproduce the bound parent's temporary route and finally restoration.
No E9 rerun, real labels, optimizer or updates. Unchanged owner/scorer bodies
are compared as ASTs rather than rerunning their already passed suites.
"""
import argparse
import ast
import copy
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import run_c010_whitened_zero_update_v2 as R
from utils.c010_es_owned_process import bounded_json,file_binding,require


def check():
    start=time.monotonic();p=R.load(R.OUT/'CPU_repair_protocol_v2.json');R.sources_check(p)
    out=R.OUT/'route_phase_CPU_v2';out.mkdir(exist_ok=False)
    # No change to the previously tested process/control/CPU decoder algorithms.
    old_tree=ast.parse((ROOT/'assets/run_c010_whitened_zero_update_v1.py').read_text('utf-8'))
    new_tree=ast.parse(Path(R.__file__).read_text('utf-8'))
    names=('Ledger','owned_pair','expected_gradients','score_arrays','scorer','stage','admit','run')
    for name in names:
        a=next(n for n in old_tree.body if getattr(n,'name',None)==name)
        b=next(n for n in new_tree.body if getattr(n,'name',None)==name)
        require(ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False),'Unchanged algorithm: '+name)
    import torch
    import psutil
    from torch import nn
    from utils.c010_whitened_arm_executor_v2 import WhitenedArmExecutor as Old,WhitenedArmAdapter as OldAdapter
    from utils.c010_whitened_arm_executor_v3 import WhitenedArmExecutor,load_bound_components
    from utils.c010_whitened_original_objective_v2 import original_objective_session
    from utils.c010_original_objective_control import OriginalArmField
    from utils.c010_arm_dual_executor import make_noise_schedule,arm_coordinates
    torch.set_num_threads(1);peak=[0];AD=[0]
    report=dict(real_E9_fields=0,real_original_loss_AD=0,real_updates=0,optimizer_instances=0,real_label_payload_reads=0,
        old_owner_scorer_algorithm_AST_equal=list(names),old_owner_or_connector_suites_rerun=False,real_GPU_fix_validated=False)
    def budget():
        peak[0]=max(peak[0],psutil.Process().memory_info().rss)
        require(time.monotonic()-start<180 and peak[0]<2<<30,'Targeted phase CPU budget')
        require(Parent.calls<=2500 and AD[0]<=2,'New routed fixture field/AD budget')
    base,adapter,_=load_bound_components(p['factory_handoff_binding'])
    class Parent(nn.Module):
        calls=0
        def __init__(self):
            super().__init__()
            self.opt=SimpleNamespace(fm_prefix_condition=True,split_pos=141,expression_only=False,gesture_only=False,
                expCondition_gesture_only=None,visualize_unify_x0_step=0,classifier_free=False,cond_scale=1.)
            self.encoder_ges=nn.Module();self.encoder_ges.out=nn.Linear(512,141)
            with torch.no_grad():
                self.encoder_ges.out.weight.copy_(.0003*torch.sin(torch.arange(141*512).reshape(141,512)*.03))
                self.encoder_ges.out.bias.zero_()
            self.damage=None
        def forward(self,x,timesteps,**kw):
            Parent.calls+=1;budget();saved=(self.opt.expression_only,self.opt.expCondition_gesture_only,self.opt.gesture_only)
            try:
                self.opt.expression_only=True
                history=kw['y']['gt'].mean(dim=(1,2),keepdim=True)
                face=.04*x[...,141:]+.01*history
                self.opt.expression_only=False;self.opt.expCondition_gesture_only='pred'
                if self.damage=='exception':raise RuntimeError('routed fixture exception')
                if self.damage=='wrong_route':self.opt.expCondition_gesture_only='wrong'
                if self.damage=='wrong_option':self.opt.cond_scale=2.
                if callable(self.damage):self.damage()
                seed=.07*x[...,:1]+.04*x[...,6:7]+.03*history+.0001*timesteps[:,None,None]
                hidden=torch.sin(seed+torch.arange(512)[None,None,:]*.01)
                value=torch.cat((self.encoder_ges.out(hidden),face),-1)
            finally:
                self.opt.expression_only,self.opt.expCondition_gesture_only,self.opt.gesture_only=saved
            if self.damage=='persistent':self.opt.gesture_only=True
            return value
    def executor(old=False):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(411025);a=Parent()
        cls=Old if old else WhitenedArmExecutor
        extra=OldAdapter(base,adapter.DC_root,adapter.AC_root) if old else copy.deepcopy(adapter)
        return cls(a,copy.deepcopy(a),base_head=copy.deepcopy(base),adapter=extra,origin='synthetic_fixture')
    def args():
        f=dict(audio_emb=torch.zeros(1,34,128),person_id=torch.nn.functional.one_hot(torch.tensor([0]),30).float(),
            length=torch.tensor([34]),add_cond={'pretrain_aud_feat':torch.zeros(1,34,1024)},pe_type='pe_sinu')
        motion=.03*torch.sin(torch.arange(34*192).reshape(1,34,192)*.009)
        sem=torch.linspace(0.,1.,34)[None]
        stats=dict(aa_mean=torch.linspace(.01,.02,141),aa_std=torch.full((141,),.1),face_mean=torch.zeros(51),face_std=torch.full((51,),.2))
        return f,motion,sem,stats
    def restored(c,e):
        c.assertIsNone(e._session)
        for m in (e.candidate,e.base_head,e.candidate.encoder_ges.out):
            c.assertFalse(m._forward_hooks);c.assertFalse(m._forward_pre_hooks)
        for lock in (e._mutex,e._engine._run_lock,e._engine._field_lock):
            c.assertTrue(lock.acquire(blocking=False));lock.release()
        for m in (e.reference,e.candidate):
            c.assertEqual((m.opt.expression_only,m.opt.expCondition_gesture_only,m.opt.gesture_only),(False,None,False))
        c.assertTrue(all(q.grad is None for m in (e.reference,e.candidate,e.base_head,e.adapter) for q in m.parameters()))
    grad=torch.autograd.grad
    def count(*a,**kw):AD[0]+=1;budget();return grad(*a,**kw)
    class NewTests(unittest.TestCase):
        def setUp(self):budget()
        def tearDown(self):budget()
        def test_a_old_component_reproduces_real_failure_on_routed_fixture(self):
            e=executor(old=True);f,m,_,_=args();condition=dict(gt=m,outpainting_mask=torch.zeros_like(m,dtype=torch.bool))
            with self.assertRaisesRegex(ValueError,'Parent inference options changed'):
                with e.graph_session(deadline_monotonic=time.monotonic()+60):
                    field=OriginalArmField(e._engine,origin='synthetic_fixture');field(m,torch.tensor([.1]),**f,y=condition)
            restored(self,e)
        def test_b_fixed_component_builds_original_graph_and_VJP(self):
            e=executor()
            with original_objective_session(e,deadline_monotonic=time.monotonic()+60) as s:
                g=s.build(*args(),seed=1);v=s.gradients((g,))
                self.assertEqual(v['parameters'],3096);self.assertGreater(v['gradient_L2'],0)
            restored(self,e);e._guard_fixed(values=True)
        def test_c_unknown_routing_other_options_and_frozen_mutations_still_reject(self):
            for kind in ('wrong_route','wrong_option','geometry'):
                with self.subTest(kind=kind):
                    e=executor()
                    def damage():
                        with torch.no_grad():e.adapter.AC_root.add_(.001)
                    e.candidate.damage=damage if kind=='geometry' else kind
                    with self.assertRaises(ValueError):
                        with original_objective_session(e,deadline_monotonic=time.monotonic()+60) as s:s.build(*args(),seed=1)
                    restored(self,e)
        def test_d_options_leaking_after_forward_still_reject(self):
            e=executor();e.candidate.damage='persistent'
            with self.assertRaisesRegex(ValueError,'Parent inference options changed'):
                with original_objective_session(e,deadline_monotonic=time.monotonic()+60) as s:s.build(*args(),seed=1)
            # The enclosing original _EvaluationGuard restores its caller modes
            # after the new output hook has already rejected the leaked flag.
            self.assertFalse(e.candidate.opt.gesture_only);restored(self,e)
        def test_e_routed_exception_restores_phase_and_hooks(self):
            e=executor();e.candidate.damage='exception'
            with self.assertRaisesRegex(RuntimeError,'routed fixture exception'):
                with original_objective_session(e,deadline_monotonic=time.monotonic()+60) as s:s.build(*args(),seed=1)
            restored(self,e)
        def test_f_route_state_survives_checkpoint_early_stop_and_backward(self):
            e=executor();f,_,_,_=args()
            with e.graph_session(deadline_monotonic=time.monotonic()+120) as s:
                result=s.run([copy.deepcopy(f) for _ in range(4)],make_noise_schedule(1,411025))
                arm=torch.tensor(arm_coordinates())
                v=torch.autograd.grad(result['candidate_committed'][... ,arm].square().mean(),e.adapter_parameters())
                self.assertTrue(all(torch.isfinite(g).all() and g.norm()>0 for g in v))
                self.assertFalse(s.in_candidate);self.assertIsNone(s.mask)
                report['routed_checkpoint_counts_after_AD']=dict(result['counts'])
            restored(self,e);e._guard_fixed(values=True)
    with patch.object(torch.optim,'Adam',side_effect=AssertionError('No optimizer')),patch.object(torch.autograd,'grad',side_effect=count):
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(NewTests))
    R.sources_check(p);budget();require(not torch.cuda.is_initialized(),'Targeted CPU only')
    report.update(status='ROUTE_PHASE_TARGETED_CPU_PASS' if result.wasSuccessful() else 'ROUTE_PHASE_TARGETED_CPU_FAIL',
        tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),synthetic_parent_fields=Parent.calls,
        synthetic_AD_requests=AD[0],elapsed_seconds=time.monotonic()-start,sampled_peak_RSS_bytes=peak[0],
        disabled_protocol_binding=file_binding(R.OUT/'CPU_repair_protocol_v2.json'),queued_actions=[])
    bounded_json(out/'phase_result_v1.json',report)
    print(json.dumps({k:report[k] for k in ('status','tests','synthetic_parent_fields','synthetic_AD_requests','elapsed_seconds')}))
    require(result.wasSuccessful(),'Phase fix CPU check failed; no automatic real retry')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check',action='store_true',required=True);p.parse_args();check()
