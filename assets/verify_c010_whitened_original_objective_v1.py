"""New original-loss/V-coordinate connection checks; synthetic CPU only.

No E9 parent, real labels, RK4 trajectory, optimizer or parameter update.
Frozen small C32 head/geometry are explicitly loaded as component fixtures.
"""
import argparse
import copy
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require

OUT=ROOT/'logs/c010_C32_whitened_original_connector_20261025'
COMPONENT=ROOT/'logs/c010_C32_whitened_executor_v2_20261025/component_handoff_v1.json'
SEEDS=(1,3,5,7,11,13,17,19)


def prepare():
    from utils.c010_original_objective_control import source_manifest
    h=json.loads(COMPONENT.read_text('utf-8'))
    paths=[Path(__file__),ROOT/'utils/c010_whitened_original_objective_v1.py',
        ROOT/'utils/c010_original_objective_control.py',ROOT/'utils/c010_conditional_endpoint_pair.py',
        ROOT/'utils/c010_whitened_arm_executor_v2.py',ROOT/'utils/c010_arm_dual_executor.py',
        ROOT/'utils/rollout_stage0.py',ROOT/'utils/window_stitching.py']
    inputs=h['source_and_input_bindings']+[h['disabled_protocol_binding'],h['CPU_result_binding'],file_binding(COMPONENT)]
    unique={b['path']:b for b in inputs+[file_binding(p) for p in paths]}
    original=source_manifest()
    for b in original.values():unique[b['path']]=file_binding(b['path'])
    OUT.mkdir(exist_ok=False)
    bounded_json(OUT/'disabled_connector_protocol_v1.json',dict(schema='c010_whitened_original_connector_protocol_v1',
        execution_enabled=False,execution_ready=False,training_authorized=False,default_inference_changed=False,
        connector_implemented=True,owned_real_runtime_implemented=False,
        source_and_input_bindings=list(unique.values()),original_math_manifest=original,
        component_handoff_binding=file_binding(COMPONENT),component_factory_handoff_binding=next(b for b in h['source_and_input_bindings']
            if Path(b['path']).resolve()==(ROOT/'logs/c010_C32_whitened_fresh_Adam_clipped_v2_20261025/implementation_handoff_v1.json').resolve()),
        fixture_seeds=list(SEEDS),scope='new nine-term loss to3096 V connection; archived pure math reused; old suites not rerun',
        limits=dict(wall_seconds=180,RSS_bytes=2<<30,synthetic_fields=40,synthetic_AD_requests=24),
        prospective_session_caps=dict(original_fields=8,original_graphs=8,VJP_requests=1,parameter_updates=0),
        functional_gradient_payload=dict(global_clip_norm=.5,epsilon=1e-6,coordinates='joint3096 V',
            optimizer_created=False,Adam_step_implemented=False,finite_learning_rate=None),
        original_training_context='GT/noisy GT prefix; not an own-history rollout or reference-stage clamp',
        real_E9_fields=0,real_original_loss_AD=0,real_updates=0,quality_evaluated=False,queued_actions=[]))
    print(json.dumps(dict(status='DISABLED_CONNECTOR_PROTOCOL_SAVED',real_fields=0,real_updates=0)))


def checks():
    start=time.monotonic()
    p=json.loads((OUT/'disabled_connector_protocol_v1.json').read_text('utf-8'))
    for b in p['source_and_input_bindings']:require(file_binding(b['path'])==b,'Frozen new/old connector inputs')
    import numpy as np
    import psutil
    import torch
    from torch import nn
    from utils.c010_original_objective_control import OriginalArmField,build_control_graph
    from utils.c010_arm_dual_executor import ArmDualTrajectoryExecutor,arm_coordinates
    from utils.c010_whitened_arm_executor_v2 import load_bound_components,WhitenedArmExecutor
    from utils.c010_whitened_original_objective_v1 import original_objective_session,TERMS
    torch.set_num_threads(1)
    base,adapter,lineage=load_bound_components(p['component_factory_handoff_binding'])
    peak=[0];AD=[0]
    report=dict(origin='synthetic_CPU_original_loss_connection',real_E9_parent_fields=0,real_original_loss_AD_requests=0,
        real_parameter_updates=0,optimizer_instances=0,real_label_payload_reads=0,old_suites_rerun=False,
        new_parameters=3096,actual_parent_checkpoint_verified=False,quality_evaluated=False)
    def budget():
        peak[0]=max(peak[0],psutil.Process().memory_info().rss)
        require(time.monotonic()-start<p['limits']['wall_seconds'] and peak[0]<p['limits']['RSS_bytes'],'New connector CPU budget')
        require(Parent.calls<=p['limits']['synthetic_fields'] and AD[0]<=p['limits']['synthetic_AD_requests'],'New connector field/AD caps')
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
            self.last_hidden=None;self.damage=None
        def forward(self,x,timesteps,**kw):
            Parent.calls+=1;budget()
            if self.damage:self.damage()
            history=kw['y']['gt'].mean(dim=(1,2),keepdim=True)
            seed=.07*x[...,:1]+.04*x[...,6:7]+.03*history+.0001*timesteps[:,None,None]
            hidden=torch.sin(seed+torch.arange(512)[None,None,:]*.01)
            self.last_hidden=hidden.detach().clone()
            return torch.cat((self.encoder_ges.out(hidden),.04*x[...,141:]+.01*history),-1)
    def parents():
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(411025);a=Parent()
        return a,copy.deepcopy(a)
    def executor(nonzero=False):
        a,b=parents();extra=copy.deepcopy(adapter)
        if nonzero:
            with torch.no_grad():
                extra.V_DC.copy_(.001*torch.sin(torch.arange(24*65).reshape(24,65)))
                extra.V_AC.copy_(.001*torch.cos(torch.arange(24*64).reshape(24,64)))
        return WhitenedArmExecutor(a,b,base_head=copy.deepcopy(base),adapter=extra,origin='synthetic_fixture')
    def fixture():
        features=dict(audio_emb=torch.zeros(1,34,128),person_id=torch.nn.functional.one_hot(torch.tensor([0]),30).float(),
            length=torch.tensor([34]),add_cond={'pretrain_aud_feat':torch.zeros(1,34,1024)},pe_type='pe_sinu')
        motion=.03*torch.sin(torch.arange(34*192).reshape(1,34,192)*.009)
        semantic=torch.linspace(0.,1.,34)[None]
        stats=dict(aa_mean=torch.linspace(.01,.02,141),aa_std=torch.full((141,),.1),face_mean=torch.zeros(51),face_std=torch.full((51,),.2))
        return features,motion,semantic,stats
    def session(e,**kw):return original_objective_session(e,deadline_monotonic=time.monotonic()+60,**kw)
    def clean(c,e):
        c.assertIsNone(e._session)
        for m in (e.candidate,e.base_head,e.candidate.encoder_ges.out):
            c.assertFalse(m._forward_hooks);c.assertFalse(m._forward_pre_hooks)
        for lock in (e._mutex,e._engine._field_lock,e._engine._run_lock):
            c.assertTrue(lock.acquire(blocking=False));lock.release()
        c.assertTrue(all(q.grad is None for m in (e.reference,e.candidate,e.base_head,e.adapter) for q in m.parameters()))
        e._guard_fixed(values=True)
    grad=torch.autograd.grad
    def counted_grad(*a,**kw):AD[0]+=1;budget();return grad(*a,**kw)
    class NewChecks(unittest.TestCase):
        def setUp(self):budget()
        def tearDown(self):budget()
        def test_a_zero_V_matches_old_nine_term_bridge_both_prefix_roles(self):
            e=executor();args=fixture();a,b=parents();head=copy.deepcopy(base).requires_grad_(True)
            old=ArmDualTrajectoryExecutor(a,b,residual=head);field=OriginalArmField(old,origin='synthetic_fixture')
            masks=[];rng=torch.random.get_rng_state().clone()
            with session(e) as s:
                for seed in (1,3):
                    g=s.build(*args,seed=seed)
                    oracle=build_control_graph(field,*args,seed=seed,deadline=time.monotonic()+60)
                    self.assertEqual(g.logs,oracle.logs);self.assertTrue(torch.equal(g.scalar,oracle.scalar))
                    for key in TERMS:self.assertTrue(torch.equal(g.terms[key],oracle.terms[key]))
                    masks.append(g.receipt['known_prefix_frames']);self.assertFalse(g.receipt['own_history_rollout'])
            self.assertEqual(set(masks),{0,20});self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
            report['zero_V_exact_original_nine_term_parity_masks']=masks;clean(self,e)
        def test_b_eight_graph_VJP_matches_independent_chain_rule_and_joint_clip(self):
            e=executor(nonzero=True);args=fixture();arm=np.array(arm_coordinates());expected=[]
            with session(e) as s:
                for seed in SEEDS:
                    g=s.build(*args,seed=seed)
                    gout=torch.autograd.grad(g.scalar,g.prediction,retain_graph=True)[0]
                    h=e.candidate.last_hidden.numpy().astype(np.float64)
                    pre=h@e.adapter.feature_weight.numpy().astype(np.float64).T+e.adapter.feature_bias.numpy().astype(np.float64)
                    a=pre/(1+np.exp(-pre));free=~g.known_mask[0,:,0].numpy();mean=a[:,free].mean(1,keepdims=True)
                    fd=np.concatenate((np.broadcast_to(mean,a.shape),np.ones((1,34,1))),-1)*free[None,:,None]
                    fa=(a-mean)*free[None,:,None];go=gout.numpy()[...,arm].astype(np.float64).reshape(34,24)
                    expected.append((go.T@fd.reshape(34,65)@e.adapter.DC_root.numpy().T,
                        go.T@fa.reshape(34,64)@e.adapter.AC_root.numpy().T))
                    if seed==SEEDS[0]:
                        primary=torch.autograd.grad(g.terms['loss_model_pred'],g.prediction,retain_graph=True)[0]
                        difference=float((gout-primary)[...,torch.tensor(arm)].norm())
                        self.assertGreater(difference,1e-6)
                with self.assertRaises(ValueError):s.build(*args,seed=23)
                before=Parent.calls;payload=s.gradients(tuple(s.graphs));self.assertEqual(Parent.calls,before)
                means=tuple(np.mean([row[j] for row in expected],axis=0) for j in range(2))
                error=np.sqrt(sum(np.square(v.numpy()-m).sum() for v,m in zip(payload['gradients'],means)))/np.sqrt(sum(np.square(m).sum() for m in means))
                self.assertLess(error,5e-5)
                for v in payload['gradients']:self.assertGreater(float(v.norm()),0)
                norm=np.sqrt(sum(np.square(m).sum() for m in means));scale=min(1.,.5/(norm+1e-6))
                clip_error=np.sqrt(sum(np.square(v.numpy()-m*scale).sum() for v,m in zip(payload['clipped_gradients'],means)))
                self.assertLess(clip_error,5e-5);self.assertLessEqual(float(torch.sqrt(sum(v.square().sum() for v in payload['clipped_gradients']))),.500001)
                self.assertEqual(payload['parameters'],3096);self.assertEqual(s.VJP_completed,1)
                with self.assertRaises(ValueError):s.gradients(tuple(s.graphs))
                report.update(V_chain_rule_relative_L2=error,clipped_gradient_absolute_L2_error=clip_error,
                    synthetic_full_vs_primary_output_gradient_L2_difference=difference,
                    new_V_raw_gradient_L2=payload['gradient_L2'],joint_V_clip_scale=payload['clip_scale'])
            clean(self,e)
        def test_c_reject_missing_semantic_and_live_HuBERT_before_field(self):
            e=executor();f,m,sem,stats=fixture();before=Parent.calls
            with session(e) as s:
                with self.assertRaises(ValueError):s.build(f,m,None,stats,seed=1)
                bad=copy.deepcopy(f);bad['add_cond']['pretrain_aud_feat'].requires_grad_(True)
                with self.assertRaises(ValueError):s.build(bad,m,sem,stats,seed=1)
                self.assertEqual(Parent.calls,before)
            clean(self,e)
        def test_d_duplicate_foreign_and_closed_graphs_rejected_before_AD(self):
            e=executor();other=executor();args=fixture()
            with session(e) as s,session(other) as t:
                g=s.build(*args,seed=1);foreign=t.build(*args,seed=1);before=AD[0]
                with self.assertRaises(ValueError):s.gradients((g,g))
                with self.assertRaises(ValueError):s.gradients((foreign,))
                self.assertEqual(AD[0],before)
                with self.assertRaises(ValueError):
                    with session(e):pass
            before=(AD[0],Parent.calls)
            with self.assertRaises(ValueError):s.gradients((g,))
            self.assertEqual((AD[0],Parent.calls),before);clean(self,e);clean(self,other)
        def test_e_parameter_mutation_between_graph_and_VJP_rejected(self):
            e=executor();before=AD[0]
            with self.assertRaisesRegex(ValueError,'Adapter changed'):
                with session(e) as s:
                    g=s.build(*fixture(),seed=1);e.adapter.V_AC.data.add_(.001)
                    s.gradients((g,))
            self.assertEqual(AD[0],before);clean(self,e)
        def test_f_field_exception_cleans_all_hooks_and_locks(self):
            e=executor()
            def fail():raise RuntimeError('synthetic field fault')
            e.candidate.damage=fail
            with self.assertRaisesRegex(RuntimeError,'synthetic field fault'):
                with session(e) as s:s.build(*fixture(),seed=1)
            clean(self,e)
        def test_g_cancel_between_graph_and_VJP_prevents_AD(self):
            e=executor();stop=[False];before=AD[0]
            with self.assertRaisesRegex(ValueError,'cancelled'):
                with session(e,cancelled=lambda:stop[0]) as s:
                    g=s.build(*fixture(),seed=3);stop[0]=True;s.gradients((g,))
            self.assertEqual(AD[0],before);clean(self,e)
    with patch.object(torch.optim,'Adam',side_effect=AssertionError('No optimizer')),patch.object(torch.autograd,'grad',side_effect=counted_grad):
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(NewChecks))
    for b in p['source_and_input_bindings']:require(file_binding(b['path'])==b,'Inputs and old sources preserved')
    budget();require(not torch.cuda.is_initialized(),'CPU verification only')
    report.update(status='WHITENED_ORIGINAL_CONNECTOR_CPU_PASS' if result.wasSuccessful() else 'WHITENED_ORIGINAL_CONNECTOR_CPU_FAIL',
        tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),synthetic_parent_fields=Parent.calls,
        synthetic_AD_requests=AD[0],elapsed_seconds=time.monotonic()-start,sampled_peak_RSS_bytes=peak[0],
        CUDA_initialized=False,disabled_protocol_binding=file_binding(OUT/'disabled_connector_protocol_v1.json'),
        lineage=lineage,execution_enabled=False,training_authorized=False,queued_actions=[])
    bounded_json(OUT/'CPU_check_result_v1.json',report)
    print(json.dumps({k:report[k] for k in ('status','tests','synthetic_parent_fields','synthetic_AD_requests','elapsed_seconds')}))
    require(result.wasSuccessful(),'New connector CPU check failed; no real execution')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--prepare',action='store_true');g.add_argument('--check',action='store_true');args=ap.parse_args()
    if args.prepare:prepare()
    else:checks()
