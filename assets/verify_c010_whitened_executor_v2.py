"""New component CPU checks only: cached head math and synthetic RK4 graphs.

No E9 parent loading, original loss graph, optimizer or training. Fixed nonzero
adapter values are synthetic fixture initialization, never learned weights.
"""
import argparse
import copy
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require

OUT=ROOT/'logs/c010_C32_whitened_executor_v2_20261025'
HANDOFF=ROOT/'logs/c010_C32_whitened_fresh_Adam_clipped_v2_20261025/implementation_handoff_v1.json'


def prepare():
    paths=[Path(__file__),ROOT/'utils/c010_whitened_arm_executor_v2.py',ROOT/'utils/c010_arm_dual_executor.py',
        ROOT/'utils/rollout_stage0.py',ROOT/'utils/window_stitching.py',HANDOFF,
        ROOT/'logs/c010_C32_DC_AC_real_20261025T051911Z/actual_run/worker_result_v1.json']
    h=json.loads(HANDOFF.read_text('utf-8'));w=json.loads(paths[-1].read_text('utf-8'))
    OUT.mkdir(exist_ok=False)
    bounded_json(OUT/'disabled_component_protocol_v1.json',dict(status='INDEPENDENT_COMPONENT_IMPLEMENTED_REAL_EXECUTION_DISABLED',
        execution_enabled=False,training_authorized=False,owned_real_runtime_implemented=False,
        original_loss_connector_implemented=False,default_inference_changed=False,
        source_bindings=[file_binding(p) for p in paths],handoff_binding=file_binding(HANDOFF),
        cached_arrays_binding=w['arrays_binding'],base_head_binding=h['base_head']['binding'],geometry_binding=h['geometry_binding'],
        test_scope='new3096-parameter adapter, bounded hooks/mask lifetime, synthetic four-window graph; old suites not rerun',
        prior_v1_result_binding=file_binding(ROOT/'logs/c010_C32_whitened_executor_20261025/CPU_check_result_v1.json'),
        CPU_seconds=180,RSS_bytes=2<<30,real_parent_fields=0,real_training_updates=0,queued_actions=[]))
    print(json.dumps(dict(status='DISABLED_COMPONENT_PROTOCOL_SAVED',real_fields=0,updates=0)))


def checks():
    start=time.monotonic()
    import numpy as np
    import psutil
    import torch
    from torch import nn
    from utils.c010_whitened_arm_executor_v2 import load_bound_components,WhitenedArmExecutor
    from utils.c010_arm_dual_executor import ArmDualTrajectoryExecutor,make_noise_schedule,arm_coordinates
    p=json.loads((OUT/'disabled_component_protocol_v1.json').read_text('utf-8'));peak=[0]
    def budget():
        peak[0]=max(peak[0],psutil.Process().memory_info().rss)
        require(time.monotonic()-start<p['CPU_seconds'] and peak[0]<p['RSS_bytes'],'CPU component-check budget')
    for b in p['source_bindings']+[p['cached_arrays_binding'],p['base_head_binding'],p['geometry_binding']]:
        require(file_binding(b['path'])==b,'Frozen new/old component source unchanged')
    torch.set_num_threads(1)
    base,adapter,lineage=load_bound_components(p['handoff_binding'])
    report=dict(origin='cached_head_and_synthetic_parent_only',real_E9_parent_fields=0,
        original_loss_AD_requests=0,optimizer_instances=0,real_parameter_updates=0,
        cached_head_cases=0,offline_AD_attempts=0,offline_AD_completed=0,synthetic_fixture_values_not_training=True,
        old_suites_rerun=False,production_runtime_or_quality_validated=False,new_trainable_parameters=3096)

    class Gesture(nn.Module):
        def __init__(self):
            super().__init__();self.out=nn.Linear(512,141,dtype=torch.float32)
            with torch.no_grad():
                self.out.weight.copy_(.0003*torch.sin(torch.arange(141*512,dtype=torch.float32).reshape(141,512)*.03))
                self.out.bias.zero_()

    class Parent(nn.Module):
        calls=0
        def __init__(self):
            super().__init__();self.opt=SimpleNamespace(fm_prefix_condition=True,split_pos=141,
                expression_only=False,gesture_only=False,expCondition_gesture_only=None,
                visualize_unify_x0_step=0,classifier_free=False,cond_scale=1.)
            self.encoder_ges=Gesture();self.damage=None
        def forward(self,x,timesteps,audio_emb,person_id,length,y,**kwargs):
            Parent.calls+=1
            if self.damage is not None:self.damage()
            history=y['gt'].mean(dim=(1,2),keepdim=True)
            seed=.07*x[...,:1]+.04*x[...,6:7]+.03*history+.0001*timesteps[:,None,None]
            hidden=torch.sin(seed+torch.arange(512,dtype=torch.float32)[None,None,:]*.01)
            gesture=self.encoder_ges.out(hidden)
            face=.04*x[...,141:]+.01*history
            return torch.cat((gesture,face),dim=-1)

    def parents():
        with torch.random.fork_rng(devices=[],enabled=True):
            torch.manual_seed(411025);a=Parent()
        return a,copy.deepcopy(a)
    def features():return [dict(audio_emb=torch.zeros(1,34,128),person_id=torch.zeros(1,30),length=torch.tensor([34]),
        add_cond={'pretrain_aud_feat':torch.zeros(1,34,1024)},pe_type='pe_sinu') for _ in range(4)]
    noises=make_noise_schedule(1,411025)
    arm=torch.tensor(arm_coordinates());protected=torch.tensor([i for i in range(192) if i not in set(arm.tolist())])
    def executor(nonzero=False):
        a,b=parents();extra=copy.deepcopy(adapter)
        if nonzero:
            with torch.no_grad():
                extra.V_DC.copy_(.001*torch.sin(torch.arange(24*65).reshape(24,65)))
                extra.V_AC.copy_(.001*torch.cos(torch.arange(24*64).reshape(24,64)))
        return WhitenedArmExecutor(a,b,base_head=copy.deepcopy(base),adapter=extra,origin='synthetic_fixture')
    def assert_clean(case,e):
        case.assertIsNone(e._session);case.assertFalse(e.base_head._forward_hooks)
        case.assertFalse(e.candidate._forward_pre_hooks);case.assertFalse(e.candidate._forward_hooks)
        case.assertFalse(e._engine.candidate.encoder_ges.out._forward_hooks)
        case.assertTrue(e._mutex.acquire(blocking=False));e._mutex.release()
        case.assertTrue(e._engine._field_lock.acquire(blocking=False));e._engine._field_lock.release()

    class NewChecks(unittest.TestCase):
        @classmethod
        def setUpClass(cls):
            budget();a,b=parents();old=ArmDualTrajectoryExecutor(a,b,residual=copy.deepcopy(base))
            cls.baseline=old.run(features(),noises,deadline_monotonic=time.monotonic()+120)
        def setUp(self):budget()
        def tearDown(self):budget()

        def test_a_cached_adapter_matches_numpy_with_actual_masks(self):
            extra=copy.deepcopy(adapter)
            with torch.no_grad():
                extra.V_DC.copy_(.001*torch.sin(torch.arange(24*65).reshape(24,65)))
                extra.V_AC.copy_(.001*torch.cos(torch.arange(24*64).reshape(24,64)))
            w=json.loads((ROOT/'logs/c010_C32_DC_AC_real_20261025T051911Z/actual_run/worker_result_v1.json').read_text())
            maximum=0.
            with np.load(p['cached_arrays_binding']['path'],allow_pickle=False) as z:
                for row in w['source_results']:
                    for case in row['cases']:
                        key=case['prefix'];h=torch.from_numpy(z[key+'_hidden'].copy());n=case['known_prefix_frames']
                        mask=torch.zeros(1,34,192,dtype=torch.bool);mask[:,:n]=True
                        zero=adapter(h,mask);self.assertTrue(torch.equal(zero,torch.zeros_like(zero)))
                        dc,ac=extra.components(h,mask)
                        x=h.numpy().astype(np.float64);w1=extra.feature_weight.numpy().astype(np.float64);b1=extra.feature_bias.numpy().astype(np.float64)
                        pre=x@w1.T+b1;activation=pre/(1+np.exp(-pre));mean=activation[:,n:].mean(axis=1,keepdims=True)
                        fd=np.concatenate((np.broadcast_to(mean,activation.shape),np.ones((1,34,1))),axis=-1);fa=activation-mean
                        ud=extra.V_DC.detach().numpy().astype(np.float64)@extra.DC_root.numpy().astype(np.float64)
                        ua=extra.V_AC.detach().numpy().astype(np.float64)@extra.AC_root.numpy().astype(np.float64)
                        expected=fd@ud.T+fa@ua.T;expected[:,:n]=0
                        error=float(np.max(np.abs((dc+ac).detach().numpy()-expected)));maximum=max(maximum,error)
                        self.assertLess(error,2e-6);self.assertTrue(torch.equal((dc+ac)[:,:n],torch.zeros_like((dc+ac)[:,:n])))
                        self.assertLess(float(ac[:,n:].mean(dim=1).abs().max()),2e-7)
                        report['cached_head_cases']+=1
            report['cached_adapter_NumPy_max_abs_error']=maximum
            mask=torch.zeros(1,34,192,dtype=torch.bool);mask[:,:,0]=True
            with self.assertRaisesRegex(ValueError,'Regional/partial'):extra(h,mask)

        def test_b_zero_adapter_matches_original_C32_synthetic_chain(self):
            e=executor();out=e.run(features(),noises,deadline_monotonic=time.monotonic()+120)
            for key in ('reference_committed','candidate_committed'):
                self.assertTrue(torch.equal(out[key],self.baseline[key]))
            self.assertEqual(out['counts']['reference'],800);self.assertEqual(out['counts']['candidate'],800)
            self.assertEqual(sum(x.numel() for x in e.adapter_parameters()),3096)
            self.assertFalse(torch.equal(out['reference_committed'],out['candidate_committed']))
            assert_clean(self,e)

        def test_c_nonzero_adapter_keeps_reference_protection_and_own_history(self):
            e=executor(nonzero=True);out=e.run(features(),noises,deadline_monotonic=time.monotonic()+120)
            self.assertTrue(torch.equal(out['reference_committed'],self.baseline['reference_committed']))
            self.assertTrue(torch.equal(out['candidate_committed'][...,protected],out['reference_committed'][...,protected]))
            self.assertFalse(torch.equal(out['candidate_committed'],self.baseline['candidate_committed']))
            different=False
            for i in range(1,4):
                for branch in ('reference','candidate'):
                    prefix=out[branch+'_prefix_history'][i]
                    self.assertTrue(torch.equal(prefix['gt'][:,:20],out[branch+'_windows'][i-1][:,10:30]))
                    self.assertFalse(prefix['outpainting_mask'][:,20:].any())
                different |= not torch.equal(out['reference_prefix_history'][i]['gt'][...,:141],out['candidate_prefix_history'][i]['gt'][...,:141])
            self.assertTrue(different);assert_clean(self,e)

        def test_d_graph_session_keeps_hooks_through_remat_then_rejects_closed_graph(self):
            e=executor(nonzero=True)
            with e.graph_session(deadline_monotonic=time.monotonic()+120) as session:
                out=session.run(features(),noises,build_graph=True)
                first=out['candidate_windows'][0]
                loss=out['candidate_committed'][:,50:,arm].square().sum()
                report['offline_AD_attempts']+=1
                grads=torch.autograd.grad(loss,(*e.adapter_parameters(),first),retain_graph=True)
                report['offline_AD_completed']+=1
                self.assertTrue(all(torch.isfinite(g).all() for g in grads));self.assertGreater(float(grads[0].abs().sum()),0)
                self.assertGreater(float(grads[1].abs().sum()),0);self.assertGreater(float(grads[2][:,10:30].abs().sum()),0)
                self.assertTrue(all(q.grad is None for q in list(e.base_head.parameters())+list(e.adapter.parameters())+list(e.candidate.parameters())))
                self.assertGreater(out['counts']['candidate'],800)
                report['graph_field_counts_after_AD']=out['counts'].copy();report['adapter_hook_attempts_after_AD']=session.adapter_attempts
            assert_clean(self,e);before=Parent.calls
            report['offline_AD_attempts']+=1
            with self.assertRaisesRegex(ValueError,'session closed'):torch.autograd.grad(loss,e.adapter_parameters())
            self.assertEqual(Parent.calls,before);assert_clean(self,e)
            with self.assertRaisesRegex(ValueError,'explicit graph_session'):
                e.run(features(),noises,deadline_monotonic=time.monotonic()+120,build_graph=True)

        def test_e_fixed_geometry_and_live_adapter_mutation_fail_and_cleanup(self):
            e=executor()
            with torch.no_grad():e.adapter.DC_root.add_(.001)
            before=Parent.calls
            with self.assertRaisesRegex(ValueError,'Frozen base or geometry changed'):
                e.run(features(),noises,deadline_monotonic=time.monotonic()+120)
            self.assertEqual(Parent.calls,before);assert_clean(self,e)
            e=executor()
            def damage():
                with torch.no_grad():e.adapter.V_AC.add_(.001)
            e.candidate.damage=damage
            with self.assertRaisesRegex(ValueError,'Adapter changed'):
                e.run(features(),noises,deadline_monotonic=time.monotonic()+120)
            assert_clean(self,e)

        def test_f_cancelled_field_closes_new_mask_and_hooks(self):
            e=executor();before=Parent.calls
            with self.assertRaisesRegex(ValueError,'cancelled'):
                e.run(features(),noises,deadline_monotonic=time.monotonic()+120,cancelled=lambda:Parent.calls-before>=9)
            assert_clean(self,e)

        def test_g_object_rebinding_and_data_write_are_rejected(self):
            e=executor();e.adapter.DC_root=e.adapter.DC_root.clone();before=Parent.calls
            with self.assertRaisesRegex(ValueError,'registry changed'):
                e.run(features(),noises,deadline_monotonic=time.monotonic()+120)
            self.assertEqual(Parent.calls,before);assert_clean(self,e)
            e=executor();e.base_head.layers[0]=nn.Linear(512,64,dtype=torch.float32);before=Parent.calls
            with self.assertRaisesRegex(ValueError,'registry changed'):
                e.run(features(),noises,deadline_monotonic=time.monotonic()+120)
            self.assertEqual(Parent.calls,before);assert_clean(self,e)
            e=executor()
            def damage():e.adapter.V_AC.data.add_(.001)
            e.candidate.damage=damage
            with self.assertRaisesRegex(ValueError,'Adapter changed'):
                e.run(features(),noises,deadline_monotonic=time.monotonic()+120)
            assert_clean(self,e)

    suite=unittest.defaultTestLoader.loadTestsFromTestCase(NewChecks)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    for b in p['source_bindings']+[p['cached_arrays_binding'],p['base_head_binding'],p['geometry_binding']]:
        require(file_binding(b['path'])==b,'New tests did not change old sources/artifacts')
    budget()
    report.update(status='NEW_COMPONENT_CPU_CHECKS_PASS' if result.wasSuccessful() else 'NEW_COMPONENT_CPU_CHECKS_FAIL',
        tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),
        synthetic_parent_field_calls=Parent.calls,CPU_seconds=time.monotonic()-start,sampled_peak_RSS_bytes=peak[0],
        lineage=lineage,disabled_protocol_binding=file_binding(OUT/'disabled_component_protocol_v1.json'),
        actual_parent_checkpoint_verified=False,training_admission=False,quality_evaluated=False,queued_actions=[])
    bounded_json(OUT/'CPU_check_result_v1.json',report)
    print(json.dumps({k:report[k] for k in ('status','tests','synthetic_parent_field_calls','offline_AD_attempts','offline_AD_completed','CPU_seconds')}))
    require(result.wasSuccessful(),'New component checks failed; no automatic real execution')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--prepare',action='store_true');g.add_argument('--check',action='store_true');a=p.parse_args()
    if a.prepare:prepare()
    else:checks()
