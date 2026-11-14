"""New paired assembly only: four-window arithmetic CPU fixture, zero learning."""
from pathlib import Path
import hashlib
import json
import math
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT = ROOT / 'logs/c010_conditional_endpoint_pair_20261025/corrected_v2'
SOURCE = dict(clip='synthetic_pair',source_speaker_id=0,window_indices=[0,1,2,3])
REPORT = dict(synthetic_executor_runs=0,synthetic_window_arithmetic=0,evidence={})
START = time.monotonic()


def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)


def binding(path):
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    OUT.mkdir(exist_ok=False)
    save('frozen_plan_v1.json',dict(scope='New pair assembly using arithmetic executor only, no original RK4 or neural fields',
        source_bindings=[binding(Path(__file__)),binding(ROOT/'utils/c010_conditional_endpoint_pair.py'),binding(ROOT/'utils/c010_conditional_energy_score.py')],
        pair_seed=251025,deadline_seconds=120,maximum_synthetic_executor_runs=60,
        original_executor_runs=0,real_model_calls=0,real_motion_reads=0,optimizer_updates=0,
        tests='label order, local RNG draws, physical adapter/oracle, both graphs/own history, mutation/cancel/failure controls',
        prior_attempt='Parent directory retains first numerical-reference failure and exact verifier source',
        oracle_correction='Independent scalar Rodrigues replaces batched matrix_exp;1e-12 tolerance unchanged',
        old_experiments_or_interface_checks_rerun=False))
    global torch, pair, make_prefix_inpaint
    import torch
    from utils import c010_conditional_endpoint_pair as pair
    from utils.window_stitching import make_prefix_inpaint
    torch.set_num_threads(2)

    class ArithmeticExecutor:
        """Shared two coefficients, no neural model, solvers or checkpoints."""
        def __init__(self,mode=None):
            self.device = torch.device('cpu')
            self.residual = torch.nn.ParameterList([torch.nn.Parameter(torch.tensor([.04,.025]))])
            self.mode,self.events,self.noises,self.conditions,self.outputs = mode,[],[],[],[]
            self.cancel = False
            self.arm = torch.tensor([3*j+k for j in (3,4,5,6,25,26,27,28) for k in range(3)])
            self.parent_check_calls = 0
        def _unchanged_parents(self):
            self.parent_check_calls += 1
        def run(self,features,noises,*,deadline_monotonic,cancelled,build_graph):
            REPORT['synthetic_executor_runs'] += 1
            assert REPORT['synthetic_executor_runs'] <= 60
            assert time.monotonic() < min(START+120,deadline_monotonic)
            assert build_graph and (cancelled is None or not cancelled())
            draw = len(self.outputs)
            self.events.append('return'+str(draw+1))
            if self.mode == 'second_failure' and draw == 1:
                raise RuntimeError('deliberate synthetic second-draw failure')
            self.noises.append(tuple((n.initial.clone(),n.prefix.clone()) for n in noises))
            self.conditions.append([{k:v.clone() for k,v in row.items()} for row in features])
            rw,cw,rh,ch = [],[],[],[]
            rp = dict(gt=torch.zeros(1,34,192),outpainting_mask=torch.zeros(1,34,192,dtype=torch.bool))
            cp = dict(gt=torch.zeros(1,34,192),outpainting_mask=torch.zeros(1,34,192,dtype=torch.bool))
            if self.mode == 'cross_draw_history' and draw == 1:
                cp = make_prefix_inpaint(torch.zeros(1,34,192),self.outputs[0]['candidate_windows'][-1],20,lookahead_frames=4)
            p = self.residual[0]
            with torch.enable_grad():
                for wi,noise in enumerate(noises):
                    REPORT['synthetic_window_arithmetic'] += 1
                    rh.append({k:v.clone() for k,v in rp.items()})
                    ch.append({k:v.clone() for k,v in cp.items()})
                    r = .04*noise.initial + .01*features[wi]['audio_emb'].mean() + .1*rp['gt'].mean()
                    r = torch.where(rp['outpainting_mask'],rp['gt'],r)
                    template = torch.sin(torch.arange(34,dtype=torch.float32).reshape(1,34,1)/7)
                    a = r.index_select(-1,self.arm) + p[0]*template + p[1]*noise.prefix.index_select(-1,self.arm)
                    a = a + .2*cp['gt'].index_select(-1,self.arm).mean(1,keepdim=True)
                    a = torch.where(cp['outpainting_mask'].index_select(-1,self.arm),cp['gt'].index_select(-1,self.arm),a)
                    c = r.clone().index_copy(-1,self.arm,a)
                    rw.append(r); cw.append(c)
                    if wi < 3:
                        rp = make_prefix_inpaint(torch.zeros_like(r),r,20,lookahead_frames=4)
                        cp = make_prefix_inpaint(torch.zeros_like(c),c,20,lookahead_frames=4)
                commit = lambda values: torch.cat([values[0][:,:30]]+[v[:,20:30] for v in values[1:]],1)
                result = dict(reference_windows=rw,candidate_windows=cw,reference_prefix_history=rh,candidate_prefix_history=ch,
                              reference_committed=commit(rw),candidate_committed=commit(cw),counts={'reference':0,'candidate':0})
            if self.mode == 'detached_history':
                result['candidate_prefix_history'][1]['gt'] = result['candidate_prefix_history'][1]['gt'].detach()
            if self.mode == 'protected_corruption':
                result['candidate_committed'] = result['candidate_committed'] + torch.nn.functional.one_hot(torch.tensor(141),192)
            if self.mode == 'feature_mutation':
                features[0]['audio_emb'].add_(1)
            if self.mode == 'noise_mutation':
                noises[0].initial.add_(1)
            if self.mode == 'cancel_after_first':
                self.cancel = True
            self.outputs.append(result)
            return result

    def features():
        return [dict(audio_emb=torch.full((1,34,2),.1*i),person_id=torch.ones(1,1),length=torch.tensor([34])) for i in range(4)]

    def labels():
        return dict(schema='c010_arm_zero_update_labels_v1',origin='prospective_capture',
                    identity=dict(SOURCE,seed=999),target=torch.zeros(60,192),
                    statistics=dict(aa_mean=torch.linspace(-.03,.03,141),aa_std=torch.linspace(0,.2,141)))

    def execute(executor,provider=None,conditions=None,seed=251025,deadline=None):
        if provider is None:
            def provider():
                assert executor.events == ['return1','return2']
                executor.events.append('labels')
                return labels()
        return pair.generate_conditional_endpoint_pair(executor,features() if conditions is None else conditions,
            source_identity=SOURCE,pair_seed=seed,load_labels=provider,
            deadline_monotonic=START+120 if deadline is None else deadline,cancelled=lambda:executor.cancel)

    class PairAssemblyChecks(unittest.TestCase):
        def test_two_complete_returns_then_one_label_read(self):
            e=ArithmeticExecutor(); result=execute(e)
            self.assertEqual(e.events,['return1','return2','labels'])
            self.assertEqual(result.receipt['events'],['generation_1_start','generation_1_return','generation_2_start','generation_2_return','labels_read'])
            self.assertFalse(torch.equal(result.rollouts[0]['candidate_committed'],result.rollouts[1]['candidate_committed']))
            self.assertTrue(all(r['candidate_committed'].shape==(1,60,192) for r in result.rollouts))
            REPORT['evidence']['event_order']=result.receipt['events']

        def test_owned_gaussian_sequence_conditions_and_rng_preserved(self):
            original=features(); before=[r['audio_emb'].clone() for r in original]
            rng=torch.get_rng_state().clone(); e=ArithmeticExecutor(); execute(e,conditions=original)
            generator=torch.Generator().manual_seed(251025)
            addresses=[]
            for draw in range(2):
                for window in range(4):
                    for actual in e.noises[draw][window]:
                        expected=torch.randn(1,34,192,generator=generator)
                        self.assertTrue(torch.equal(actual,expected))
                        addresses.append(actual.data_ptr())
                    for key in e.conditions[0][window]:
                        self.assertTrue(torch.equal(e.conditions[0][window][key],e.conditions[1][window][key]))
            self.assertEqual(len(set(addresses)),16)
            self.assertTrue(torch.equal(torch.get_rng_state(),rng))
            self.assertTrue(all(torch.equal(r['audio_emb'],b) for r,b in zip(original,before)))
            REPORT['evidence']['distinct_noise_arrays_verified_against_local_sequence']=16

        def test_both_graphs_reach_shared_head_without_updates(self):
            e=ArithmeticExecutor(); saved=e.residual[0].detach().clone(); result=execute(e)
            x,u=[r['candidate_committed'] for r in result.rollouts]
            g1,g2=torch.autograd.grad(result.terms.score,(x,u),retain_graph=True)
            v1,=torch.autograd.grad(x,e.residual[0],grad_outputs=g1,retain_graph=True)
            v2,=torch.autograd.grad(u,e.residual[0],grad_outputs=g2,retain_graph=True)
            self.assertGreater(float(v1.norm()),0); self.assertGreater(float(v2.norm()),0)
            result_grad=result.head_gradients()['gradients'][0]
            self.assertTrue(torch.allclose(result_grad,v1+v2,atol=2e-7,rtol=2e-5))
            self.assertTrue(torch.equal(e.residual[0],saved)); self.assertIsNone(e.residual[0].grad)
            with self.assertRaisesRegex(ValueError,'once only'):result.head_gradients()
            REPORT['evidence']['pair_to_shared_head']=dict(path_norms=[float(v1.norm()),float(v2.norm())],sum_error=float((result_grad-v1-v2).abs().max()),head_unchanged=True)

        def test_late_windows_use_own_early_graph_not_other_draw(self):
            e=ArithmeticExecutor(); result=execute(e)
            first,second=result.rollouts
            late=first['candidate_windows'][-1][:,20:30].sum()
            own,other=torch.autograd.grad(late,(first['candidate_windows'][0],second['candidate_windows'][0]),allow_unused=True)
            self.assertIsNotNone(own); self.assertGreater(float(own.norm()),0); self.assertIsNone(other)
            REPORT['evidence']['own_early_history_gradient_norm']=float(own.norm())

        def test_physical_converter_order_floor_and_nonarm_zero_derivative(self):
            motion=torch.linspace(-.1,.1,192,dtype=torch.float64).reshape(1,1,192).expand(1,60,192).clone().requires_grad_()
            mean=torch.linspace(-.03,.03,141,dtype=torch.float64)
            std=torch.linspace(0,.2,141,dtype=torch.float64)
            actual=pair.physical_arm_rotations(motion,mean,std)
            axes=((motion[...,:141]*std.clamp_min(.01)+mean).reshape(1,60,47,3))[:,:,(3,4,5,6,25,26,27,28)]
            matrices=[]
            for a,b,c in axes[0,0].detach().tolist():
                angle=math.sqrt(a*a+b*b+c*c)
                k=((0.,-c,b),(c,0.,-a),(-b,a,0.))
                s=math.sin(angle)/angle if angle else 1.
                v=(1-math.cos(angle))/(angle*angle) if angle else .5
                matrices.append([[float(i==j)+s*k[i][j]+v*sum(k[i][r]*k[r][j] for r in range(3))
                                  for j in range(3)] for i in range(3)])
            oracle=torch.tensor(matrices,dtype=torch.float64)[None,None].expand(1,60,8,3,3)
            self.assertTrue(torch.allclose(actual,oracle,atol=1e-12,rtol=1e-12))
            gradient,=torch.autograd.grad(actual.sum(),motion)
            arm={3*j+k for j in (3,4,5,6,25,26,27,28) for k in range(3)}
            protected=[j for j in range(192) if j not in arm]
            self.assertEqual(int(torch.count_nonzero(gradient[...,protected])),0)
            # Exercise the existing0.01 floor on actual selected arm coordinates.
            floored=pair.physical_arm_rotations(motion,mean,torch.zeros_like(std))
            explicit=pair.physical_arm_rotations(motion,mean,torch.full_like(std,.01))
            self.assertTrue(torch.equal(floored,explicit))
            REPORT['evidence']['physical_conversion_oracle_max_error']=float((actual-oracle).abs().max())

        def test_failed_second_draw_never_reads_labels(self):
            e=ArithmeticExecutor('second_failure')
            with self.assertRaisesRegex(RuntimeError,'second-draw'):
                execute(e,provider=lambda:self.fail('No labels after failed generation'))
            self.assertEqual(len(e.outputs),1)

        def test_cancel_between_draws_never_reads_labels(self):
            e=ArithmeticExecutor('cancel_after_first')
            with self.assertRaisesRegex(ValueError,'cancelled'):
                execute(e,provider=lambda:self.fail('No labels after cancellation'))
            self.assertEqual(len(e.outputs),1)

        def test_expired_deadline_before_generation(self):
            e=ArithmeticExecutor()
            with self.assertRaisesRegex(ValueError,'deadline'):
                execute(e,provider=lambda:self.fail('No labels'),deadline=time.monotonic()-1)
            self.assertEqual(e.events,[])

        def test_cross_draw_history_rejected(self):
            e=ArithmeticExecutor('cross_draw_history')
            with self.assertRaisesRegex(ValueError,'empty history'):
                execute(e,provider=lambda:self.fail('No labels after bad history'))

        def test_detached_own_history_rejected(self):
            e=ArithmeticExecutor('detached_history')
            with self.assertRaisesRegex(ValueError,'history graph'):
                execute(e,provider=lambda:self.fail('No labels after detached history'))

        def test_condition_and_noise_mutation_rejected(self):
            for mode in ('feature_mutation','noise_mutation'):
                with self.subTest(mode=mode):
                    e=ArithmeticExecutor(mode)
                    with self.assertRaisesRegex(ValueError,'changed'):
                        execute(e,provider=lambda:self.fail('No labels after mutation'))

        def test_protected_reference_mismatch_rejected(self):
            e=ArithmeticExecutor('protected_corruption')
            with self.assertRaisesRegex(ValueError,'commit mismatch|protected values'):
                execute(e,provider=lambda:self.fail('No labels after bad protected state'))

        def test_labels_cannot_enter_features(self):
            e=ArithmeticExecutor(); data=features(); data[0]['target']=torch.zeros(1)
            with self.assertRaisesRegex(ValueError,'targets are forbidden'):
                execute(e,conditions=data)
            self.assertEqual(e.events,[])

        def test_wrong_label_condition_and_live_label_rejected(self):
            for mode in ('identity','live_target'):
                with self.subTest(mode=mode):
                    e=ArithmeticExecutor()
                    def provider():
                        lab=labels()
                        if mode=='identity':lab['identity']=dict(SOURCE,clip='wrong')
                        else:lab['target'].requires_grad_()
                        return lab
                    with self.assertRaises(ValueError):execute(e,provider=provider)
                    self.assertEqual(len(e.outputs),2)

        def test_head_changed_at_label_callback_rejected(self):
            e=ArithmeticExecutor()
            def provider():
                # Deliberate arithmetic fixture violation, not a learned update.
                with torch.no_grad():e.residual[0].add_(.01)
                return labels()
            with self.assertRaisesRegex(ValueError,'Small head changed'):execute(e,provider=provider)

        def test_stale_head_refused_before_gradient_consumption(self):
            e=ArithmeticExecutor(); result=execute(e)
            with torch.no_grad():e.residual[0].add_(.01)
            with self.assertRaisesRegex(ValueError,'Small head changed'):result.head_gradients()
            self.assertIsNone(e.residual[0].grad)

    suite=unittest.defaultTestLoader.loadTestsFromTestCase(PairAssemblyChecks)
    with (OUT/'checks_v1.txt').open('x',encoding='utf8') as stream:
        result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    forbidden=[n for n in sys.modules if n.split('.')[0] in ('models','trainers','runner','datasets')]
    assert not forbidden,forbidden
    assert not torch.cuda.is_initialized()
    receipt=dict(status='SYNTHETIC_PAIR_ASSEMBLY_PASS_NOT_REAL_MODEL_VALIDATION' if result.wasSuccessful() else 'STOP_SYNTHETIC_PAIR_ASSEMBLY',
        tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),
        **REPORT,real_model_calls=0,original_RK4_executor_runs=0,real_motion_reads=0,
        optimizer_instances=0,optimizer_updates=0,only_synthetic_arithmetic_AD=True,
        cuda_initialized=False,real_quality_evaluated=False,new_training_admission=False,
        original_quality_gate_changed=False,queued_actions=[],wall_seconds=time.monotonic()-START)
    save('verification_result_v1.json',receipt)
    print(json.dumps(receipt,ensure_ascii=False,indent=2))
    if not result.wasSuccessful():
        print((OUT/'checks_v1.txt').read_text('utf8'))
    sys.exit(not result.wasSuccessful())


if __name__ == '__main__':
    main()
