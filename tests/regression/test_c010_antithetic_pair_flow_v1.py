"""New I->AT->evaluation CPU integration; no process launch or neural import."""
import copy
from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import types
import unittest

from assets import c010_antithetic_pair_flow_v1 as F
from assets import c010_antithetic_pair_supervision_v1 as S
from assets import c010_antithetic_pair_real_ports_v1 as P
from assets.c010_antithetic_pair_cold_v1 import ColdArmFactory, compile_private_cold_type
from assets.c010_antithetic_learning_backend_v1 import Limits, LearningStop
from utils.c010_auxiliary_bundle_prepare_v1 import cases


CASES = [c['id'] for c in cases()]


class Clock:
    def __init__(self): self.now = 0.
    def __call__(self): return self.now
    def sleep(self, seconds): self.now += seconds


class Process:
    def __init__(self, pid, created, parents=()):
        self.pid, self.created, self.ancestry = pid, created, parents
        self.code = None
    def create_time(self): return self.created
    def parents(self): return list(self.ancestry)
    def poll(self): return self.code
    def wait(self, timeout):
        if self.code is None: raise RuntimeError('fixture process still alive')
        return self.code


class Job:
    synthetic_only = True
    def __init__(self, root, expected, packet, base=100, *, linger=False, hang=False, bad_nonce=False, over_cuda=False):
        self.root, self.expected, self.packet = root, expected, packet
        self.owner = Process(10, 1.)
        self.child = Process(base, float(base), [self.owner])
        self.worker = Process(base+1, float(base+1), [self.child, self.owner])
        self.launcher_identity = dict(pid=self.child.pid, create_time=self.child.create_time())
        self.registration = dict(expected, pid=self.worker.pid, create_time=self.worker.create_time())
        if bad_nonce: self.registration['nonce'] = 'old-nonce'
        self.ticks = self.kill_calls = 0
        self.linger, self.hang, self.over_cuda, self.requested = linger, hang, over_cuda, False
        self.live_descendant = linger
    def read_telemetry(self):
        return dict(self.expected, sequence=self.ticks, cuda_allocated_bytes=(11 << 30) if self.over_cuda else 0,
                    cuda_reserved_bytes=0)
    def validate_completion(self, expected): return copy.deepcopy(self.packet)
    def stop_requested(self): return False
    def request_stop(self, reason): self.requested = True


class Controls:
    synthetic_only = True
    def __init__(self, job, clock): self.job, self.clock = job, clock
    def current_identity(self): return dict(pid=10, create_time=1.)
    def verify_descendant(self, child, packet):
        p = self.job.child if packet['pid'] == child.pid else self.job.worker
        if p.create_time() != packet['create_time']: raise RuntimeError('bad fixture identity')
        return p
    def observe_tree(self, child, known, enforce=True):
        self.job.ticks += 1
        self.clock.now += 1
        known[self.job.worker.pid] = self.job.worker.create_time()
        if self.job.ticks >= 2 and not self.job.hang:
            child.code = 0
        return 256
    def stop_known(self, known, deadline):
        self.job.kill_calls += 1
        self.job.child.code = self.job.child.code if self.job.child.code is not None else -9
        self.job.live_descendant = False
    def _owned_exit_observation(self, known):
        alive = self.job.child.code is None or self.job.live_descendant
        return dict(all_recorded_owned_identities_exited=not alive, recorded_identities=len(known),
                    rows=[dict(pid=k, create_time=v, matching_identity_alive=alive) for k, v in known.items()])


class EvaluationFixture:
    synthetic_only = True
    def __init__(self, mode=None): self.mode, self.label_calls = mode, 0
    def generate_current_slots(self, slots, family):
        rows = [dict(family=family, track=slot, case_id=case, status='GENERATION_COMPLETE', frames=60,
                     label_payload_reads=0, endpoint_sha256=b['sha256'],
                     conditions_sha256='cond-'+case, noise_sha256='noise-'+case)
                for slot, b in slots.items() for case in CASES]
        if self.mode == 'missing': rows.pop()
        if self.mode == 'duplicate': rows[-1] = copy.deepcopy(rows[0])
        if self.mode == 'noise': rows[-1]['noise_sha256'] = 'wrong'
        if self.mode == 'endpoint': rows[-1]['endpoint_sha256'] = 'old-endpoint'
        return rows
    def measure_original_risk_and_quality(self, slots, rows, unlock):
        self.label_calls += 1
        if not unlock['generation_complete']: raise AssertionError('early labels')
        return dict(family=unlock['family'], numerical_complete=True, default_promotion=False,
            quality_rules_changed=False, counts=copy.deepcopy(F.disabled_contract()['expected_evaluation']))


class Ports:
    synthetic_only = True
    def __init__(self, root, *, fail_arm=None, mismatch=None, linger=False, stale_eval=False):
        self.family, self.parent_binding = 'new-cpu-family', dict(path='synthetic_parent', bytes=1, sha256='a'*64)
        self.root, self.calls, self.jobs = root, [], []
        self.clock, self.limits = Clock(), replace(Limits(), total_seconds=50, arm_seconds=5,
                                                   evaluation_seconds=5, cleanup_seconds=1)
        self.fail_arm, self.mismatch, self.linger, self.stale_eval = fail_arm, mismatch, linger, stale_eval
        self.evaluator = EvaluationFixture()

    def monitor(self, stage, packet, base):
        expected = dict(stage=stage, nonce='current-'+stage, contract_sha256=F.digest(F.disabled_contract()))
        job = Job(self.root, expected, packet, base, linger=self.linger and stage == 'TRAIN_I')
        self.jobs.append(job)
        observed = S.StageSupervisor().exercise_cpu_fixture(job, Controls(job, self.clock), expected=expected,
            limits=self.limits, owner_started=0., clock=self.clock, sleep=self.clock.sleep)
        if observed['status'] == 'STOP': return dict(status='STOP', family=self.family, supervisor=observed)
        result = observed['handoff']
        result['all_owned_identities_exited'] = observed['exits']['all_recorded_owned_identities_exited']
        return result

    def train_fresh_parent(self, arm, parent, family):
        self.calls.append(('train', arm, parent['sha256']))
        anchor = {k: '1'*64 for k in F.ANCHOR_FIELDS}
        anchor['Adam_step'] = 1510
        if self.mismatch == 'anchor' and arm == 'AT': anchor['initial_RNG'] = '2'*64
        endpoint = dict(path=arm+'/synthetic_e014', bytes=1, sha256=('b' if arm == 'I' else 'c')*64,
                        source_arm=arm, family=family, epoch=14, additional_updates=755)
        packet = dict(status='STOP' if self.fail_arm == arm else 'PASS_TRAINING_ARM_ONLY_NOT_QUALITY',
            arm=arm, family=family, worker=dict(pid=(101 if arm=='I' else 201), create_time=float(101 if arm=='I' else 201)),
            restore_parent_sha256=parent['sha256'], loaded_from='ORIGINAL_PARENT_ONLY', restore_anchor=anchor,
            endpoint=endpoint, counts=copy.deepcopy(F.disabled_contract()['expected_train_per_arm']))
        if self.mismatch == 'count' and arm == 'I': packet['counts']['updates'] = 754
        if self.mismatch == 'warm' and arm == 'AT': packet['loaded_from'] = 'I_ENDPOINT'
        return self.monitor('TRAIN_'+arm, packet, 100 if arm == 'I' else 200)

    def evaluate_fresh_process(self, endpoints, family):
        self.calls.append(('evaluate', tuple(sorted(endpoints))))
        result = F.ExistingEvaluationBridge().exercise_cpu_fixture(self.evaluator, family, endpoints, CASES)
        if self.stale_eval: result['current_endpoints_digest'] = 'old-comparison'
        packet = dict(status='COMPLETE_NUMERICAL_EVALUATION_NOT_QUALITY_PASS', family=family,
            worker=dict(pid=301, create_time=301.), evaluation=result)
        return self.monitor('EVALUATE', packet, 300)


class PairIntegrationTests(unittest.TestCase):
    def test_full_new_pair_stage_order_exit_barriers_and_all30_handoff(self):
        with tempfile.TemporaryDirectory() as tmp:
            ports = Ports(Path(tmp))
            result = F.PairCoordinator().exercise_cpu_fixture(ports, F.disabled_contract())
            self.assertEqual(result['status'], 'PASS_CPU_PAIR_HANDOFF_ONLY')
            self.assertEqual([c[:2] for c in ports.calls], [('train', 'I'), ('train', 'AT'),
                                                       ('evaluate', ('AT', 'E9', 'I'))])
            self.assertEqual(ports.calls[0][2], ports.calls[1][2])
            self.assertEqual(ports.evaluator.label_calls, 1)
            self.assertEqual(len(result['stages']), 3)
            self.assertTrue(all(s['all_owned_identities_exited'] for s in result['stages']))
            self.assertEqual(result['actual_research_updates'], 0)
            self.assertFalse(result['automatic_retry'])
            self.assertEqual(result['queue'], [])

    def test_failed_first_arm_does_not_start_second_or_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            ports = Ports(Path(tmp), fail_arm='I')
            result = F.PairCoordinator().exercise_cpu_fixture(ports, F.disabled_contract())
            self.assertEqual(result['status'], 'STOP')
            self.assertEqual(len(ports.calls), 1)
            self.assertEqual(ports.evaluator.label_calls, 0)

    def test_parent_rng_mismatch_or_warm_chaining_blocks_evaluation(self):
        for mismatch in ('anchor', 'warm'):
            with self.subTest(mismatch=mismatch), tempfile.TemporaryDirectory() as tmp:
                ports = Ports(Path(tmp), mismatch=mismatch)
                result = F.PairCoordinator().exercise_cpu_fixture(ports, F.disabled_contract())
                self.assertEqual(result['status'], 'STOP')
                self.assertEqual(len(ports.calls), 2)
                self.assertEqual(ports.evaluator.label_calls, 0)

    def test_partial_arm_counter_cannot_use_fixed_final_endpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            ports = Ports(Path(tmp), mismatch='count')
            result = F.PairCoordinator().exercise_cpu_fixture(ports, F.disabled_contract())
            self.assertEqual(result['status'], 'STOP')
            self.assertEqual(len(ports.calls), 1)
            self.assertEqual(result['stages'][0]['counts']['updates'], 754)

    def test_lingering_descendant_prevents_next_cold_restore_even_after_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            ports = Ports(Path(tmp), linger=True)
            result = F.PairCoordinator().exercise_cpu_fixture(ports, F.disabled_contract())
            self.assertEqual(result['status'], 'STOP')
            self.assertEqual(len(ports.calls), 1)
            self.assertTrue(ports.jobs[0].kill_calls)
            self.assertTrue(result['stages'][0]['supervisor']['exits']['all_recorded_owned_identities_exited'])

    def test_generation_missing_duplicate_wrong_noise_or_endpoint_never_opens_labels(self):
        endpoints = {k: dict(sha256=k*32) for k in ('E9', 'I', 'AT')}
        for mode in ('missing', 'duplicate', 'noise', 'endpoint'):
            with self.subTest(mode=mode):
                fixture = EvaluationFixture(mode)
                with self.assertRaises(LearningStop):
                    F.ExistingEvaluationBridge().exercise_cpu_fixture(fixture, 'new', endpoints, CASES)
                self.assertEqual(fixture.label_calls, 0)

    def test_stale_evaluation_packet_cannot_be_attached_to_new_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            ports = Ports(Path(tmp), stale_eval=True)
            result = F.PairCoordinator().exercise_cpu_fixture(ports, F.disabled_contract())
            self.assertEqual(result['status'], 'STOP')
            self.assertIn('newly produced endpoints', result['error']['message'])

    def test_new_monitor_wrong_nonce_cleans_only_registered_current_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            expected = dict(stage='TRAIN_I', nonce='new', contract_sha256='f'*64)
            clock, job = Clock(), Job(Path(tmp), expected, {}, bad_nonce=True)
            result = S.StageSupervisor().exercise_cpu_fixture(job, Controls(job, clock), expected=expected,
                limits=replace(Limits(), total_seconds=20, cleanup_seconds=1), owner_started=0., clock=clock, sleep=clock.sleep)
            self.assertEqual(result['status'], 'STOP')
            self.assertTrue(job.requested)
            self.assertEqual({r['pid'] for r in result['exits']['rows']}, {100, 101})

    def test_new_monitor_cuda_peak_or_stage_deadline_cannot_be_overridden_by_handoff(self):
        for mode in ('cuda', 'hang'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                expected = dict(stage='TRAIN_AT', nonce='new', contract_sha256='f'*64)
                clock = Clock()
                job = Job(Path(tmp), expected, {'status': 'PASS'}, over_cuda=mode=='cuda', hang=mode=='hang')
                result = S.StageSupervisor().exercise_cpu_fixture(job, Controls(job, clock), expected=expected,
                    limits=replace(Limits(), total_seconds=20, arm_seconds=4, cleanup_seconds=1),
                    owner_started=0., clock=clock, sleep=clock.sleep)
                self.assertEqual(result['status'], 'STOP')
                self.assertIsNone(result['handoff'])
                self.assertTrue(job.kill_calls)

    def test_private_cold_options_keep_nine_terms_for_both_and_do_not_patch_old_module(self):
        from utils import c010_auxiliary_bundle_prepare_v1 as C
        before = C.ARMS, C.TRACKS, C.select_backward_scalar
        Cold = compile_private_cold_type({})  # Definitions only; never instantiate a neural backend.
        fixture = types.SimpleNamespace(cfg={}, device='cpu_fixture', out=Path('synthetic'),
                                        spec={'cache_root': 'synthetic_cache'})
        for arm in ('I', 'AT'):
            options = Cold._options(fixture, arm)
            self.assertEqual(options.c010_backward_terms, list(C.ORIGINAL_TERMS))
            self.assertEqual(options.c010_auxiliary_bundle_arm, arm)
        self.assertEqual((C.ARMS, C.TRACKS, C.select_backward_scalar), before)
        self.assertNotIn('torch', sys.modules)

    def test_full_nine_risk_metadata_correction_preserves_all_scalar_fields(self):
        source = dict(comparisons={'B_vs_E9': dict(splits={split: dict(own_objective='selected_four_total',
            own_objective_all_sources_decline=True, fields={'original_nine_total': dict(all_sources_decline=False, mean=7.),
            'selected_four_total': dict(all_sources_decline=True, mean=3.)}) for split in ('train', 'development')},
            own_objective_declines_on_both_fixed_supports=True)})
        old = copy.deepcopy(source)
        result = P.relabel_full_nine_risk(source)
        self.assertEqual(source, old)
        for split in ('train', 'development'):
            self.assertEqual(result['comparisons']['B_vs_E9']['splits'][split]['fields'],
                             source['comparisons']['B_vs_E9']['splits'][split]['fields'])
            self.assertEqual(result['comparisons']['B_vs_E9']['splits'][split]['own_objective'], 'original_nine_total')
        self.assertFalse(result['comparisons']['B_vs_E9']['own_objective_declines_on_both_fixed_supports'])

    def test_public_paths_remain_closed_and_coordinator_is_single_use(self):
        with self.assertRaisesRegex(RuntimeError, 'DISABLED'): F.PairCoordinator().run(training_authorized=True)
        with self.assertRaisesRegex(RuntimeError, 'DISABLED'): ColdArmFactory().open_arm(None, 'I')
        with self.assertRaisesRegex(RuntimeError, 'DISABLED'): S.StageSupervisor().watch(None)
        with self.assertRaisesRegex(RuntimeError, 'DISABLED'): P.DormantPairPorts().train_fresh_parent(None)
        with tempfile.TemporaryDirectory() as tmp:
            coordinator, ports = F.PairCoordinator(), Ports(Path(tmp))
            coordinator.exercise_cpu_fixture(ports, F.disabled_contract())
            with self.assertRaisesRegex(RuntimeError, 'Single attempt'):
                coordinator.exercise_cpu_fixture(ports, F.disabled_contract())
        self.assertNotIn('torch', sys.modules)


if __name__ == '__main__': unittest.main()
