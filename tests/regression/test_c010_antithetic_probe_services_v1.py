"""New probe role/IO/API limits only; no old pair suite and no neural imports."""
import copy
import hashlib
from pathlib import Path
import sys
import tempfile
import types
import unittest

from assets import c010_antithetic_probe_services_v1 as S
from assets import c010_antithetic_probe_transport_v1 as T
from assets import c010_antithetic_zero_update_probe_v1 as P
from assets import c010_antithetic_pair_supervision_v1 as OldMonitor


def lease_for(root, *, clock=lambda: 1.):
    owner, worker = dict(pid=11, create_time=1.), dict(pid=22, create_time=2.)
    c = dict(schema='c010_zero_update_probe_scope_v1', stage='PROBE_I', nonce='new-fixture',
        owner=owner, root=str(Path(root).resolve()), owner_started=0., deadline=10.,
        training_authorized=False, generation_authorized=False, scoring_authorized=False)
    g = dict(schema='c010_zero_update_probe_grant_v1', contract_sha256=S.canonical_sha(c), nonce=c['nonce'],
        stage=c['stage'], scope='RESTORE_AND_ZERO_UPDATE_ONLY', root=c['root'], owner=owner, worker=worker)
    return S.ProbeLease(g, c, identity=lambda: dict(current=worker, ancestors=[owner]), clock=clock)


def fake_api(*, fail_grad=False):
    class Tensor:
        def backward(self): return 'original_backward'
    class Optimizer:
        def __init__(self): self.fixture_only = True
        def step(self): return 'original_step'
    class Adam(Optimizer):
        def step(self): return 'original_adam'
    def grad(*args, **kwargs):
        if fail_grad: raise ValueError('fixture grad failed')
        return ('fixture_gradient',)
    return types.SimpleNamespace(Tensor=Tensor, optim=types.SimpleNamespace(Optimizer=Optimizer, Adam=Adam),
        autograd=types.SimpleNamespace(grad=grad, backward=lambda: None), save=lambda *args, **kwargs: 'fixture_saved')


class ProbeServiceTests(unittest.TestCase):
    def test_role_cannot_expand_to_update_generation_or_other_arm(self):
        with tempfile.TemporaryDirectory() as tmp:
            lease = lease_for(tmp)
            lease.check('PROBE_PAIR')
            services = S.ProbeServices(); services.lease = lease
            services.authorize('TRAIN_I')  # Compatibility name grants cold restoration only.
            for action in ('UPDATE_PARAMETERS', 'TRAIN_AT', 'EVALUATE', 'GENERATE'):
                with self.subTest(action=action), self.assertRaises(RuntimeError): services.authorize(action)
            with self.assertRaises(RuntimeError): services.exclusive_learning_root('I')
            with self.assertRaises(RuntimeError): services.new_evaluation_context()

    def test_wrong_nonce_contract_identity_ancestry_and_expiry_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            for mode in ('nonce', 'contract', 'identity', 'ancestry', 'expiry'):
                with self.subTest(mode=mode):
                    lease = lease_for(tmp)
                    if mode == 'nonce': lease.grant['nonce'] = 'old'
                    if mode == 'contract': lease.grant['contract_sha256'] = '0'*64
                    if mode == 'identity':
                        lease.identity = lambda: dict(current=dict(pid=22, create_time=99.), ancestors=[lease.grant['owner']])
                    if mode == 'ancestry':
                        lease.identity = lambda: dict(current=lease.grant['worker'], ancestors=[])
                    if mode == 'expiry': lease.clock = lambda: 11.
                    with self.assertRaises(RuntimeError): lease.check('FILESYSTEM')

    def test_io_selects_train_and_metadata_without_reading_val_or_unselected_payloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp); root = base/'worker'; root.mkdir()
            selected, train, lib = base/'metadata.json', base/'train', base/'lib'
            gate = S.ProbeIO(lease_for(root), read_files=[selected], cache_read_roots=[train], code_roots=[lib])
            for path in (selected, train/'motion/data.mdb', lib/'package/config.json'):
                gate.authorize_open(path, 'rb')
            gate.authorize_open(root/'new.json', 'xb')
            for path in (base/'val/data.mdb', base/'old_scores.json', lib/'unselected.pt'):
                with self.subTest(path=path), self.assertRaises(PermissionError): gate.authorize_open(path, 'rb')
            with self.assertRaises(PermissionError): gate.authorize_open(train/'axis_std.npy', 'wb')

    def test_partial_endpoint_names_and_directory_relative_links_cannot_bypass_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gate = S.ProbeIO(lease_for(root))
            for name in ('e014.tar', 'e014.tar.partial'):
                with self.subTest(name=name), self.assertRaises(PermissionError): gate.authorize_open(root/name, 'xb')
            source, target = root/'probe_roundtrip_E9.tar.partial', root/'probe_roundtrip_E9.tar'
            gate.audit('os.link', (source, target, -1, -1))
            with self.assertRaises(PermissionError): gate.audit('os.link', (source, target, 3, -1))

    def test_published_file_cannot_be_overwritten_deleted_or_renamed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); p = root/'published.json'; p.write_bytes(b'original')
            gate = S.ProbeIO(lease_for(root)); gate.seal(p)
            with self.assertRaises(PermissionError): gate.authorize_open(p, 'wb')
            with self.assertRaises(PermissionError): gate._mutation('os.remove', [(p, None)])
            with self.assertRaises(PermissionError): gate._mutation('os.rename', [(p, None), (root/'new.json', None)])
            self.assertEqual(p.read_bytes(), b'original')

    def test_zero_update_api_guard_has_one_restore_two_gradients_one_snapshot_and_no_step(self):
        api = fake_api()
        original_grad, original_step = api.autograd.grad, api.optim.Adam.step
        guard = S.ZeroUpdateAPIs(api).install()
        try:
            optimizer = api.optim.Adam()
            with self.assertRaises(RuntimeError): api.optim.Adam()
            with self.assertRaises(RuntimeError): optimizer.step()
            with self.assertRaises(RuntimeError): api.Tensor().backward()
            with self.assertRaises(RuntimeError): api.autograd.grad(None)
            with guard.action('PAIR'):
                self.assertEqual(api.autograd.grad(None), ('fixture_gradient',))
                api.autograd.grad(None)
                with self.assertRaises(RuntimeError): api.autograd.grad(None)
            with self.assertRaises(RuntimeError):
                with guard.action('PAIR'): pass
            with self.assertRaises(RuntimeError): api.save(None)
            with guard.action('ROUNDTRIP'):
                self.assertEqual(api.save(None), 'fixture_saved')
                with self.assertRaises(RuntimeError): api.save(None)
            self.assertEqual((guard.optimizer_constructions, guard.grad_attempts, guard.save_attempts), (1, 2, 1))
        finally:
            guard.close()
        self.assertIs(api.autograd.grad, original_grad)
        self.assertIs(api.optim.Adam.step, original_step)
        self.assertNotIn('torch', sys.modules)

    def test_failed_gradient_counts_as_consumed_attempt_and_pair_cannot_retry(self):
        api = fake_api(fail_grad=True); guard = S.ZeroUpdateAPIs(api).install()
        try:
            with self.assertRaises(ValueError):
                with guard.action('PAIR'): api.autograd.grad(None)
            self.assertEqual(guard.grad_attempts, 1)
            with self.assertRaises(RuntimeError):
                with guard.action('PAIR'): pass
        finally: guard.close()

    def test_probe_monitor_changes_only_admitted_stage_names_and_requires_source_pin(self):
        p = Path(OldMonitor.__file__); pin = hashlib.sha256(p.read_bytes()).hexdigest()
        before = OldMonitor.StageSupervisor._watch_body
        fn = T.probe_monitor_body(pin)
        self.assertIn(('PROBE_I', 'PROBE_AT'), fn.__code__.co_consts)
        self.assertIn(('TRAIN_I', 'TRAIN_AT', 'EVALUATE'), before.__code__.co_consts)
        self.assertIs(OldMonitor.StageSupervisor._watch_body, before)
        with self.assertRaises(RuntimeError): T.probe_monitor_body('0'*64)

    def test_proposed_probe_is_four_roots_zero_updates_and_all_real_entries_are_closed(self):
        c = P.disabled_probe_contract()
        self.assertEqual(c['total'], dict(root_calls=4, VJPs=4, updates=0, generation=0, quality_scores=0))
        self.assertFalse(c['execution_enabled'])
        self.assertTrue(c['no_clip_or_step'])
        b = c['limits_proposal']
        self.assertEqual(b['setup_seconds']+2*b['per_arm_seconds']+b['publication_seconds']+b['cleanup_seconds'],
                         b['total_seconds'])
        for fn in (P.run, S.ProbeServices().initialize, S.ProbeLease({}, {}).activate,
                   T.ClosedTransport().new_registered_stage):
            with self.assertRaises(RuntimeError): fn(training_authorized=True)
        self.assertNotIn('torch', sys.modules)


if __name__ == '__main__': unittest.main()
