"""CPU-only contract adversaries; no native clock, Job or model executes."""
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'assets/development_sampling_qpc_contract_v1.py'
spec = importlib.util.spec_from_file_location('qpc_contract_controls', SOURCE)
qpc = importlib.util.module_from_spec(spec); spec.loader.exec_module(qpc)


def descriptor():
    return dict(schema=qpc.SCHEMA, backend=qpc.BACKEND, host_id='a'*64,
        boot_id='12345678-1234-1234-1234-123456789abc', frequency_hz=10000000,
        owner_nonce='b'*32, owner_pid=123, owner_create_time=1234.5,
        owner_start_tick=700000000, owner_deadline_tick=720000000, wall_seconds=2)


def sample(tick=700000000, **changes):
    value = {name: descriptor()[name] for name in ('backend', 'host_id', 'boot_id', 'frequency_hz')}
    value['tick'] = tick; value.update(changes); return value


class ContractChecks(unittest.TestCase):
    def test_import_default_has_no_file_process_native_io(self):
        raw = SOURCE.read_bytes(); module = dict(__file__=str(SOURCE), __name__='fresh_qpc_contract')
        def refuse(*args, **kwargs): raise AssertionError('Unrequested I/O')
        with patch('builtins.open', refuse), patch.object(Path, 'open', refuse), \
                patch('subprocess.Popen', refuse), patch('ctypes.WinDLL', refuse, create=True):
            exec(compile(raw, str(SOURCE), 'exec'), module)
            self.assertEqual(module['validate_descriptor'](descriptor()), descriptor())

    def test_original_integer_stop_and_cleanup_join(self):
        desc = descriptor(); stop = sample(720100000)
        cleanup = dict(schema=qpc.CLEANUP_SCHEMA, descriptor=desc, stop_tick=stop['tick'],
            cleanup_deadline_tick=740100000, cleanup_grace_seconds=2)
        self.assertEqual(qpc.timing_values(desc, stop, cleanup, sample(740100000)),
            dict(execution_elapsed_ticks=20100000, cleanup_elapsed_ticks=20000000, elapsed_ticks=40100000))

    def test_one_tick_cleanup_overrun_fails(self):
        desc = descriptor(); stop = sample(720000000)
        cleanup = dict(schema=qpc.CLEANUP_SCHEMA, descriptor=desc, stop_tick=stop['tick'],
            cleanup_deadline_tick=740000000, cleanup_grace_seconds=2)
        with self.assertRaises(qpc.QPCContractError): qpc.timing_values(desc, stop, cleanup, sample(740000001))

    def test_float_display_cannot_create_or_extend_deadline(self):
        desc = descriptor(); desc['owner_deadline_tick'] = 720000000.0
        with self.assertRaises(qpc.QPCContractError): qpc.validate_descriptor(desc)

    def test_exact_typed_integer_fields(self):
        for key in ('owner_start_tick', 'owner_deadline_tick', 'frequency_hz', 'owner_pid', 'wall_seconds'):
            for value in (True, 1.0, -1, '1', None):
                with self.subTest(key=key, value=value):
                    bad = descriptor(); bad[key] = value
                    with self.assertRaises(qpc.QPCContractError): qpc.validate_descriptor(bad)

    def test_mutated_descriptor_and_legacy_fields_rejected(self):
        for key, value in (('started_monotonic', 1.0), ('owner_deadline_tick', 720000001),
                ('owner_nonce', 'B'*32), ('owner_create_time', 1234), ('schema', 'legacy')):
            with self.subTest(key=key):
                bad = descriptor(); bad[key] = value
                with self.assertRaises(qpc.QPCContractError): qpc.validate_descriptor(bad)

    def test_domain_drift_and_counter_reversal_rejected(self):
        for changes in (dict(backend='PYTHON_MONOTONIC'), dict(host_id='c'*64),
                dict(boot_id='87654321-1234-1234-1234-123456789abc'), dict(frequency_hz=10000001),
                dict(tick=699999999), dict(tick=True)):
            with self.subTest(changes=changes):
                with self.assertRaises(qpc.QPCContractError): qpc.require_domain(descriptor(), sample(**changes))

    def test_cleanup_cannot_renew_original_descriptor(self):
        desc = descriptor(); renewed = copy.deepcopy(desc)
        renewed['owner_start_tick'] += 1; renewed['owner_deadline_tick'] += 1
        bad = dict(schema=qpc.CLEANUP_SCHEMA, descriptor=renewed, stop_tick=720000000,
            cleanup_deadline_tick=740000000, cleanup_grace_seconds=2)
        with self.assertRaises(qpc.QPCContractError):
            qpc.timing_values(desc, sample(720000000), bad, sample(720000001))

    def test_same_tick_and_low_frequency_integer_valid(self):
        desc = descriptor(); desc.update(frequency_hz=1, owner_start_tick=0, owner_deadline_tick=2)
        obs = sample(0, frequency_hz=1)
        self.assertEqual(qpc.require_domain(desc, obs), 0)

    def test_signed_overflow_and_malformed_sample_fields_rejected(self):
        for value in ((1 << 63), -1, False, 0.0):
            with self.subTest(value=value):
                with self.assertRaises(qpc.QPCContractError): qpc.validate_sample(sample(value))
        bad = sample(); bad['extra'] = 0
        with self.assertRaises(qpc.QPCContractError): qpc.validate_sample(bad)

    def test_private_loader_refuses_paths_before_open(self):
        for path in ('../utils/__init__.py', '/tmp/code.py', 'C:/code.py', 'assets\\code.py', 'assets//code.py'):
            with self.subTest(path=path), patch.object(Path, 'open', side_effect=AssertionError('must not open')):
                with self.assertRaises(qpc.QPCContractError):
                    qpc.load_bound_module(dict(path=path, bytes=1, sha256='a'*64), root=ROOT)

    def test_frozen_loader_refuses_size_mismatch(self):
        bad = dict(qpc.CLOCK_BINDING); bad['bytes'] += 1
        with patch.object(Path, 'open', side_effect=AssertionError('must not read wrong size')):
            with self.assertRaises(qpc.QPCContractError): qpc.load_bound_module(bad, root=ROOT)

    def test_loader_refuses_digest_mismatch_and_no_package_initializer(self):
        bad = dict(qpc.CLOCK_BINDING); bad['sha256'] = '0'*64
        with self.assertRaises(qpc.QPCContractError): qpc.load_bound_module(bad, root=ROOT)
        import sys
        before = set(sys.modules)
        loaded = qpc.clock_module(root=ROOT)
        self.assertEqual(loaded.BACKEND, qpc.BACKEND)
        self.assertFalse(any(name in set(sys.modules)-before for name in ('utils', 'models', 'datasets')))
        self.assertEqual(loaded.NativeQPC().last_receipt, None)

    def test_production_and_sealed_component_pure_validation_agree(self):
        sealed = qpc.clock_module(root=ROOT)
        for key in qpc.DESCRIPTOR_KEYS:
            for value in (None, True, 'garbage', 1.0, 0, (1 << 63)):
                bad = descriptor(); bad[key] = value
                outcomes = []
                for validate in (qpc.validate_descriptor, sealed.validate_descriptor):
                    try: validate(bad)
                    except ValueError: outcomes.append(False)
                    else: outcomes.append(True)
                self.assertEqual(outcomes[0], outcomes[1], (key, value))


def main():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ContractChecks)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print(json.dumps(dict(status='PASS_QPC_CONTRACT_CPU_CONTROLS' if result.wasSuccessful() else 'FAIL',
        tests_run=result.testsRun, failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped),
        native_qpc_calls=0, native_jobs=0, actual_model_calls=0, gpu_queries=0), sort_keys=True))
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__': raise SystemExit(main())
