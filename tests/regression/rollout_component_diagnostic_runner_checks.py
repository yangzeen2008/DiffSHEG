"""CPU controls for the E163 wrapper; no GPU/weights/supervisor subprocess."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch

from assets import prepare_v5_rollout_component_diagnostic as prepare
from assets import rollout_component_evidence_contract as contract
from assets import run_v5_rollout_component_diagnostic as runner
from assets.rollout_component_diagnostic_runtime import ComponentDiagnosticFailure
from utils.rollout_stage0_runtime import ResourceStop


ROOT = Path(__file__).resolve().parents[2]
DIGEST = 'a' * 64


class ComponentDiagnosticRunnerChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.no_load = patch('torch.load', side_effect=AssertionError('Research weights forbidden'))
        cls.no_init = patch('torch.cuda.init', side_effect=AssertionError('CUDA forbidden'))
        cls.no_lazy = patch('torch.cuda._lazy_init', side_effect=AssertionError('CUDA forbidden'))
        cls.no_load.start(); cls.no_init.start(); cls.no_lazy.start()
        directory = ROOT / 'bvh_output/root_motion_validation/principal_v5_temporalA'
        original = json.loads((directory / 'rollout_combination_v1/protocol.json').read_text(encoding='utf-8'))
        diagnostic = json.loads((directory / 'rollout_combination_diagnostic_v1/protocol.json').read_text(encoding='utf-8'))
        cls.bindings = dict(original['source_bindings'], **diagnostic['additional_source_bindings'])
        cls.assert_frozen()

    @classmethod
    def assert_frozen(cls):
        if len(cls.bindings) != 97:
            raise AssertionError('Expected unchanged E162 97-source inventory')
        for name, expected in cls.bindings.items():
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
                raise AssertionError('Frozen source changed: ' + name)

    @classmethod
    def tearDownClass(cls):
        try:
            cls.assert_frozen()
            if torch.cuda.is_initialized():
                raise AssertionError('CUDA initialized during CPU wrapper checks')
        finally:
            cls.no_load.stop(); cls.no_init.stop(); cls.no_lazy.stop()

    def failure(self):
        return ComponentDiagnosticFailure({
            'diagnostic_report': {
                'primary_error': {'type': 'RuntimeError', 'message': 'primary joint gate failure', 'stage': 'compare'},
                'secondary_errors': [], 'resource_stopped': False},
            'raw_gradient_payload': {}, 'outputs_by_path': {},
            'endpoint_observation_metadata': {'completed_components': []},
        })

    def fixture(self, temporary):
        root = Path(temporary).resolve()
        protocol_path = root / 'protocol.json'
        protocol_path.write_text('{}', encoding='utf-8')
        protocol = {'cases': [copy.deepcopy(contract.CASE)], 'budget': copy.deepcopy(contract.EXECUTION_BUDGET)}
        return root, protocol_path, protocol

    def protocol_mocks(self, stack, protocol):
        sha = stack.enter_context(patch.object(prepare, 'sha', return_value=DIGEST))
        validate = stack.enter_context(patch.object(prepare, 'validate_protocol', return_value=(protocol, None, None, None)))
        envelope = stack.enter_context(patch.object(prepare, 'load_envelope', return_value=protocol))
        return sha, validate, envelope

    def test_success_passes_single_existing_endpoint_callback_then_exports_actual_success_payload(self):
        payload = {'actual_success_payload': True}
        report = {'worker_report': True}
        evaluate = Mock(return_value=(report, 'generated', None, {'component_success_payload': payload}))
        writer = Mock()
        result = runner.evaluate_and_export(evaluate, ('argument',), {'epoch': 10}, writer)
        self.assertIs(result, report)
        evaluate.assert_called_once_with('argument', endpoint_observer=writer.observe, epoch=10)
        writer.finish.assert_called_once_with(payload)

    def test_math_failure_keeps_same_primary_exception_exports_once_and_does_not_retry(self):
        failure = self.failure()
        evaluate = Mock(side_effect=failure)
        writer = Mock()
        with self.assertRaises(ComponentDiagnosticFailure) as caught:
            runner.evaluate_and_export(evaluate, (), {}, writer)
        self.assertIs(caught.exception, failure)
        evaluate.assert_called_once()
        writer.finish.assert_called_once_with(failure.payload)
        self.assertEqual(failure.primary_error['message'], 'primary joint gate failure')
        self.assertEqual(failure.secondary_errors, [])

    def test_secondary_export_io_error_preserves_primary_and_payload_observations(self):
        failure = self.failure()
        evaluate = Mock(side_effect=failure)
        writer = Mock()
        writer.finish.side_effect = OSError('synthetic disk unavailable')
        with self.assertRaises(ComponentDiagnosticFailure) as caught:
            runner.evaluate_and_export(evaluate, (), {}, writer)
        self.assertIs(caught.exception, failure)
        self.assertEqual(evaluate.call_count, 1)
        self.assertEqual(writer.finish.call_count, 1)
        self.assertEqual(failure.primary_error['message'], 'primary joint gate failure')
        secondary = failure.secondary_errors[-1]
        self.assertEqual(secondary['type'], 'OSError')
        self.assertEqual(secondary['stage'], 'component_export')
        self.assertEqual(failure.payload['diagnostic_report']['secondary_errors'], failure.secondary_errors)
        self.assertFalse(failure.resource_stopped)

    def test_any_previously_observed_resource_stop_forbids_complete_export(self):
        for observed in ('attribute', 'payload', 'primary', 'secondary', 'payload_secondary'):
            with self.subTest(source=observed):
                failure = self.failure()
                error = {'type': 'ResourceStop', 'message': 'observed cap', 'stage': 'reference.vjp'}
                if observed == 'attribute':
                    failure.resource_stopped = True
                elif observed == 'payload':
                    failure.payload['diagnostic_report']['resource_stopped'] = True
                elif observed == 'primary':
                    failure.primary_error.update(error)
                elif observed == 'secondary':
                    failure.secondary_errors.append(error)
                else:
                    failure.payload['diagnostic_report']['secondary_errors'] = [error]
                evaluate = Mock(side_effect=failure)
                writer = Mock()
                with self.assertRaises(ComponentDiagnosticFailure) as caught:
                    runner.evaluate_and_export(evaluate, (), {}, writer)
                self.assertIs(caught.exception, failure)
                evaluate.assert_called_once()
                writer.finish.assert_not_called()
                self.assertTrue(failure.resource_stopped)
                self.assertIs(failure.payload['diagnostic_report']['resource_stopped'], True)

    def test_export_resource_stop_is_secondary_and_sticky_in_the_payload(self):
        failure = self.failure()
        evaluate = Mock(side_effect=failure)
        writer = Mock()
        writer.finish.side_effect = ResourceStop('synthetic export deadline')
        with self.assertRaises(ComponentDiagnosticFailure) as caught:
            runner.evaluate_and_export(evaluate, (), {}, writer)
        self.assertIs(caught.exception, failure)
        self.assertEqual(evaluate.call_count, 1)
        self.assertEqual(writer.finish.call_count, 1)
        self.assertEqual(failure.primary_error['message'], 'primary joint gate failure')
        self.assertEqual(failure.secondary_errors[-1]['type'], 'ResourceStop')
        self.assertTrue(failure.resource_stopped)
        self.assertIs(failure.payload['diagnostic_report']['resource_stopped'], True)
        self.assertEqual(failure.payload['diagnostic_report']['secondary_errors'], failure.secondary_errors)

    def test_unwrapped_execution_error_cannot_trigger_export_or_retry(self):
        evaluate = Mock(side_effect=ValueError('source identity refusal'))
        writer = Mock()
        with self.assertRaisesRegex(ValueError, 'source identity refusal'):
            runner.evaluate_and_export(evaluate, (), {}, writer)
        evaluate.assert_called_once()
        writer.finish.assert_not_called()

    def test_success_export_stop_propagates_without_retrying_computation(self):
        evaluate = Mock(return_value=({}, None, None, {'component_success_payload': {}}))
        writer = Mock()
        writer.finish.side_effect = ResourceStop('synthetic post-case export deadline')
        with self.assertRaisesRegex(ResourceStop, 'post-case export'):
            runner.evaluate_and_export(evaluate, (), {}, writer)
        evaluate.assert_called_once()
        writer.finish.assert_called_once_with({})

    def test_default_validates_without_launching_or_creating_any_output(self):
        with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
            root, path, protocol = self.fixture(temporary)
            _, validate, envelope = self.protocol_mocks(stack, protocol)
            launch = stack.enter_context(patch('utils.rollout_process_supervisor.supervise_worker',
                side_effect=AssertionError('Default launch forbidden')))
            worker = stack.enter_context(patch.object(runner, 'worker', side_effect=AssertionError('Worker forbidden')))
            capture = io.StringIO()
            with redirect_stdout(capture):
                code = runner.main(['--protocol', str(path), '--root', str(root), '--out', str(root / 'unused')])
            self.assertEqual(code, 0)
            result = json.loads(capture.getvalue())
            self.assertEqual(result['status'], 'VALIDATED_NOT_EXECUTED')
            self.assertEqual(result['optimizer_updates'], 0)
            self.assertFalse(result['training_authorized'])
            validate.assert_called_once_with(path, root=root)
            envelope.assert_not_called(); launch.assert_not_called(); worker.assert_not_called()
            self.assertEqual(list(root.iterdir()), [path])

    def test_expected_digest_mismatch_rejects_before_validation_launch_or_output(self):
        with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
            root, path, protocol = self.fixture(temporary)
            _, validate, envelope = self.protocol_mocks(stack, protocol)
            launch = stack.enter_context(patch('utils.rollout_process_supervisor.supervise_worker'))
            with self.assertRaisesRegex(ValueError, 'digest differs'):
                runner.main(['--protocol', str(path), '--root', str(root), '--execute',
                             '--expected-protocol-sha256', 'f' * 64])
            validate.assert_not_called(); envelope.assert_not_called(); launch.assert_not_called()
            self.assertEqual(list(root.iterdir()), [path])

    def test_execute_uses_one_owned_supervisor_and_keeps_original_cold_budgets(self):
        with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
            root, path, protocol = self.fixture(temporary)
            _, validate, envelope = self.protocol_mocks(stack, protocol)
            receipt = {'status': 'STOP_INCOMPLETE', 'completed': False, 'cleanup_verified': True,
                       'stop_reason': 'synthetic deadline'}
            launch = stack.enter_context(patch('utils.rollout_process_supervisor.supervise_worker', return_value=receipt))
            worker = stack.enter_context(patch.object(runner, 'worker', side_effect=AssertionError('Parent cannot run GPU')))
            with redirect_stdout(io.StringIO()):
                code = runner.main(['--protocol', str(path), '--root', str(root), '--execute'])
            self.assertEqual(code, 2)
            launch.assert_called_once(); worker.assert_not_called(); validate.assert_not_called()
            envelope.assert_called_once_with(path)
            command, output, budget = launch.call_args.args
            self.assertIn('--_worker', command)
            self.assertIn('--expected-protocol-sha256', command)
            self.assertEqual(command[-1], DIGEST)
            self.assertEqual(output, root / 'run_v1')
            self.assertEqual(budget['wall_time_seconds'], 1800)
            self.assertEqual(budget['case_wall_time_seconds'], 1800)
            self.assertEqual(len(budget['case_ids']), 1)
            self.assertEqual(budget['case_ids'], contract.EXECUTION_BUDGET['case_ids'])
            acceptance = json.loads((output / 'acceptance_receipt.json').read_text(encoding='utf-8'))
            self.assertFalse(acceptance['accepted']); self.assertFalse(acceptance['scientific_passed'])
            self.assertEqual(acceptance['artifact_review'], 'NOT_RUN_SEPARATE_CPU_REVIEW_REQUIRED')
            self.assertEqual(acceptance['optimizer_updates'], 0)
            self.assertEqual(json.loads((output / 'parent_receipt.json').read_text()), receipt)

    def test_completed_supervisor_still_requires_separate_artifact_review_and_no_training(self):
        with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
            root, path, protocol = self.fixture(temporary)
            self.protocol_mocks(stack, protocol)
            launch = stack.enter_context(patch('utils.rollout_process_supervisor.supervise_worker', return_value={
                'status': 'COMPLETE', 'completed': True, 'cleanup_verified': True, 'stop_reason': None}))
            with redirect_stdout(io.StringIO()):
                code = runner.main(['--protocol', str(path), '--root', str(root), '--execute'])
            self.assertEqual(code, 0)
            launch.assert_called_once()
            acceptance = json.loads((root / 'run_v1/acceptance_receipt.json').read_text(encoding='utf-8'))
            self.assertFalse(acceptance['accepted']); self.assertFalse(acceptance['scientific_passed'])
            self.assertFalse(acceptance['training_authorized'])

    def test_existing_or_escaped_execution_output_is_preserved_and_never_launched(self):
        for output_kind in ('existing', 'outside', 'protocol_parent'):
            with self.subTest(output=output_kind), tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
                root, path, protocol = self.fixture(temporary)
                self.protocol_mocks(stack, protocol)
                launch = stack.enter_context(patch('utils.rollout_process_supervisor.supervise_worker'))
                output = root / 'existing'
                if output_kind == 'existing':
                    output.mkdir(); (output / 'keep').write_bytes(b'prior evidence')
                    error = FileExistsError
                elif output_kind == 'outside':
                    output = root.parent / (root.name + '_outside')
                    error = ValueError
                else:
                    output = path.parent
                    error = ValueError
                with self.assertRaises(error):
                    runner.main(['--protocol', str(path), '--root', str(root), '--out', str(output), '--execute'])
                launch.assert_not_called()
                if output_kind == 'existing':
                    self.assertEqual((output / 'keep').read_bytes(), b'prior evidence')
                elif output_kind == 'outside':
                    self.assertFalse(output.exists())

    def test_unsupervised_internal_worker_never_runs_or_writes(self):
        for source in ('missing_nonce', 'wrong_directory'):
            with self.subTest(source=source), tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
                root, path, protocol = self.fixture(temporary)
                self.protocol_mocks(stack, protocol)
                env = {} if source == 'missing_nonce' else {
                    'DIFFSHEG_SUPERVISOR_NONCE': 'synthetic-owned-nonce',
                    'DIFFSHEG_SUPERVISOR_DIR': str(root / 'wrong')}
                stack.enter_context(patch.dict(os.environ, env, clear=True))
                worker = stack.enter_context(patch.object(runner, 'worker'))
                with self.assertRaisesRegex(ValueError, 'owning supervisor'):
                    runner.main(['--protocol', str(path), '--root', str(root), '--out', str(root),
                                 '--_worker', '--expected-protocol-sha256', DIGEST])
                worker.assert_not_called()
                self.assertEqual(list(root.iterdir()), [path])

    def test_internal_worker_requires_output_and_expected_digest(self):
        for missing in ('output', 'digest'):
            with self.subTest(missing=missing), tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
                root, path, protocol = self.fixture(temporary)
                self.protocol_mocks(stack, protocol)
                worker = stack.enter_context(patch.object(runner, 'worker'))
                argv = ['--protocol', str(path), '--root', str(root), '--_worker']
                argv += ['--expected-protocol-sha256', DIGEST] if missing == 'output' else ['--out', str(root)]
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                    runner.main(argv)
                self.assertEqual(caught.exception.code, 2)
                worker.assert_not_called()
                self.assertEqual(list(root.iterdir()), [path])

    def test_owned_worker_failure_receipt_preserves_primary_secondary_and_zero_update_scope(self):
        with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
            root, path, protocol = self.fixture(temporary)
            self.protocol_mocks(stack, protocol)
            output = root / 'owned'; output.mkdir()
            stack.enter_context(patch.dict(os.environ, {'DIFFSHEG_SUPERVISOR_NONCE': 'synthetic-owned-nonce',
                'DIFFSHEG_SUPERVISOR_DIR': str(output)}, clear=True))
            failure = self.failure()
            failure.secondary_errors.append({'type': 'OSError', 'message': 'synthetic disk', 'stage': 'component_export'})
            worker = stack.enter_context(patch.object(runner, 'worker', side_effect=failure))
            with redirect_stderr(io.StringIO()):
                code = runner.main(['--protocol', str(path), '--root', str(root), '--out', str(output),
                                    '--_worker', '--expected-protocol-sha256', DIGEST])
            self.assertEqual(code, 1)
            worker.assert_called_once_with(path, root, output, expected_protocol_sha256=DIGEST)
            stopped = json.loads((output / 'stopped.json').read_text(encoding='utf-8'))
            self.assertEqual(stopped['primary_error'], failure.primary_error)
            self.assertEqual(stopped['secondary_errors'], failure.secondary_errors)
            self.assertFalse(stopped['resource_stopped'])
            self.assertEqual(stopped['optimizer_updates'], 0)
            self.assertFalse(stopped['scientific_passed']); self.assertFalse(stopped['training_authorized'])

    def test_plain_worker_resource_stop_is_marked_sticky_in_terminal_receipt(self):
        with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
            root, path, protocol = self.fixture(temporary)
            self.protocol_mocks(stack, protocol)
            output = root / 'owned'; output.mkdir()
            stack.enter_context(patch.dict(os.environ, {'DIFFSHEG_SUPERVISOR_NONCE': 'synthetic-owned-nonce',
                'DIFFSHEG_SUPERVISOR_DIR': str(output)}, clear=True))
            worker = stack.enter_context(patch.object(runner, 'worker', side_effect=ResourceStop('synthetic deadline')))
            with redirect_stderr(io.StringIO()):
                code = runner.main(['--protocol', str(path), '--root', str(root), '--out', str(output),
                                    '--_worker', '--expected-protocol-sha256', DIGEST])
            self.assertEqual(code, 1)
            worker.assert_called_once()
            stopped = json.loads((output / 'stopped.json').read_text(encoding='utf-8'))
            self.assertEqual(stopped['error_type'], 'ResourceStop')
            self.assertIs(stopped['resource_stopped'], True)

    def test_worker_heartbeat_shutdown_error_cannot_replace_early_identity_failure(self):
        heartbeat = Mock()
        heartbeat.close.side_effect = RuntimeError('synthetic heartbeat close failure')
        with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
            root, path, _ = self.fixture(temporary)
            stack.enter_context(patch.object(prepare, 'sha', return_value='f' * 64))
            validate = stack.enter_context(patch.object(prepare, 'validate_protocol'))
            stack.enter_context(patch('assets.run_v5_rollout_combination_diagnostic.WorkerHeartbeat', return_value=heartbeat))
            init = stack.enter_context(patch('assets.run_v5_rollout_combination_diagnostic.initialize_cuda',
                                             side_effect=AssertionError('No CUDA before identity validation')))
            with self.assertRaisesRegex(ValueError, 'Protocol identity changed') as caught:
                runner.worker(path, root, root, expected_protocol_sha256=DIGEST)
            self.assertEqual(caught.exception.primary_error['type'], 'ValueError')
            self.assertEqual(caught.exception.secondary_errors[-1]['stage'], 'heartbeat_close')
            self.assertEqual(caught.exception.secondary_errors[-1]['message'], 'synthetic heartbeat close failure')
            validate.assert_not_called(); init.assert_not_called()
            heartbeat.start.assert_called_once(); heartbeat.close.assert_called_once()
            self.assertEqual(heartbeat.telemetry(), (0, 0, 0))


if __name__ == '__main__':
    unittest.main(verbosity=2)
