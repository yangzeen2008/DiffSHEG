"""Bounded stdlib CPU controls; no real bank, checkpoint, model or CUDA access."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from assets import probe_development_sampling_source_cost_v4 as probe


class Clock:
    def __init__(self):
        self.value = 100.
    def __call__(self):
        return self.value
    def advance(self, seconds):
        self.value += seconds


def owned_fixture():
    owner = dict(pid=101, create_time=900.)
    worker = dict(pid=303, create_time=1001.)
    launcher = dict(pid=202, create_time=1000.5)
    environment = dict(DIFFSHEG_OWNER_NONCE='a'*32, DIFFSHEG_OWNER_PID='101',
        DIFFSHEG_OWNER_CREATE_TIME='900.0', DIFFSHEG_OWNER_STARTED_MONOTONIC='100.0',
        DIFFSHEG_OWNER_WORKER_START_EPOCH='1000.0', DIFFSHEG_OWNER_WALL_SECONDS='900',
        DIFFSHEG_OWNER_OUTPUT_DIR=str(ROOT.resolve()), DIFFSHEG_OWNER_CAPS_JSON=probe.canonical(probe.CAPS))
    return dict(environment=environment, output=ROOT, owner_observation=owner,
        worker_observation=worker, ancestors=[launcher, owner], now_monotonic=101., now_epoch=1002.)


class Controls(unittest.TestCase):
    def case(self, **options):
        clock = Clock(); monitor = probe.CostMonitor(started=99., clock=clock, fixture_only=True)
        backend = probe.FixtureBackend(monitor, clock=clock, **options)
        return clock, monitor, backend

    def test_complete_fixed_one_cold_window(self):
        clock, monitor, backend = self.case()
        result = probe.run_cold200(backend, monitor, clock=clock)
        self.assertEqual(result['status'], 'FIXTURE_COLD200_ONLY')
        self.assertEqual(result['synthetic_field_calls'], 200)
        self.assertEqual(result['model_calls'], 0)
        self.assertFalse(result['parent_cleanup_verified'])
        self.assertFalse(result['observations']['material_rechecked_by_worker'])
        self.assertEqual(backend.preparations, [(0, None)])
        self.assertEqual(backend.seeds, [144123])
        self.assertEqual(backend.synchronizations, 2)
        self.assertEqual(backend.close_count, 1)
        probe.validate_observations(result['observations'], execution_seconds=1., fixture_only=True)

    def test_199_actual_calls_reject(self):
        clock, monitor, backend = self.case(calls=199)
        with self.assertRaises(probe.SourceCostError):
            probe.run_cold200(backend, monitor, clock=clock)
        self.assertEqual(backend.close_count, 1)

    def test_201st_call_stops_before_increment(self):
        clock, monitor, backend = self.case(calls=201)
        with self.assertRaises(probe.SourceCostError):
            probe.run_cold200(backend, monitor, clock=clock)
        self.assertEqual(monitor.field_calls, 200)
        self.assertEqual(backend.close_count, 1)

    def test_no_warmup_or_prior_calls(self):
        clock, monitor, backend = self.case(); monitor.before_forward()
        with self.assertRaises(probe.SourceCostError):
            probe.run_cold200(backend, monitor, clock=clock)
        self.assertFalse(backend.sampled)

    def test_model_buffer_mutation_reject(self):
        clock, monitor, backend = self.case(mutate=True)
        with self.assertRaises(probe.SourceCostError):
            probe.run_cold200(backend, monitor, clock=clock)
        self.assertEqual(backend.close_count, 1)

    def test_gradients_prevent_sampling_and_cleanup(self):
        clock, monitor, backend = self.case(gradients=True)
        with self.assertRaises(probe.SourceCostError):
            probe.run_cold200(backend, monitor, clock=clock)
        self.assertFalse(backend.sampled); self.assertEqual(backend.close_count, 1)

    def test_interruption_is_not_complete(self):
        clock, monitor, backend = self.case(raising=True)
        with self.assertRaises(probe.SourceCostError):
            probe.run_cold200(backend, monitor, clock=clock)
        self.assertEqual(backend.close_count, 1)

    def test_wrong_output_dimensions(self):
        clock, monitor, backend = self.case(output_shape=(2, 34, 192))
        with self.assertRaises(probe.SourceCostError):
            probe.run_cold200(backend, monitor, clock=clock)

    def test_float64_output_reject(self):
        clock, monitor, backend = self.case(output_dtype='float64')
        with self.assertRaises(probe.SourceCostError):
            probe.run_cold200(backend, monitor, clock=clock)

    def test_nonfinite_output_reject(self):
        clock, monitor, backend = self.case(nonfinite=True)
        with self.assertRaises(probe.SourceCostError):
            probe.run_cold200(backend, monitor, clock=clock)

    def test_zero_sampler_time_reject(self):
        clock, monitor, backend = self.case()
        with mock.patch.object(clock, 'advance', lambda value: None), self.assertRaises(probe.SourceCostError):
            probe.run_cold200(backend, monitor, clock=clock)

    def test_exact_inclusive_wall_deadline_reject(self):
        clock, monitor, backend = self.case(); clock.value = 999.
        with self.assertRaises(probe.SourceCostError):
            probe.run_cold200(backend, monitor, clock=clock)
        self.assertFalse(backend.sampled)

    def test_stop_between_forwards_reject(self):
        clock, monitor, backend = self.case()
        monitor.stop_reader = lambda: monitor.field_calls >= 37
        with self.assertRaises(probe.SourceCostError):
            probe.run_cold200(backend, monitor, clock=clock)
        self.assertEqual(monitor.field_calls, 37)

    def test_cuda_cap_reject(self):
        clock, monitor, backend = self.case()
        monitor.resource_reader = lambda: dict(cuda_allocated_bytes=(2 << 30)+1,
            cuda_reserved_bytes=(2 << 30)+1, host_rss_bytes=0)
        with self.assertRaises(probe.SourceCostError):
            probe.run_cold200(backend, monitor, clock=clock)

    def test_host_rss_cap_reject(self):
        clock, monitor, backend = self.case()
        monitor.resource_reader = lambda: dict(cuda_allocated_bytes=0, cuda_reserved_bytes=0,
            host_rss_bytes=(8 << 30)+1)
        with self.assertRaises(probe.SourceCostError):
            probe.run_cold200(backend, monitor, clock=clock)

    def test_typed_resource_and_reserved_guard(self):
        clock, monitor, backend = self.case()
        for values in [dict(cuda_allocated_bytes=True, cuda_reserved_bytes=1, host_rss_bytes=0),
            dict(cuda_allocated_bytes=2, cuda_reserved_bytes=1, host_rss_bytes=0)]:
            monitor.resource_reader = lambda values=values: values
            with self.assertRaises(probe.SourceCostError):
                monitor.check()

    def test_export_cap(self):
        clock, monitor, backend = self.case()
        monitor.reserve_export(32 << 20)
        with self.assertRaises(probe.SourceCostError):
            monitor.reserve_export(1)

    def test_fixture_cannot_mix_real_monitor(self):
        clock, monitor, backend = self.case(); monitor.fixture_only = False
        with self.assertRaises(probe.SourceCostError):
            probe.run_cold200(backend, monitor, clock=clock)
        self.assertFalse(backend.sampled)

    def test_fixture_observation_cannot_become_real_proof(self):
        clock, monitor, backend = self.case()
        result = probe.run_cold200(backend, monitor, clock=clock)
        with self.assertRaises(probe.SourceCostError):
            probe.validate_observations(result['observations'], execution_seconds=1.)

    def test_wrong_seed_steps_prefix_are_fixed(self):
        clock, monitor, backend = self.case()
        for action in [lambda: backend.prepare(True, None), lambda: backend.prepare(1, None),
            lambda: backend.prepare(0, [0]), lambda: backend.seed(244123), lambda: backend.sample(25, dict(cold=True))]:
            with self.assertRaises(probe.SourceCostError):
                action()

    def test_venv_launcher_owner_ancestor_allowed(self):
        context = probe.validate_owned_context(**owned_fixture())
        self.assertEqual(context['worker']['pid'], 303)
        self.assertEqual(context['owner']['pid'], 101)

    def test_parent_pid_reuse_reject(self):
        fixture = owned_fixture(); fixture['owner_observation']['create_time'] = 901.
        with self.assertRaises(probe.SourceCostError):
            probe.validate_owned_context(**fixture)

    def test_nonancestor_owner_reject(self):
        fixture = owned_fixture(); fixture['ancestors'] = [fixture['ancestors'][0]]
        with self.assertRaises(probe.SourceCostError):
            probe.validate_owned_context(**fixture)

    def test_bool_pid_and_birth_reject(self):
        for field in ('pid', 'create_time'):
            fixture = owned_fixture(); fixture['worker_observation'][field] = True
            with self.assertRaises(probe.SourceCostError):
                probe.validate_owned_context(**fixture)

    def test_worker_before_launch_reject(self):
        fixture = owned_fixture(); fixture['worker_observation']['create_time'] = 999.
        with self.assertRaises(probe.SourceCostError):
            probe.validate_owned_context(**fixture)

    def test_budget_extension_reject(self):
        fixture = owned_fixture(); caps = dict(probe.CAPS, wall_seconds=901)
        fixture['environment']['DIFFSHEG_OWNER_CAPS_JSON'] = probe.canonical(caps)
        with self.assertRaises(probe.SourceCostError):
            probe.validate_owned_context(**fixture)

    def test_nonce_and_output_scope_reject(self):
        for name, value in [('DIFFSHEG_OWNER_NONCE', 'bad'), ('DIFFSHEG_OWNER_OUTPUT_DIR', str(ROOT.parent))]:
            fixture = owned_fixture(); fixture['environment'][name] = value
            with self.assertRaises(probe.SourceCostError):
                probe.validate_owned_context(**fixture)

    def test_nonfinite_and_duplicate_caps_reject(self):
        for value in ['{"wall_seconds":NaN}', '{"a":1,"a":2}', '{"a":1e999}']:
            with self.assertRaises(probe.SourceCostError):
                probe.strict_loads(value)

    def test_owner_deadline_and_nonfinite_reject(self):
        for value in ('nan', 'inf', '1000'):
            fixture = owned_fixture(); fixture['environment']['DIFFSHEG_OWNER_STARTED_MONOTONIC'] = value
            with self.assertRaises(probe.SourceCostError):
                probe.validate_owned_context(**fixture)

    def test_cold_result_all_scalars_parent_checked(self):
        clock, monitor, backend = self.case()
        result = probe.run_cold200(backend, monitor, clock=clock)['observations']
        for key, value in [('actual_field_calls', 199), ('actual_field_calls', True),
            ('warmup_calls', 200), ('gt_prefix', True), ('optimizer_present', True),
            ('model_training', True), ('postprocessing', True), ('finite_output', False),
            ('model_hash_after', '0'*64), ('field_call_indices', list(range(200)))]:
            bad = dict(result); bad[key] = value
            with self.assertRaises(probe.SourceCostError):
                probe.validate_observations(bad, execution_seconds=1., fixture_only=True)

    def test_sampling_time_and_cuda_parent_checked(self):
        clock, monitor, backend = self.case()
        result = probe.run_cold200(backend, monitor, clock=clock)['observations']
        for key, value in [('sampling_seconds', 0), ('sampling_seconds', 2), ('sampling_seconds', float('nan')),
            ('cuda_allocated_peak_bytes', -1), ('cuda_reserved_peak_bytes', True)]:
            bad = dict(result); bad[key] = value
            with self.assertRaises(probe.SourceCostError):
                probe.validate_observations(bad, execution_seconds=1., fixture_only=True)

    def parent_fixture(self):
        clock, monitor, backend = self.case()
        report = probe.run_cold200(backend, monitor, clock=clock)
        report.update(status='COLD200_WORKER_COMPLETE_REQUIRES_PARENT_CLEANUP', fixture_only=False,
            model_calls=200, synthetic_field_calls=0, nonce='a'*32, owner_pid=101,
            worker_pid=303, worker_create_time=1001., identity={'fixture_identity':True},
            source_producer={'fixture_source':True}, model_material_preparation={'fixture_material':True},
            bank_audit={'fixture_physical_audit':True}, metadata_publication=dict(probe.metadata_publication_summary(),
                successful_publications=1, total_io_attempts=1, maximum_attempts_observed=1))
        report['observations'].update(material_rechecked_by_worker=True,
            cuda_allocated_peak_bytes=1024, cuda_reserved_peak_bytes=2048)
        receipt = dict(nonce='a'*32, owner=dict(pid=101,create_time=900.),
            worker=dict(pid=303,create_time=1001.),
            owned_identities=[dict(pid=202,create_time=1000.5),dict(pid=303,create_time=1001.)],
            execution_elapsed_seconds=1.)
        return dict(report=report,receipt=receipt,permission=dict(identity=report['identity'],
            material=report['model_material_preparation']),report_binding={'fixture_report':True},
            artifact_bindings=[{'fixture_report':True}],source_before=report['source_producer'],
            expected_bank_audit=report['bank_audit'])

    def test_parent_correct_actual_descendant_join(self):
        fixture = self.parent_fixture()
        probe.validate_parent_worker_report(**fixture)
        for key, value in [('worker_pid',202),('worker_pid',True),('worker_create_time',1002.),
            ('owner_pid',102),('nonce','b'*32)]:
            bad = copy.deepcopy(fixture); bad['report'][key] = value
            with self.assertRaises(probe.SourceCostError):
                probe.validate_parent_worker_report(**bad)

    def test_parent_metadata_io_summary_typed_count_retry_and_cap_joins(self):
        fixture = self.parent_fixture()
        for key, value in (('successful_publications', True), ('total_io_attempts', 0),
            ('total_io_attempts', 6), ('same_io_retries', 1), ('maximum_attempts_observed', 6),
            ('requested_wait_seconds', .076), ('automatic_task_retries', True),
            ('budget_extension', True), ('scope', 'UNKNOWN')):
            with self.subTest(key=key):
                bad = copy.deepcopy(fixture); bad['report']['metadata_publication'][key] = value
                with self.assertRaises(probe.SourceCostError): probe.validate_parent_worker_report(**bad)
        for changed in (None, dict(fixture['report']['metadata_publication'], extra=1)):
            bad = copy.deepcopy(fixture); bad['report']['metadata_publication'] = changed
            with self.assertRaises(probe.SourceCostError): probe.validate_parent_worker_report(**bad)

    def test_metadata_publisher_passes_original_deadline_direct_stop_without_monitor_recursion(self):
        from assets import development_sampling_shared_metadata_v5 as shared
        clock, monitor, backend = self.case()
        stop = lambda: False; monitor.stop_reader = stop
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(shared, 'publish_json_metadata',
            return_value={'status':'SYNTHETIC_PUBLISHED'}) as publish:
            probe.publish_json_new(Path(directory)/'worker_report.json', {'fixture_only': True}, monitor)
        self.assertEqual(publish.call_args.kwargs['deadline'], monitor.started+900)
        self.assertIs(publish.call_args.kwargs['owned_stop_reader'], stop)
        self.assertIs(publish.call_args.kwargs['clock'], monitor.clock)
        self.assertTrue(publish.call_args.kwargs['first_only'])

    def test_metadata_error_bridge_preserves_cause_receipts_and_cancellation_type(self):
        from assets import development_sampling_shared_metadata_v5 as shared
        clock, monitor, backend = self.case()
        failure=shared.SharedMetadataError('synthetic publication rejection')
        failure.metadata_publish_receipt={'status':'PUBLICATION_REJECTED'}
        failure.metadata_replace_receipt={'status':'LINK_REJECTED'}
        with mock.patch.object(shared,'publish_json_metadata',side_effect=failure), self.assertRaises(probe.SourceCostError) as caught:
            probe.publish_json_new('worker_report.json',{},monitor)
        self.assertIs(caught.exception.__cause__,failure)
        self.assertIs(caught.exception.metadata_publish_receipt,failure.metadata_publish_receipt)
        self.assertIs(caught.exception.metadata_replace_receipt,failure.metadata_replace_receipt)
        for kind in (KeyboardInterrupt,SystemExit):
            cancelled=kind(); cancelled.metadata_publish_receipt={'status':'PUBLICATION_INTERRUPTED'}
            with self.subTest(kind=kind), mock.patch.object(shared,'publish_json_metadata',side_effect=cancelled), self.assertRaises(kind) as caught:
                probe.publish_json_new('worker_report.json',{},monitor)
            self.assertIs(caught.exception,cancelled)

    def test_first_resource_publication_precedes_fresh_isolated_inference_loader(self):
        from assets import development_sampling_shared_metadata_v5 as shared
        names=('models','datasets','utils','models.transformer','models.flow_matching')
        saved={name:sys.modules[name] for name in names if name in sys.modules}
        for name in names: sys.modules.pop(name,None)
        try:
            with tempfile.TemporaryDirectory() as directory:
                base=Path(directory)
                for name in ('models','datasets','utils'):
                    (base/name).mkdir(); (base/name/'__init__.py').write_text('raise RuntimeError("INIT EXECUTED")',encoding='utf8')
                (base/'models/transformer.py').write_text('class UniDiffuser: pass\n',encoding='utf8')
                (base/'models/flow_matching.py').write_text('class FlowMatching: pass\n',encoding='utf8')
                shared.publish_json_metadata(base/'worker_resources.json',{'fixture_only':True},
                    deadline=2.,owned_stop_reader=lambda:False,clock=lambda:1.)
                self.assertFalse(any(name == package or name.startswith(package+'.')
                    for name in sys.modules for package in ('models','datasets','utils')))
                classes=probe.import_inference_modules(base)
                self.assertEqual([value.__name__ for value in classes],['UniDiffuser','FlowMatching'])
        finally:
            for name in names: sys.modules.pop(name,None)
            sys.modules.update(saved)

    def test_failure_metadata_diagnostic_does_not_replace_original_cancellation(self):
        failure = KeyboardInterrupt('synthetic cancellation')
        failure.metadata_publish_receipt = {'status':'PUBLICATION_INTERRUPTED'}
        with mock.patch.object(sys, 'stderr', SimpleNamespace(write=mock.Mock(side_effect=OSError('synthetic stderr')))):
            probe.emit_failed_metadata_io_fact(failure, 'resources')
        self.assertIn('synthetic stderr', failure.metadata_publish_receipt['diagnostic_stderr_failure'])
        self.assertEqual(str(failure), 'synthetic cancellation')

    def test_parent_artifact_source_material_and_physical_audit_join(self):
        fixture = self.parent_fixture()
        for key in ('source_producer','model_material_preparation','bank_audit','identity'):
            bad = copy.deepcopy(fixture); bad['report'][key] = {'different':True}
            with self.assertRaises(probe.SourceCostError):
                probe.validate_parent_worker_report(**bad)
        bad = copy.deepcopy(fixture); bad['artifact_bindings'] = []
        with self.assertRaises(probe.SourceCostError):
            probe.validate_parent_worker_report(**bad)

    def test_parent_unsupported_cleanup_science_and_training_reject(self):
        fixture = self.parent_fixture()
        for key,value in [('backend_cleanup_returned',False),('parent_cleanup_verified',True),
            ('model_calls',199),('synthetic_field_calls',200),('optimizer_updates',True),
            ('training_authorized',True),('new_generated_quality_evaluated',True),('full_sampling_completion_proven',True)]:
            bad = copy.deepcopy(fixture); bad['report'][key] = value
            with self.assertRaises(probe.SourceCostError):
                probe.validate_parent_worker_report(**bad)

    def test_factory_missing_stage_precedes_owner_material_import(self):
        monitor = probe.CostMonitor(started=time_value(), fixture_only=False)
        with mock.patch.object(probe, 'current_permission', side_effect=probe.SourceCostError('MISSING')), \
                mock.patch.object(probe, 'observe_owned_context') as owner, \
                mock.patch.object(probe, 'verify_model_material') as material, \
                self.assertRaises(probe.SourceCostError):
            probe.build_real_backend(None, {}, monitor, output=ROOT)
        owner.assert_not_called(); material.assert_not_called()

    def test_factory_fixture_before_stage(self):
        clock, monitor, backend = self.case()
        with mock.patch.object(probe, 'current_permission') as stage, self.assertRaises(probe.SourceCostError):
            probe.build_real_backend(None, {}, monitor, output=ROOT)
        stage.assert_not_called()

    def test_isolated_loader_does_not_execute_package_initializers(self):
        names = ('models', 'datasets', 'utils', 'models.transformer', 'models.flow_matching')
        saved = {name:sys.modules[name] for name in names if name in sys.modules}
        for name in names:
            sys.modules.pop(name, None)
        try:
            with tempfile.TemporaryDirectory() as directory:
                base = Path(directory)
                for name in ('models', 'datasets', 'utils'):
                    (base/name).mkdir(); (base/name/'__init__.py').write_text('raise RuntimeError("INIT EXECUTED")', encoding='utf8')
                (base/'models/transformer.py').write_text('class UniDiffuser: pass\n', encoding='utf8')
                (base/'models/flow_matching.py').write_text('class FlowMatching: pass\n', encoding='utf8')
                classes = probe.import_inference_modules(base)
                self.assertEqual([value.__name__ for value in classes], ['UniDiffuser', 'FlowMatching'])
                self.assertFalse(hasattr(sys.modules['datasets'], 'BeatDataset'))
        finally:
            for name in names:
                sys.modules.pop(name, None)
            sys.modules.update(saved)

    def test_isolated_loader_rejects_preimported_packages(self):
        with mock.patch.dict(sys.modules, {'models': object()}), self.assertRaises(probe.SourceCostError):
            probe.import_inference_modules(ROOT)

    def test_confined_paths_and_source_drift(self):
        for value in ('../escape', 'F:/escape', 'assets\\escape', '/escape'):
            with self.assertRaises(probe.SourceCostError):
                probe.confined(value)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'source.py'; path.write_text('a', encoding='utf8')
            binding = probe.file_binding(path, Path(directory))
            path.write_text('b', encoding='utf8')
            with self.assertRaises(probe.SourceCostError):
                probe.verify_file(binding, root=Path(directory))

    def test_exclusive_budgeted_publication(self):
        clock, monitor, backend = self.case()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'worker_report.json'
            probe.publish_json_new(path, dict(fixture_only=True), monitor)
            self.assertEqual(monitor.raw_export_bytes, path.stat().st_size)
            with self.assertRaises(probe.SourceCostError):
                probe.publish_json_new(path, dict(fixture_only=False), monitor)
            self.assertTrue(json.loads(path.read_text())['fixture_only'])

    def test_parent_publication_success_raw_then_proof_bound(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory); raw=base/'source_cost_capture.json'; proof=base/'source_cost.json'
            result=probe.publish_parent_evidence(raw,proof,{'fixture_only':True},root=base,
                final_check=lambda:None,previous_encoded_bytes=0)
            self.assertEqual(result['raw_capture'],probe.file_binding(raw,base))
            self.assertTrue(json.loads(proof.read_text())['fixture_only'])

    def test_parent_fsync_or_final_check_rejects_all_created_canonical(self):
        for fail_at in ('raw_fsync','proof_fsync','final_check'):
            with tempfile.TemporaryDirectory() as directory:
                base=Path(directory); raw=base/'source_cost_capture.json'; proof=base/'source_cost.json'
                calls=[]
                def fsync(fd):
                    calls.append(fd)
                    if len(calls)==(1 if fail_at=='raw_fsync' else 2) and fail_at!='final_check':
                        raise OSError('Synthetic fsync failure')
                def final_check():
                    if fail_at=='final_check':raise probe.SourceCostError('Synthetic expired stage')
                with self.assertRaises((OSError,probe.SourceCostError)):
                    probe.publish_parent_evidence(raw,proof,{'fixture_only':True},root=base,
                        final_check=final_check,previous_encoded_bytes=0,fsync=fsync)
                self.assertFalse(raw.exists());self.assertFalse(proof.exists())
                rejected=list(base.glob('*.rejected.*'))
                self.assertEqual(len(rejected),1 if fail_at=='raw_fsync' else 2)
                self.assertTrue(all('fixture_only' in value.read_text() for value in rejected))

    def test_existing_parent_proof_not_overwritten_or_renamed(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory);raw=base/'source_cost_capture.json';proof=base/'source_cost.json'
            proof.write_text('previous evidence',encoding='utf8')
            with self.assertRaises(probe.SourceCostError):
                probe.publish_parent_evidence(raw,proof,{'fixture_only':True},root=base,
                    final_check=lambda:None,previous_encoded_bytes=0)
            self.assertEqual(proof.read_text(),'previous evidence');self.assertFalse(raw.exists())
            self.assertFalse(list(base.glob('*.rejected.*')))

    def test_parent_replaced_canonical_not_moved_by_failure_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory);raw=base/'source_cost_capture.json';proof=base/'source_cost.json'
            replacement=base/'replacement.json';replacement.write_text('foreign evidence',encoding='utf8')
            def final_check():
                os.replace(replacement,raw)
                raise probe.SourceCostError('Synthetic replacement and failed final check')
            with self.assertRaises(probe.SourceCostError):
                probe.publish_parent_evidence(raw,proof,{'fixture_only':True},root=base,
                    final_check=final_check,previous_encoded_bytes=0)
            self.assertEqual(raw.read_text(),'foreign evidence');self.assertFalse(proof.exists())
            self.assertEqual(len(list(base.glob('*.rejected.*'))),1)

    def test_transient_native_cuda_peak_over_current_still_rejects(self):
        cuda=SimpleNamespace(memory_allocated=lambda device:128,memory_reserved=lambda device:256,
            max_memory_allocated=lambda device:(2 << 30)+1,max_memory_reserved=lambda device:(2 << 30)+4096)
        values=probe.observe_cuda_resources(SimpleNamespace(cuda=cuda),'synthetic',1024)
        self.assertEqual(values['cuda_allocated_bytes'],(2 << 30)+1)
        clock,monitor,backend=self.case();monitor.resource_reader=lambda:values
        with self.assertRaises(probe.SourceCostError):monitor.check()

    def durable_fixture(self, base):
        output=base/'owned';output.mkdir()
        sources=[]
        for name in ('assets/probe_development_sampling_owned_stop_v4.py',
            'assets/development_condition_bank_supervisor_v1.py','utils/rollout_process_supervisor.py',
            'assets/development_sampling_shared_metadata_v5.py'):
            path=base/name;path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text('synthetic source only',encoding='utf8');sources.append(probe.file_binding(path,base))
        members=[]
        for name in ('worker_stdout.log','worker_stderr.log','worker_report.json','worker_resources.json'):
            path=output/name;path.write_text('synthetic metadata only',encoding='utf8')
            members.append(probe.file_binding(path,base))
        capture=dict(source_unchanged=True,fixture_only=False,cpu_only=False,supervision_error=None,
            launch_count=1,automatic_retries=0,budget_extension=False,source_bindings=sources,
            raw_log_bindings=members[:2],worker_artifact_bindings=members[2:])
        (output/'owned_capture.json').write_text(probe.canonical(capture),encoding='utf8')
        return capture,output

    def test_durable_owned_capture_exact_returned_and_current_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory);capture,output=self.durable_fixture(base)
            bound=probe.validate_durable_owned_capture(capture,output,root=base)
            self.assertEqual(len(bound),9)
            bad=copy.deepcopy(capture);bad['fixture_only']=True
            with self.assertRaises(probe.SourceCostError):
                probe.validate_durable_owned_capture(bad,output,root=base)
            (base/capture['source_bindings'][0]['path']).write_text('mutated',encoding='utf8')
            with self.assertRaises(probe.SourceCostError):
                probe.validate_durable_owned_capture(capture,output,root=base)

    def test_durable_owned_capture_worker_member_mutation_or_pending_extras_reject(self):
        for kind in ('mutation','pending'):
            with tempfile.TemporaryDirectory() as directory:
                base=Path(directory);capture,output=self.durable_fixture(base)
                if kind=='mutation':
                    (output/'worker_resources.json').write_text('changed resources',encoding='utf8')
                else:
                    extra=output/'worker_report.json.pending';extra.write_text('pending',encoding='utf8')
                    capture['worker_artifact_bindings'].append(probe.file_binding(extra,base))
                    (output/'owned_capture.json').write_text(probe.canonical(capture),encoding='utf8')
                with self.assertRaises(probe.SourceCostError):
                    probe.validate_durable_owned_capture(capture,output,root=base)

    def test_default_and_real_missing_stage_no_runtime_import(self):
        code = ("import json,sys; from assets import probe_development_sampling_source_cost_v4 as p; "
            "p.main([]); print(json.dumps({k:k in sys.modules for k in ('numpy','torch','psutil','models','datasets','trainers')}))")
        result = subprocess.run([sys.executable, '-B', '-c', code], cwd=ROOT, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = result.stdout.splitlines(); report = json.loads(rows[0]); imports = json.loads(rows[1])
        self.assertFalse(any(imports.values())); self.assertFalse(report['output_written'])
        code = ("import json,sys; from assets import probe_development_sampling_source_cost_v4 as p; "
            "\ntry: p.produce_source_cost()\nexcept p.SourceCostError: pass\nelse: raise AssertionError('ADMITTED')\n"
            "print(json.dumps({k:k in sys.modules for k in ('numpy','torch','psutil','models','datasets','trainers')}))")
        result = subprocess.run([sys.executable, '-B', '-c', code], cwd=ROOT, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(any(json.loads(result.stdout).values()))


def time_value():
    import time
    return time.monotonic()


if __name__ == '__main__':
    unittest.main(verbosity=2)
