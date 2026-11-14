"""E183 one owned raw-QPC cold RK4/50 cost probe; default is metadata only.

The independent loader does not call a legacy runner or its constructor. Its
front door is the current staged target/stop review, followed by a live owned
worker, current model-material hashes and device/software identity. This file
has not loaded a checkpoint or executed CUDA during CPU preparation.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from types import ModuleType, SimpleNamespace
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from assets import development_sampling_qpc_contract_v1 as qpc
SCHEMA = 'development_sampling_source_cost_worker_v2'
PRODUCER = 'assets/probe_development_sampling_source_cost_v7.py'
PROOF_ROOT = 'logs/e183_final_outcome_admission_20261011/current_gpu_proofs'
OWNED_OUT = PROOF_ROOT + '/source_cost_owned_v1'
CAPS = dict(wall_seconds=900, field_calls=200, cuda_allocated_bytes=2 << 30,
    host_rss_bytes=8 << 30, raw_export_bytes=32 << 20)
SHAPE = (4, 34, 192)
CLIPS = ['1_wayne_0_114_114', '2_scott_0_104_104', '3_solomon_0_81_81', '4_lawrence_0_87_87']
ENCODER = '47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5'
SEED = 144123
MODEL_SOURCE_NAMES = ('models/__init__.py', 'models/transformer.py', 'models/flow_matching.py',
    'datasets/__init__.py', 'datasets/rotation_converter.py', 'utils/__init__.py',
    'utils/motion_metrics.py', 'utils/rotation_repair.py', 'utils/prefix_conditioning.py')
SPEC = dict(solver='rk4', precision='float32', batch_size=4, clips=CLIPS,
    window_index=0, source_local_window_index=10, source_start_frame15=100,
    seed=SEED, steps=50, shape=list(SHAPE), cold_first=True, prefix=None,
    gt_prefix=False, own_history=False, warmup_calls=0, expected_field_calls=200,
    optimizer_updates=0, training_authorized=False, sealed_holdout_read=False,
    postprocessing=False, automatic_retries=0, budget_extension=False)
REAL_BACKEND_IMPLEMENTED = True
REAL_GPU_EXECUTION_PERFORMED = False
TIMING_SCOPE = ('Synchronized cold sampler using precomputed Mel/HuBERT; includes first-call '
    'kernels and forward-observer overhead. Material hashes, loading, preparation, seeding, '
    'D2H, model state checks, final report publication and cleanup are outside sampling time and inside '
    'the one inclusive owned job budget. CUDA maxima include the whole fresh owned job, '
    'including loading, and are never reset. Forward-observer telemetry and same-file I/O waits '
    'during sampling are included in sampling time. The interval is the two raw QPC endpoint '
    'observations and includes endpoint guard/telemetry work between them. '
    'One cold window is not full-chain efficiency.')


class SourceCostError(RuntimeError):
    pass


def require(ok, message):
    if not ok:
        raise SourceCostError(message)


def canonical(value):
    try:
        return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    except (TypeError, ValueError) as error:
        raise SourceCostError('Finite JSON metadata required') from error


def same(left, right):
    return canonical(left) == canonical(right)


def strict_loads(raw):
    require(type(raw) is str and len(raw.encode('utf8')) <= 1 << 20, 'Bounded JSON text')
    def pairs(rows):
        result = {}
        for key, value in rows:
            require(key not in result, 'Duplicate JSON key')
            result[key] = value
        return result
    try:
        result = json.loads(raw, object_pairs_hook=pairs,
            parse_constant=lambda value: (_ for _ in ()).throw(SourceCostError('Nonfinite JSON number')))
        canonical(result); return result
    except (TypeError, ValueError, RecursionError) as error:
        raise SourceCostError('Strict finite JSON required') from error


def finite(value, *, minimum=0, maximum=None):
    require(type(value) in (int, float) and math.isfinite(value) and value >= minimum
        and (maximum is None or value <= maximum), 'Typed finite numeric bound')
    return value


def integer(value, *, minimum=0, maximum=None):
    require(type(value) is int and value >= minimum and (maximum is None or value <= maximum),
        'Typed integer bound')
    return value


def confined(rel, root=ROOT):
    require(type(rel) is str and rel and '\\' not in rel and ':' not in rel,
        'Relative POSIX path required')
    part = Path(rel); base = Path(root).resolve(); path = base / part
    require(not part.is_absolute() and '..' not in part.parts and part.as_posix() == rel
        and path.resolve().is_relative_to(base)
        and not any(p.is_symlink() for p in [path, *path.parents]), 'Confined regular path')
    return path


def file_binding(path, root=ROOT, check=lambda: None):
    path = Path(path); check()
    require(path.is_file() and not path.is_symlink(), 'Regular material/source file required')
    before = path.stat(); result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            check(); result.update(block)
    after = path.stat(); check()
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
        'Material/source changed while hashing')
    return dict(path=path.relative_to(Path(root)).as_posix(), bytes=after.st_size, sha256=result.hexdigest())


def verify_file(binding, *, root=ROOT, check=lambda: None):
    require(type(binding) is dict and set(binding) == {'path', 'bytes', 'sha256'}, 'Exact binding')
    integer(binding['bytes'], minimum=0)
    require(type(binding['sha256']) is str and re.fullmatch('[0-9a-f]{64}', binding['sha256']), 'SHA identity')
    require(same(file_binding(confined(binding['path'], root), root, check), binding),
        'Current material/source identity differs: ' + binding['path'])


def current_permission(request=None, *, root=ROOT, guard=None):
    """Call the concrete staged verifier; never accept a caller callback/capability."""
    if str(Path(root)) not in sys.path:
        sys.path.insert(0, str(Path(root)))
    from assets import development_sampling_preprobe_v7 as staged
    result = staged.verify_preprobe(request, root=Path(root),guard=guard)
    require(type(result) is dict and result.get('status') == 'LIMITED_COLD200_PERMISSION'
        and result.get('fixture_only') is False and result.get('execution_ready') is False
        and result.get('preprobe_metadata_passed') is True
        and result.get('cold_probe_field_calls') == 200 and type(result.get('cold_probe_field_calls')) is int,
        'Current reviewed target/owned-stop evidence required before cold200 worker')
    return result


def validate_owned_context(environment, *, output, owner_observation, worker_observation,
                           ancestors, now_sample, now_epoch, owner_exe, worker_exe):
    """Pure new-schema ownership checks shared by target, cost and supervisor."""
    from assets import probe_development_sampling_owned_stop_v7 as owned
    return owned.validate_worker_context(environment, output=output, caps=CAPS,
        owner_observation=owner_observation, worker_observation=worker_observation,
        ancestors=ancestors, now_sample=now_sample, now_epoch=now_epoch,
        owner_exe=owner_exe, worker_exe=worker_exe)


def observe_owned_context(output, *, sample_reader=None):
    """No process library is imported until current_permission has succeeded."""
    from assets import probe_development_sampling_owned_stop_v7 as owned
    return owned.observe_worker_context(output, CAPS, sample_reader=sample_reader)


def stop_requested(path, owner):
    from assets import probe_development_sampling_owned_stop_v7 as owned
    return owned.read_owned_stop(path, owner['clock_descriptor'])


class CostMonitor:
    """Every entered actual model forward shares the original owner deadline."""
    def __init__(self, *, descriptor, sample_reader, stop_reader=lambda: False,
                 resource_reader=None, telemetry=None, fixture_only=False):
        qpc.validate_descriptor(descriptor)
        require(descriptor['wall_seconds'] == CAPS['wall_seconds'], 'Original fixed cost wall cap')
        require(type(fixture_only) is bool and callable(sample_reader) and callable(stop_reader),
            'Typed provenance and raw clock/STOP callbacks')
        self.stop_reader = stop_reader; self.sample_reader = sample_reader
        self.guard = qpc.clock_module().Guard(descriptor, sample_reader=sample_reader,
            owned_stop_reader=lambda: self.stop_reader())
        self.resource_reader = resource_reader; self.telemetry = telemetry
        self.fixture_only = fixture_only; self.field_calls = 0; self.indices = []
        self.forward_facts = []; self.sampling_facts = {}
        self.raw_export_bytes = 0; self.peaks = dict(cuda_allocated_bytes=0, cuda_reserved_bytes=0, host_rss_bytes=0)
        self.check('monitor_started')

    @property
    def descriptor(self):
        return self.guard.descriptor

    def native_endpoint(self, label):
        self.check(label+':before')
        sample = self.sample_reader()
        qpc.require_domain(self.descriptor, sample)
        native = getattr(getattr(self.sample_reader, '__self__', self.sample_reader), 'last_receipt', None)
        require(type(native) is dict, 'Native API endpoint receipt required, including fixture facts')
        native = strict_loads(canonical(native))
        self.sampling_facts[label] = dict(sample=copy.deepcopy(sample), receipt=copy.deepcopy(native))
        self.check(label+':after')
        return sample, native

    def remaining_seconds(self, label='timeout_request'):
        now = self.guard.check(label)
        return (self.descriptor['owner_deadline_tick']-now)/self.descriptor['frequency_hz']

    def action(self, label, operation):
        try: return self.guard.guarded_action(label, operation)
        except BaseException as failure:
            self.failure_facts(failure)
            raise

    def failure_facts(self, error):
        error.cost_monitor_receipt = dict(clock_descriptor=self.descriptor,
            entered_field_calls=self.field_calls, field_call_indices=list(self.indices),
            forward_facts=copy.deepcopy(self.forward_facts), sampling_facts=copy.deepcopy(self.sampling_facts),
            guard_events=copy.deepcopy(self.guard.events))

    def check(self, stage='check'):
        try: return self._check(stage)
        except BaseException as failure:
            self.failure_facts(failure)
            raise

    def _check(self, stage):
        self.guard.check(stage+':before')
        integer(self.field_calls, maximum=200); integer(self.raw_export_bytes, maximum=CAPS['raw_export_bytes'])
        if self.resource_reader is not None:
            values = self.guard.guarded_action('resource_read',self.resource_reader)
            require(type(values) is dict and set(values) == set(self.peaks), 'Exact resource telemetry')
            for key, value in values.items():
                integer(value); self.peaks[key] = max(self.peaks[key], value)
            require(values['cuda_reserved_bytes'] >= values['cuda_allocated_bytes'], 'CUDA reserved below allocated')
            require(values['cuda_allocated_bytes'] <= CAPS['cuda_allocated_bytes']
                and values['host_rss_bytes'] <= CAPS['host_rss_bytes'], 'Owned CPU/CUDA resource cap')
        if self.telemetry is not None:
            self.guard.guarded_action('resource_metadata_publish',lambda:self.telemetry(self))
        self.guard.check(stage+':after')

    def before_forward(self, *unused):
        self.check('before_actual_forward')
        require(self.field_calls < 200, 'Next actual model forward exceeds 200 cap')
        self.field_calls += 1; self.indices.append(self.field_calls)
        fact = dict(field_call_index=self.field_calls, status='ACTUAL_FORWARD_PREHOOK_ENTERED')
        self.forward_facts.append(fact)
        self.check('actual_forward_entered')
        fact['status'] = 'ACTUAL_FORWARD_PREHOOK_RETURNED'

    def reserve_export(self, encoded_bytes):
        integer(encoded_bytes); self.raw_export_bytes += encoded_bytes
        self.check('encoded_export_reserved')


def run_cold200(backend, monitor):
    """One cold window; backend owns actual hook counts, no archived replay/GT."""
    try:
        require(type(getattr(backend, 'fixture_only', None)) is bool
            and backend.fixture_only is monitor.fixture_only, 'Explicit backend/monitor provenance')
        monitor.check('model_identity_before'); monitor.action('assert_readonly_before', backend.assert_readonly)
        before = monitor.action('state_hash_before', backend.state_hash)
        require(before == ENCODER, 'Expected complete historical encoder state before sampling')
        require(monitor.field_calls == 0, 'Cold cost has zero prior calls/warmups')
        prepared = monitor.action('prepare_current_condition', lambda: backend.prepare(0, None))
        monitor.action('fixed_seed', lambda: backend.seed(SEED))
        monitor.action('synchronize_before_sample', backend.synchronize); monitor.check('prepared')
        started, start_native = monitor.native_endpoint('sampling_start')
        prediction = monitor.action('cold_sample', lambda: backend.sample(50, prepared))
        monitor.action('synchronize_after_sample', backend.synchronize)
        ended, end_native = monitor.native_endpoint('sampling_end')
        ticks = ended['tick']-started['tick']
        require(type(ticks) is int and ticks > 0, 'Positive raw synchronized sampling ticks')
        monitor.check('sample_returned')
        require(monitor.field_calls == 200 and monitor.indices == list(range(1, 201)),
            'Exactly 200 actually observed model forwards required')
        monitor.action('validate_output', lambda: backend.validate_output(prediction))
        monitor.action('assert_readonly_after', backend.assert_readonly)
        after = monitor.action('state_hash_after', backend.state_hash)
        require(before == after == ENCODER, 'No model parameter/buffer mutation allowed')
        monitor.check('identity_after')
        result = dict(solver='rk4', precision='float32', batch_size=4, clips=list(CLIPS),
            window_index=0, seed=SEED, steps=50, shape=list(SHAPE), cold_first=True,
            prefix=None, gt_prefix=False, own_history=False, warmup_calls=0,
            actual_field_calls=200, field_call_indices=list(monitor.indices), optimizer_updates=0,
            optimizer_present=False, gradients_present=False, model_training=False,
            sealed_holdout_read=False, postprocessing=False, finite_output=True,
            output_dtype='float32', output_shape=list(SHAPE), model_hash_before=before,
            model_hash_after=after, material_rechecked_by_worker=not backend.fixture_only,
            sampling_start_sample=copy.deepcopy(started), sampling_end_sample=copy.deepcopy(ended),
            sampling_ticks=ticks, sampling_seconds_display=ticks/monitor.descriptor['frequency_hz'],
            native_clock_receipts=[copy.deepcopy(start_native),copy.deepcopy(end_native)],
            cuda_allocated_peak_bytes=monitor.peaks['cuda_allocated_bytes'],
            cuda_reserved_peak_bytes=monitor.peaks['cuda_reserved_bytes'])
    except BaseException as failure:
        monitor.failure_facts(failure)
        try: backend.close()
        except BaseException as cleanup_failure: failure.backend_cleanup_failure = repr(cleanup_failure)
        raise
    else:
        close_entered = [False]
        def close():
            close_entered[0] = True
            return backend.close()
        try:
            monitor.action('backend_close', close)
        except BaseException as failure:
            # Cleanup still enters once if the original guard rejects before it.
            # The owner containment remains responsible for a hung CUDA close.
            if not close_entered[0]:
                try: backend.close()
                except BaseException as cleanup_failure: failure.backend_cleanup_failure = repr(cleanup_failure)
            monitor.failure_facts(failure)
            raise
    try:
        monitor.check('backend_cleanup_returned')
    except BaseException as failure:
        monitor.failure_facts(failure)
        raise
    return dict(schema=SCHEMA, status=('FIXTURE_COLD200_ONLY' if backend.fixture_only else
        'COLD200_WORKER_COMPLETE_REQUIRES_PARENT_CLEANUP'), fixture_only=backend.fixture_only,
        observations=result, backend_cleanup_returned=True, parent_cleanup_verified=False,
        model_calls=0 if backend.fixture_only else 200, synthetic_field_calls=200 if backend.fixture_only else 0,
        timing_scope=TIMING_SCOPE, training_authorized=False, optimizer_updates=0,
        new_generated_quality_evaluated=False, full_sampling_completion_proven=False)


def validate_observations(observations, *, descriptor, execution_stop_sample, fixture_only=False):
    """Parent checks every E177 source-cost scalar, never infers calls from steps."""
    expected = dict(solver='rk4', precision='float32', batch_size=4, clips=list(CLIPS),
        window_index=0, seed=SEED, steps=50, shape=list(SHAPE), cold_first=True,
        prefix=None, gt_prefix=False, own_history=False, warmup_calls=0,
        actual_field_calls=200, field_call_indices=list(range(1, 201)), optimizer_updates=0,
        optimizer_present=False, gradients_present=False, model_training=False,
        sealed_holdout_read=False, postprocessing=False, finite_output=True,
        output_dtype='float32', output_shape=list(SHAPE), model_hash_before=ENCODER,
        model_hash_after=ENCODER, material_rechecked_by_worker=not fixture_only)
    extra = ('sampling_start_sample','sampling_end_sample','sampling_ticks','sampling_seconds_display',
        'native_clock_receipts','cuda_allocated_peak_bytes','cuda_reserved_peak_bytes')
    require(type(observations) is dict and set(observations) == set(expected).union(extra), 'Exact cost observations')
    require(same({key:observations[key] for key in expected}, expected), 'Fixed current source/cold/readonly/actual200 contract')
    start = qpc.require_domain(descriptor, observations['sampling_start_sample'])
    end = qpc.require_domain(descriptor, observations['sampling_end_sample'])
    stop = qpc.require_domain(descriptor, execution_stop_sample)
    ticks = integer(observations['sampling_ticks'], minimum=1)
    require(start < end <= stop and ticks == end-start, 'Original raw sampling endpoint/parent stop join')
    display = finite(observations['sampling_seconds_display'], minimum=0)
    require(type(display) is float and display == ticks/descriptor['frequency_hz'], 'Seconds display derives only from raw ticks')
    from assets import development_sampling_admission_v7 as admission
    require(type(observations['native_clock_receipts']) is list and len(observations['native_clock_receipts']) == 2,
        'Exactly two native sampling endpoint facts')
    admission.native_receipts_shape(observations['native_clock_receipts'], descriptor,
        required_samples=[observations['sampling_start_sample'],observations['sampling_end_sample']])
    allocated = integer(observations['cuda_allocated_peak_bytes'], minimum=0 if fixture_only else 1,
        maximum=CAPS['cuda_allocated_bytes'])
    integer(observations['cuda_reserved_peak_bytes'], minimum=allocated)
    return observations


def validate_parent_worker_report(report, receipt, permission, *, report_binding,
                                 artifact_bindings, source_before, expected_bank_audit):
    require(type(artifact_bindings) is list and report_binding in artifact_bindings,
        'Worker report exact owned supervisor artifact binding')
    require(type(report) is dict and report.get('status') == 'COLD200_WORKER_COMPLETE_REQUIRES_PARENT_CLEANUP'
        and report.get('fixture_only') is False and report.get('nonce') == receipt['nonce']
        and dict(pid=report.get('worker_pid'), create_time=report.get('worker_create_time')) in receipt['owned_identities']
        and same(dict(pid=report.get('worker_pid'), create_time=report.get('worker_create_time')), receipt['worker'])
        and type(report.get('worker_pid')) is int and type(report.get('worker_create_time')) in (int, float)
        and report.get('owner_pid') == receipt['owner']['pid'] and type(report.get('owner_pid')) is int,
        'Actual worker PID/birth/nonce/owner parent join')
    require(report.get('backend_cleanup_returned') is True and report.get('parent_cleanup_verified') is False
        and type(report.get('model_calls')) is int and report['model_calls'] == 200
        and type(report.get('synthetic_field_calls')) is int and report['synthetic_field_calls'] == 0
        and report.get('training_authorized') is False and report.get('optimizer_updates') == 0
        and type(report.get('optimizer_updates')) is int
        and report.get('new_generated_quality_evaluated') is False and report.get('full_sampling_completion_proven') is False,
        'Cold worker success has no parent-cleanup/science/training promotion')
    require(same(report.get('identity'), permission['identity'])
        and same(report.get('source_producer'), source_before)
        and same(report.get('model_material_preparation'), permission['material'])
        and same(report.get('bank_audit'), expected_bank_audit), 'Worker target/material/source/physical input audit joins')
    require(same(report.get('clock_descriptor'),receipt['clock_descriptor']), 'Report and parent original QPC descriptor')
    validate_observations(report['observations'], descriptor=receipt['clock_descriptor'],
        execution_stop_sample=receipt['execution_stop_sample'])
    validate_metadata_publication_summary(report.get('metadata_publication'))
    return report


def metadata_publication_summary():
    return dict(schema='development_sampling_metadata_publication_summary_v1',
        scope='RESOURCE_PUBLICATIONS_BEFORE_REPORT_EXPORT_RESERVE', successful_publications=0,
        total_io_attempts=0, same_io_retries=0, maximum_attempts_observed=0,
        requested_wait_seconds=0., automatic_task_retries=0, budget_extension=False)


def validate_metadata_publication_summary(value):
    expected = set(metadata_publication_summary())
    require(type(value) is dict and set(value) == expected, 'Exact bounded publication summary')
    require(value['schema'] == 'development_sampling_metadata_publication_summary_v1'
        and value['scope'] == 'RESOURCE_PUBLICATIONS_BEFORE_REPORT_EXPORT_RESERVE'
        and type(value['automatic_task_retries']) is int and value['automatic_task_retries'] == 0
        and value['budget_extension'] is False, 'Metadata summary cannot renew or retry model task')
    count = integer(value['successful_publications'], minimum=1)
    attempts = integer(value['total_io_attempts'], minimum=count, maximum=5*count)
    integer(value['same_io_retries'], minimum=0, maximum=4*count)
    require(value['same_io_retries'] == attempts-count, 'Same I/O retry count joins successful attempts')
    integer(value['maximum_attempts_observed'], minimum=1, maximum=5)
    finite(value['requested_wait_seconds'], minimum=0, maximum=.075*count+.000001)
    return value


def validate_durable_owned_capture(capture, output, *, root=ROOT, check=lambda:None):
    """Bind actual native supervision and every raw member before parent use."""
    output = Path(output)
    capture_path = output / 'owned_capture.json'
    check()
    require(capture_path.is_file() and not capture_path.is_symlink()
        and 0 < capture_path.stat().st_size <= 1 << 20, 'Bounded durable owned capture required')
    original = file_binding(capture_path, root,check)
    durable = strict_loads(capture_path.read_text(encoding='utf8'))
    check()
    require(same(capture, durable) and capture.get('source_unchanged') is True
        and capture.get('fixture_only') is False and capture.get('cpu_only') is False
        and capture.get('supervision_error') is None and capture.get('launch_count') == 1
        and type(capture.get('launch_count')) is int and capture.get('automatic_retries') == 0
        and type(capture.get('automatic_retries')) is int and capture.get('budget_extension') is False,
        'Returned/durable real native capture identity, unchanged sources and one-shot execution')
    sources = capture.get('source_bindings')
    require(type(sources) is list and len(sources) == 6, 'Exact owned supervisor/source helper set')
    expected_sources = {'assets/probe_development_sampling_owned_stop_v7.py',
        'assets/development_condition_bank_supervisor_v1.py', 'utils/rollout_process_supervisor.py',
        'assets/development_sampling_shared_metadata_v6.py', 'assets/development_sampling_owned_clock_v1.py',
        'assets/development_sampling_qpc_contract_v1.py'}
    require({row.get('path') for row in sources} == expected_sources, 'Closed native supervision source whitelist')
    members = []
    for key in ('raw_log_bindings', 'worker_artifact_bindings'):
        require(type(capture.get(key)) is list and capture[key], 'Durable raw capture member bindings')
        members.extend(capture[key])
    require(len({row.get('path') for row in members}) == len(members), 'Unique durable capture members')
    require(all(confined(row['path'], root).parent.resolve() == output.resolve() for row in members),
        'Every native raw member is a fixed owned direct child')
    expected_members = {'worker_stdout.log', 'worker_stderr.log', 'worker_report.json', 'worker_resources.json'}
    require({Path(row['path']).name for row in members} == expected_members,
        'Successful cost has logs, one worker report and final resources; pending/extras reject')
    bound = [original, *sources, *members]
    for row in bound:
        verify_file(row, root=root,check=check)
    require(same(strict_loads(capture_path.read_text(encoding='utf8')), durable),
        'Durable native capture changed during membership/source hashing')
    for row in bound:
        verify_file(row, root=root,check=check)
    check()
    return bound


def nested_tensor_hash(value, torch, *, check=lambda:None):
    """Copy the historical encoder byte convention, without importing old runner."""
    digest = hashlib.sha256()
    receipt = dict(schema='development_sampling_tensor_hash_operations_v1',visited_nodes=0,
        stages=['detach','cpu','contiguous','numpy','bytes','sha256_update'],
        state_codes={'0':'NOT_ENTERED','1':'ENTERED','2':'RETURNED','3':'POSTCHECK_RETURNED'},tensor_states=[])
    def tensor_operation(states, index, operation):
        check(); states[index+1] = 1
        result = operation(); states[index+1] = 2
        check(); states[index+1] = 3
        return result
    def visit(item):
        check(); receipt['visited_nodes'] += 1
        if isinstance(item, torch.Tensor):
            digest.update(str((str(item.dtype), tuple(item.shape))).encode())
            states = [receipt['visited_nodes'],0,0,0,0,0,0]; receipt['tensor_states'].append(states)
            detached = tensor_operation(states,0,item.detach)
            cpu = tensor_operation(states,1,detached.cpu)
            contiguous = tensor_operation(states,2,cpu.contiguous)
            array = tensor_operation(states,3,contiguous.numpy)
            raw = tensor_operation(states,4,array.tobytes)
            tensor_operation(states,5,lambda:digest.update(raw))
        elif isinstance(item, dict):
            digest.update(b'dict')
            for key in sorted(item, key=lambda k: (type(k).__name__, str(k))):
                visit(key); visit(item[key])
        elif isinstance(item, (tuple, list)):
            digest.update(type(item).__name__.encode())
            for child in item:
                visit(child)
        else:
            digest.update(repr((type(item).__name__, item)).encode())
        check()
    try: visit(value)
    except BaseException as failure:
        failure.tensor_hash_receipt = receipt
        raise
    return digest.hexdigest()


def verify_model_material(material, *, root=ROOT, check=lambda: None):
    require(type(material) is dict and material.get('schema') == 'development_sampling_model_material_preparation_v1'
        and material.get('fixture_only') is False
        and material.get('expected_encoder_sha256') == ENCODER
        and material.get('checkpoint_bytes_current_verified') is False
        and material.get('encoder_current_verified') is False and material.get('model_imported') is False
        and material.get('requires_worker_material_recheck') is True, 'Reviewed preparation metadata is not current weights')
    source_hashes = material['model_source_hashes']
    require(type(source_hashes) is dict and set(source_hashes) == set(MODEL_SOURCE_NAMES), 'Exact model source whitelist')
    for rel, sha in source_hashes.items():
        require(type(sha) is str and re.fullmatch('[0-9a-f]{64}', sha), 'Model source SHA')
        require(file_binding(confined(rel, root), root, check)['sha256'] == sha, 'Current model source changed')
    for name in ('config', 'checkpoint'):
        verify_file(material[name], root=root, check=check)


def observe_cuda_resources(torch, device, host_rss_bytes):
    """Allocator high-water marks include transient forwards and loading; no reset."""
    current_allocated = integer(int(torch.cuda.memory_allocated(device)))
    current_reserved = integer(int(torch.cuda.memory_reserved(device)))
    maximum_allocated = integer(int(torch.cuda.max_memory_allocated(device)))
    maximum_reserved = integer(int(torch.cuda.max_memory_reserved(device)))
    require(current_allocated <= maximum_allocated and current_reserved <= maximum_reserved
        and current_reserved >= current_allocated, 'Current CUDA telemetry joins native high-water marks')
    return dict(cuda_allocated_bytes=maximum_allocated, cuda_reserved_bytes=maximum_reserved,
        host_rss_bytes=integer(host_rss_bytes))


def import_inference_modules(root):
    """Fresh owned-process package shells avoid unrelated data/trainer initializers.

    Only the six hash-bound inference modules are imported. No old module or
    global is modified; these new package objects live only in this worker.
    """
    require(not any(name == package or name.startswith(package + '.')
        for name in sys.modules for package in ('models', 'datasets', 'utils')),
        'Inference packages must be fresh before isolated loader import')
    for name in ('models', 'datasets', 'utils'):
        package = ModuleType(name); package.__path__ = [str(Path(root) / name)]
        package.__package__ = name; sys.modules[name] = package
    model = importlib.import_module('models.transformer').UniDiffuser
    sampler = importlib.import_module('models.flow_matching').FlowMatching
    require(not any(name == 'trainers' or name.startswith('trainers.') for name in sys.modules),
        'No trainer imported by independent inference loader')
    return model, sampler


class TorchColdBackend:
    fixture_only = False

    def initialize(self, permission, bank, monitor, *, root=ROOT):
        """Called only by build_real_backend after real stage and live-owner gates."""
        self.monitor = monitor; self.root = Path(root)
        np = monitor.action('numpy_import', lambda: importlib.import_module('numpy'))
        self.device = None; self.closed = False; self.hook = None
        def validate_bank():
            for key, shape, dtype in (('mel', (4, 16, 34, 128), np.float32),
                ('hubert', (4, 16, 34, 1024), np.float32), ('speaker', (4, 16, 1), np.int32),
                ('aa_mean', (141,), np.float32), ('aa_std', (141,), np.float32)):
                monitor.guard.check('bank_array_validation:'+key)
                value = bank[key]
                require(type(value) is np.ndarray and value.shape == shape and value.dtype == dtype
                    and np.isfinite(value).all(), 'Current source-bound bank dimensions: ' + key)
                monitor.guard.check('bank_array_validation_returned:'+key)
            require(np.array_equal(bank['speaker'][:, 0, 0], np.arange(4, dtype=np.int32)), 'Four source speaker identities')
        monitor.action('validate_material_bank_arrays',validate_bank)
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        from assets import probe_development_sampling_target_v7 as target
        expected = permission['identity']
        require('torch' not in sys.modules, 'Fresh CUDA runtime before physical UUID selection')
        import subprocess
        monitor.check('physical_target_query_before')
        query = subprocess.run(['nvidia-smi', '-i', expected['gpu_uuid'],
            '--query-gpu=index,uuid,name,driver_version', '--format=csv,noheader,nounits'],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            timeout=max(.001, min(10., monitor.remaining_seconds('nvidia_timeout_request'))), shell=False)
        monitor.check('physical_target_query_returned')
        require(len(query.stderr.encode('utf8')) <= 16384, 'Bounded NVIDIA query stderr')
        first = query.stdout.split(',')[0].strip()
        require(re.fullmatch(r'\d{1,2}', first) is not None, 'Physical NVIDIA index')
        chosen = target.parse_nvidia_rows(query.stdout, int(first))
        require(chosen['uuid'] == expected['gpu_uuid'] and chosen['name'] == expected['gpu_name'],
            'Current NVIDIA physical UUID/name differs from reviewed target')
        os.environ['CUDA_VISIBLE_DEVICES'] = chosen['uuid']; os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        monitor.check('physical_target_query_after')
        torch = monitor.action('torch_import', lambda: importlib.import_module('torch'))
        self.torch = torch; self.device = monitor.action('cuda_device_construct',lambda:torch.device('cuda',0))
        available = monitor.action('cuda_availability',torch.cuda.is_available)
        count = monitor.action('cuda_device_count',torch.cuda.device_count)
        require(expected['device_index'] == 0 and available and count == 1,
            'Exactly one reviewed physical CUDA device')
        monitor.action('cuda_set_device',lambda:torch.cuda.set_device(self.device))
        name = monitor.action('cuda_device_name',lambda:torch.cuda.get_device_name(0))
        require(name == expected['gpu_name'], 'CUDA name joins reviewed NVIDIA device')
        monitor.action('deterministic_algorithms',lambda:torch.use_deterministic_algorithms(True))
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True; torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        monitor.action('default_float32_dtype',lambda:torch.set_default_dtype(torch.float32))
        monitor.action('torch_thread_count',lambda:torch.set_num_threads(4))
        monitor.action('torch_grad_disabled',lambda:torch.set_grad_enabled(False))
        monitor.check('current_qpc_host_boot')
        host, boot = monitor.descriptor['host_id'], monitor.descriptor['boot_id']
        cudnn = monitor.action('cudnn_version',torch.backends.cudnn.version)
        deterministic = monitor.action('deterministic_flag_read',torch.are_deterministic_algorithms_enabled)
        grad_enabled = monitor.action('grad_flag_read',torch.is_grad_enabled)
        software = dict(python='.'.join(map(str, sys.version_info[:3])), torch=str(torch.__version__),
            cuda=str(torch.version.cuda), cudnn=str(cudnn), driver=chosen['driver'])
        flags = dict(deterministic_algorithms=deterministic,
            cudnn_deterministic=torch.backends.cudnn.deterministic, cudnn_benchmark=torch.backends.cudnn.benchmark,
            allow_tf32=torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32,
            training=False, grad_enabled=grad_enabled)
        require(host == expected['host_id'] and boot == expected['boot_id']
            and same(software, expected['software']) and same(flags, expected['deterministic_flags']),
            'Current host/boot/software/deterministic flags differ from reviewed target')
        properties = monitor.action('cuda_device_properties',lambda:torch.cuda.get_device_properties(self.device))
        monitor.action('cuda_memory_fraction',lambda:torch.cuda.set_per_process_memory_fraction(
            min(1., CAPS['cuda_allocated_bytes']/properties.total_memory),self.device))
        psutil = monitor.action('process_module_import',lambda:importlib.import_module('psutil'))
        process = monitor.action('worker_process_observation',lambda:psutil.Process(os.getpid()))
        monitor.resource_reader = lambda: observe_cuda_resources(torch, self.device, int(process.memory_info().rss))
        monitor.check('cuda_target_verified')
        UniDiffuser, FlowMatching = monitor.action('inference_source_import', lambda: import_inference_modules(root))
        config = monitor.action('config_material_read', lambda: json.loads(
            confined(permission['material']['config']['path'], root).read_text(encoding='utf8')))
        opt = SimpleNamespace(**config)
        opt.mode, opt.is_train, opt.device = 'test', False, self.device
        opt.resume, opt.reset_lr, opt.new_cache, opt.rebuild_motion_cache = False, False, False, False
        opt.fm_solver, opt.fm_sample_steps = 'rk4', 50
        opt.fm_transition_blend, opt.fm_rotation_speed_limit_deg, opt.fm_rotation_smoothing_strength = 0, 0., 0.
        opt.visualize_unify_x0_step, opt.mean_pose_path, opt.batch_size = 0, None, 4
        self.opt = opt
        self.model = monitor.action('encoder_construct', lambda: UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
            aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim, num_frames=opt.n_poses,
            num_layers=opt.num_layers, latent_dim=opt.latent_dim, no_clip=opt.no_clip, no_eff=opt.no_eff, pe_type=opt.PE))
        monitor.check('encoder_constructed')
        checkpoint = confined(permission['material']['checkpoint']['path'], root)
        state = monitor.action('checkpoint_material_read', lambda: torch.load(str(checkpoint),
            map_location='cpu', mmap=True, weights_only=True))
        self.initialize_encoder_state(state); del state
        self.diffusion = monitor.action('diffusion_construct',lambda:FlowMatching(opt))
        monitor.action('axis_angle_material_stats',lambda:self.diffusion.set_axis_angle_stats(bank['aa_mean'],bank['aa_std'],141))
        require(self.diffusion.solver == 'rk4' and self.diffusion.sample_steps == 50
            and self.diffusion.transition_blend == 0 and self.diffusion.rotation_speed_limit_deg == 0
            and self.diffusion.rotation_smoothing_strength == 0, 'Cold RK4/50/postprocessing settings')
        self.hook = monitor.action('register_forward_pre_hook',lambda:self.model.register_forward_pre_hook(monitor.before_forward))
        for key in ('mel','hubert','speaker'):
            copied = monitor.action('bank_copy:'+key,lambda key=key:bank[key][:,0].copy())
            tensor = monitor.action('bank_tensor:'+key,lambda copied=copied:torch.from_numpy(copied))
            moved = monitor.action('bank_cuda_transfer:'+key,lambda tensor=tensor:tensor.to(self.device))
            setattr(self,key,moved)
        monitor.action('initialize_assert_readonly',self.assert_readonly); monitor.check('independent_backend_loaded')
        return self

    def initialize_encoder_state(self, state):
        monitor=self.monitor; torch=self.torch
        require(type(state) is dict and 'encoder' in state,'Current checkpoint encoder dictionary')
        hashed=monitor.action('checkpoint_encoder_hash',lambda:nested_tensor_hash(state['encoder'],torch,
            check=lambda:monitor.guard.check('checkpoint_tensor_hash_entry')))
        require(hashed==ENCODER,'Current checkpoint complete encoder hash differs')
        monitor.action('model_load_state_dict',lambda:self.model.load_state_dict(state['encoder'],strict=True))
        monitor.action('model_requires_grad_disabled',lambda:self.model.requires_grad_(False))
        monitor.action('model_eval',self.model.eval)
        monitor.action('model_cuda_transfer',lambda:self.model.to(self.device))
        require(self.state_hash()==ENCODER,'Current loaded complete model hash differs')

    def prepare(self, wi, prefix):
        require(type(wi) is int and wi == 0 and prefix is None, 'Only cold source-selected window0 without history')
        torch = self.torch
        context = self.monitor.action('condition_context_allocate',lambda:torch.zeros(SHAPE,dtype=torch.float32,device=self.device))
        mask = self.monitor.action('condition_mask_allocate',lambda:torch.zeros(SHAPE,dtype=torch.bool,device=self.device))
        condition = dict(gt=context, outpainting_mask=mask)
        length = self.monitor.action('condition_length_allocate',lambda:torch.full((4,),34,dtype=torch.long,device=self.device))
        speaker_long = self.monitor.action('condition_speaker_cast',self.speaker.long)
        speaker_flat = self.monitor.action('condition_speaker_reshape',lambda:speaker_long.reshape(-1))
        one_hot = self.monitor.action('condition_speaker_one_hot',lambda:torch.nn.functional.one_hot(speaker_flat,num_classes=self.opt.speaker_dim))
        person = self.monitor.action('condition_speaker_float',one_hot.float)
        kwargs = dict(audio_emb=self.mel,length=length,person_id=person,
            add_cond=dict(pretrain_aud_feat=self.hubert), y=condition, pe_type=self.opt.PE)
        return dict(condition=condition, kwargs=kwargs)

    def seed(self, value):
        require(type(value) is int and value == SEED, 'Fixed cold seed')
        random = self.monitor.action('random_module_import',lambda:importlib.import_module('random'))
        np = self.monitor.action('seed_numpy_module_import',lambda:importlib.import_module('numpy'))
        self.monitor.action('python_fixed_seed',lambda:random.seed(value))
        self.monitor.action('numpy_fixed_seed',lambda:np.random.seed(value))
        self.monitor.action('torch_fixed_seed',lambda:self.torch.manual_seed(value))
        self.monitor.action('cuda_fixed_seed',lambda:self.torch.cuda.manual_seed_all(value))

    def synchronize(self):
        self.torch.cuda.synchronize(self.device)

    def sample(self, steps, prepared):
        require(type(steps) is int and steps == 50, 'Fixed RK4/50 only')
        with self.torch.no_grad():
            return self.diffusion.sample_with_inpaint(self.model, SHAPE, model_kwargs=prepared['kwargs'],
                inpaint_dict=prepared['condition'], progress=False, device=self.device)

    def validate_output(self, value):
        require(isinstance(value, self.torch.Tensor) and tuple(value.shape) == SHAPE
            and value.dtype == self.torch.float32 and bool(self.torch.isfinite(value).all()),
            'Finite current float32[4,34,192] output')

    def state_hash(self):
        self.monitor.check('state_hash_before')
        state = self.monitor.action('model_state_dict_snapshot',self.model.state_dict)
        value = self.monitor.action('model_state_tensor_hash',lambda:nested_tensor_hash(state,self.torch,
            check=lambda:self.monitor.guard.check('model_tensor_hash_entry')))
        self.monitor.check('state_hash_after'); return value

    def assert_readonly(self):
        require(not self.model.training and not any(module.training for module in self.model.modules())
            and not any(p.requires_grad or p.grad is not None for p in self.model.parameters())
            and not self.torch.is_grad_enabled()
            and not any(name == 'trainers' or name.startswith('trainers.') for name in sys.modules),
            'Eval/all-module/gradient/trainer zero-update contract')

    def close(self):
        if getattr(self, 'closed', False):
            return
        self.closed = True
        if getattr(self, 'hook', None) is not None:
            self.hook.remove()
        for name in ('model', 'diffusion', 'mel', 'hubert', 'speaker'):
            if hasattr(self, name):
                delattr(self, name)
        import gc
        gc.collect()
        if hasattr(self, 'torch') and self.device is not None:
            self.torch.cuda.empty_cache(); self.torch.cuda.synchronize(self.device)


def build_real_backend(request, bank, monitor, *, root=ROOT, output):
    require(monitor.fixture_only is False, 'Real factory cannot use fixture monitor')
    permission = current_permission(request, root=root,guard=monitor.guard)
    owner = observe_owned_context(output, sample_reader=monitor.sample_reader)
    require(same(owner['clock_descriptor'], monitor.descriptor), 'Owner/monitor common immutable original deadline')
    verify_model_material(permission['material'], root=root, check=lambda: monitor.check('current_material_hashing'))
    require(same(current_permission(request, root=root,guard=monitor.guard), permission), 'Staged target/material changed before model import')
    backend = TorchColdBackend()
    try:
        return backend.initialize(permission, bank, monitor, root=root), permission
    except BaseException as failure:
        monitor.failure_facts(failure)
        try: backend.close()
        except BaseException as cleanup_failure: failure.backend_cleanup_failure=repr(cleanup_failure)
        raise


def publish_json_new(path, value, monitor):
    from assets import development_sampling_shared_metadata_v6 as shared
    payload = (canonical(value)+'\n').encode('utf8')
    monitor.reserve_export(len(payload))
    try:
        return shared.publish_json_metadata(path, value, descriptor=monitor.descriptor,
            owned_stop_reader=monitor.stop_reader, first_only=True, sample_reader=monitor.sample_reader)
    except shared.SharedMetadataError as failure:
        wrapped = SourceCostError(str(failure))
        if hasattr(failure, 'metadata_publish_receipt'):
            wrapped.metadata_publish_receipt = failure.metadata_publish_receipt
        if hasattr(failure, 'metadata_replace_receipt'):
            wrapped.metadata_replace_receipt = failure.metadata_replace_receipt
        raise wrapped from failure


def emit_metadata_io_fact(receipt, *, monitor, stage):
    """One final or failed metadata fact in the already-owned stderr artifact."""
    from assets import development_sampling_shared_metadata_v6 as shared
    monitor.guard.check('metadata_io_fact_before')
    raw = canonical(dict(schema='development_sampling_metadata_io_fact_v1', stage=stage,
        publication=receipt, automatic_task_retries=0, budget_extension=False))+'\n'
    require(len(raw.encode('utf8')) <= 16384, 'One metadata I/O fact bounded to 16KiB')
    sys.stderr.write(raw); sys.stderr.flush()
    monitor.guard.check('metadata_io_fact_after')


def emit_failed_metadata_io_fact(failure, stage):
    """Retain original failure type even when diagnostic stderr itself fails."""
    fact = getattr(failure, 'metadata_publish_receipt', None)
    if fact is not None:
        try:
            raw = canonical(dict(schema='development_sampling_metadata_io_failure_v1',
                stage=stage, publication=fact))+'\n'
            require(len(raw.encode('utf8')) <= 16384, 'Failed metadata I/O fact bounded to 16KiB')
            sys.stderr.write(raw); sys.stderr.flush()
        except BaseException as diagnostic_failure:
            fact['diagnostic_stderr_failure'] = repr(diagnostic_failure)


def emit_failed_cost_monitor_fact(failure):
    """Keep actual entered work in the owned stderr without retrying failed work."""
    fact = getattr(failure, 'cost_monitor_receipt', None)
    if fact is None: return
    try:
        actions=[row for row in fact['guard_events'] if row.get('operation')=='ACTION']
        repeated={'resource_read','resource_metadata_publish'}; counts={}
        for row in actions:
            if row['label'] in repeated:
                key=row['label']+':'+row['status']; counts[key]=counts.get(key,0)+1
        compact = dict(schema='development_sampling_source_cost_interruption_v1',
            status='INTERRUPTED_NOT_COMPLETED', failure_type=type(failure).__name__,
            clock_descriptor=fact['clock_descriptor'], entered_field_calls=fact['entered_field_calls'],
            field_call_indices=fact['field_call_indices'],
            forward_state_codes={'1':'ACTUAL_FORWARD_PREHOOK_ENTERED','2':'ACTUAL_FORWARD_PREHOOK_RETURNED'},
            forward_facts=[[row['field_call_index'],2 if row['status']=='ACTUAL_FORWARD_PREHOOK_RETURNED' else 1]
                for row in fact['forward_facts']],
            sampling_facts=fact['sampling_facts'],
            native_clock_failure=getattr(failure,'owned_clock_native_receipt',None),
            tensor_hash_receipt=getattr(failure,'tensor_hash_receipt',None),
            entered_action_facts=[row for row in actions if row['label'] not in repeated],
            repeated_action_facts=counts,
            automatic_task_retries=0, budget_extension=False, optimizer_updates=0,
            training_authorized=False, full_sampling_completion_proven=False)
        raw = canonical(compact)+'\n'
        require(len(raw.encode('utf8')) <= 32768, 'One terminal cost interruption fact bounded to 32KiB')
        sys.stderr.write(raw); sys.stderr.flush()
    except BaseException as diagnostic_failure:
        fact['diagnostic_stderr_failure'] = repr(diagnostic_failure)


def _publication_failure_facts(failure):
    return dict(failure_type=type(failure).__name__, message=repr(failure),
        errno=getattr(failure,'errno',None), winerror=getattr(failure,'winerror',None))


def publish_parent_evidence(raw_path, proof_path, raw, *, root=ROOT, final_check,
                            previous_encoded_bytes, fsync=os.fsync, publication_custody=None, guard=None):
    """Exclusive seals; every failed canonical publication is retained as rejected."""
    raw_path, proof_path = Path(raw_path), Path(proof_path)
    require(raw_path.name == 'source_cost_capture.json' and proof_path.name == 'source_cost.json'
        and raw_path.parent.resolve() == proof_path.parent.resolve()
        and raw_path.resolve().is_relative_to(Path(root).resolve())
        and not raw_path.is_symlink() and not proof_path.is_symlink(), 'Fixed confined parent evidence pair')
    require(not raw_path.exists() and not proof_path.exists(), 'Parent evidence refuses overwrite/resume')
    integer(previous_encoded_bytes, maximum=CAPS['raw_export_bytes'])
    created = []; written_bytes = previous_encoded_bytes
    def write(path, value):
        nonlocal written_bytes
        final_check()
        payload = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode('utf8')
        require(0 < len(payload) <= 1 << 20, 'Bounded parent evidence metadata')
        require(written_bytes + len(payload) <= CAPS['raw_export_bytes'], 'Aggregate export cap before next parent seal')
        with path.open('xb') as stream:
            stat = os.fstat(stream.fileno())
            created.append(dict(path=path, device=stat.st_dev, inode=stat.st_ino))
            stream.write(payload); final_check()
            stream.flush(); final_check()
            fsync(stream.fileno()); final_check()
        written_bytes += len(payload)
        return len(payload)
    try:
        raw_size = write(raw_path, raw)
        from assets import development_sampling_admission_v7 as admission
        proof = dict(raw, schema=admission.EVIDENCE_SCHEMA, raw_capture=file_binding(raw_path, root))
        proof_size = write(proof_path, proof)
        require(previous_encoded_bytes + raw_size + proof_size <= CAPS['raw_export_bytes'],
            'Exact worker/control-plane/raw/proof aggregate export cap')
        proof_binding = file_binding(proof_path, root)
        final_check()
        require(same(file_binding(raw_path, root), proof['raw_capture'])
            and same(file_binding(proof_path, root), proof_binding), 'Parent raw/proof bytes changed during publication checks')
        final_check()
        if publication_custody is not None:
            from assets import development_sampling_final_outcome_v1 as outcome
            entries = {row['path'].relative_to(root).as_posix(): outcome.capture_created(row['path'],
                (row['device'],row['inode']),root,guard) for row in created}
            publication_custody.extend(entries[rel] for rel in outcome.PUBLICATION_PATHS['source_cost'])
        return proof
    except BaseException as original:
        receipt = dict(schema='development_sampling_owned_publication_revocation_v1',
            errors=[],skipped_foreign=[],revoked=[])
        for member in reversed(created):
            path = member['path']
            try:
                if path.exists():
                    stat = os.stat(path, follow_symlinks=False)
                    symlink = path.is_symlink()
                    if symlink or (stat.st_dev, stat.st_ino) != (member['device'], member['inode']):
                        receipt['skipped_foreign'].append(dict(path=str(path),
                            reason='SYMLINK' if symlink else 'REPLACED_INODE',
                            owned_identity=dict(device=member['device'],inode=member['inode']),
                            observed_identity=dict(device=stat.st_dev,inode=stat.st_ino)))
                        continue
                    rejected = path.with_name(path.name + '.rejected.' + uuid.uuid4().hex)
                    require(not rejected.exists() and rejected.parent.resolve() == path.parent.resolve(),
                        'Fresh same-directory rejected evidence name')
                    os.rename(path, rejected)
                    receipt['revoked'].append(dict(path=str(path),rejected_path=str(rejected),
                        owned_identity=dict(device=member['device'],inode=member['inode'])))
            except BaseException as revocation_failure:
                receipt['errors'].append(dict(path=str(path),
                    failure_facts=_publication_failure_facts(revocation_failure)))
        original.owned_publication_revocation_receipt = receipt
        original.owned_publication_revocation_errors = receipt['errors']
        raise


def _worker(request, *, root=ROOT, request_path=None):
    output = confined(OWNED_OUT, root)
    clock = qpc.clock_module(root=root).NativeQPC()
    from assets import probe_development_sampling_owned_stop_v7 as owned
    inherited = strict_loads(os.environ['DIFFSHEG_OWNER_QPC_DESCRIPTOR_JSON'])
    qpc.validate_descriptor(inherited)
    require('DIFFSHEG_OWNER_STARTED_MONOTONIC' not in os.environ, 'Legacy worker environment rejected')
    preliminary = qpc.clock_module(root=root).Guard(inherited,sample_reader=clock.sample,
        owned_stop_reader=lambda:owned.read_owned_stop(output/'stop_requested.json',inherited))
    preliminary.check('cost_worker_first_context')
    if request_path is not None:
        require(Path(request_path).resolve() == confined(PROOF_ROOT+'/source_cost_request.json',root).resolve(),
            'Fixed owned source-cost request path')
        # The staged verifier checks final outer authority before opening it.
        request = Path(request_path)
    permission = current_permission(request, root=root,guard=preliminary)
    owner = observe_owned_context(output, sample_reader=clock.sample)
    require(same(owner['clock_descriptor'],inherited), 'Original worker descriptor and actual observed owner join')
    require(output.is_dir(), 'Parent-created owned output required')
    print(json.dumps(dict(schema='development_sampling_owned_worker_identity_v1', nonce=owner['nonce'],
        owner_pid=owner['owner']['pid'], pid=os.getpid())), flush=True)
    from assets import development_sampling_shared_metadata_v6 as shared
    publication_summary = metadata_publication_summary()
    def telemetry(monitor):
        payload = dict(schema='development_sampling_owned_resources_v2', nonce=owner['nonce'],
            owner_pid=owner['owner']['pid'], worker_pid=os.getpid(), field_calls=monitor.field_calls,
            clock_descriptor=monitor.descriptor, cuda_allocated_bytes=monitor.peaks['cuda_allocated_bytes'],
            cuda_reserved_bytes=monitor.peaks['cuda_reserved_bytes'])
        try:
            published = shared.publish_json_metadata(output/'worker_resources.json', payload,
                descriptor=monitor.descriptor, owned_stop_reader=monitor.stop_reader,
                sample_reader=monitor.sample_reader)
        except BaseException as failure:
            # Failure facts must survive expired clocks/STOP; emission does not
            # retry I/O, worker, model, or enter monitor.check recursively.
            emit_failed_metadata_io_fact(failure, 'resources')
            raise
        io = published['publication_io']; count = len(io['attempts'])
        publication_summary['successful_publications'] += 1
        publication_summary['total_io_attempts'] += count
        publication_summary['same_io_retries'] += count-1
        publication_summary['maximum_attempts_observed'] = max(publication_summary['maximum_attempts_observed'], count)
        publication_summary['requested_wait_seconds'] += sum(
            row['wait']['requested_milliseconds']/1000 for row in io['clock_io_receipt']['attempts'] if 'wait' in row)
    monitor = CostMonitor(descriptor=owner['clock_descriptor'], sample_reader=clock.sample,
        stop_reader=lambda: stop_requested(output / 'stop_requested.json', owner), telemetry=telemetry)
    from assets import prepare_development_sampling_v1 as adapter
    protocol = monitor.action('protocol_metadata_read',lambda:adapter.strict_json(confined(permission['context']['protocol']['path'], root)))
    bank, audit = monitor.action('material_bank_load',lambda:adapter.load_bank(protocol, root=root,
        check=lambda: monitor.check('source_bank_validation')))
    card = monitor.action('data_card_metadata_read',lambda:adapter.strict_json(confined(permission['context']['data_card']['path'], root)))
    require(same(audit, card['array_audit']), 'Current full physical input audit equals independently reviewed E175 card')
    require(same(current_permission(request, root=root,guard=monitor.guard), permission), 'Current admission changed during bank load')
    backend, current = build_real_backend(request, bank, monitor, root=root, output=output)
    result = run_cold200(backend, monitor)
    verify_model_material(current['material'], root=root, check=lambda: monitor.check('material_rechecked_after'))
    require(same(current_permission(request, root=root,guard=monitor.guard), permission), 'Source/target/staged review changed during cold probe')
    require(same(observe_owned_context(output,sample_reader=clock.sample), owner), 'Live owned context changed during worker')
    result.update(nonce=owner['nonce'], owner_pid=owner['owner']['pid'], worker_pid=os.getpid(),
        worker_create_time=owner['worker']['create_time'], identity=current['identity'],
        source_producer=file_binding(confined(PRODUCER, root), root, lambda: monitor.check('producer_recheck')),
        bank_audit=audit, model_material_preparation=current['material'],
        clock_descriptor=monitor.descriptor,
        inclusive_elapsed_ticks=monitor.guard.check('worker_report_inclusive_tick')-monitor.descriptor['owner_start_tick'],
        observed_resource_peaks=copy.deepcopy(monitor.peaks),
        metadata_publication=copy.deepcopy(publication_summary))
    try:
        publication = publish_json_new(output/'worker_report.json', result, monitor)
        emit_metadata_io_fact(publication, monitor=monitor, stage='final_report')
    except BaseException as failure:
        emit_failed_metadata_io_fact(failure, 'report')
        raise
    return result


def worker(request, *, root=ROOT, request_path=None):
    try:
        return _worker(request,root=root,request_path=request_path)
    except BaseException as failure:
        emit_failed_cost_monitor_fact(failure)
        raise


def produce_source_cost(request=None, *, root=ROOT):
    from assets import development_sampling_admission_v7 as admission
    outer_guard = admission._observe_inherited_guard()
    permission = current_permission(request, root=root,guard=outer_guard)
    source_before = file_binding(confined(PRODUCER, root), root,lambda:outer_guard.check('cost:source'))
    from assets import probe_development_sampling_owned_stop_v7 as owned
    output = confined(OWNED_OUT, root)
    require(not output.exists(), 'Fresh one-shot source-cost output required')
    if not isinstance(request,dict):
        request = admission.strict_json(confined(permission['request_binding']['path'], root),guard=outer_guard)
    require(type(request) is dict, 'Concrete staged request must be supplied for worker')
    request_path = confined(PROOF_ROOT + '/source_cost_request.json', root)
    require(not request_path.exists(), 'Fresh source-cost request required')
    # Control-plane metadata is saved only after real reviewed stage admission.
    request_path.parent.mkdir(parents=True, exist_ok=True)
    with request_path.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(request, stream, sort_keys=True, indent=2, allow_nan=False); stream.write('\n')
    import psutil
    command = [psutil.Process(os.getpid()).exe(), '-B', str(confined(PRODUCER, root)), '--owned-worker', '--request', str(request_path)]
    capture = owned.supervise_owned_worker(command, output, caps=CAPS, cpu_only=False)
    receipt = capture['supervisor']
    descriptor = receipt['clock_descriptor']
    clock = qpc.clock_module(root=root).NativeQPC()
    guard = qpc.clock_module(root=root).Guard(descriptor, sample_reader=clock.sample,
        owned_stop_reader=lambda: owned.read_owned_stop(output/'stop_requested.json',descriptor))
    parent_check = lambda:guard.check('source_cost_parent_current_deadline')
    owned_capture_bindings = validate_durable_owned_capture(capture, output, root=root,check=parent_check)
    require(receipt['completed'] is True and receipt['cleanup_verified'] is True
        and receipt['worker_returncode'] == 0 and receipt['stop_reason'] is None,
        'Owned cold worker success and native cleanup required')
    permission_after = current_permission(request, root=root,guard=guard)
    require(same(permission, permission_after), 'Current staged proofs changed before parent seal')
    report_path = output / 'worker_report.json'
    require(report_path.is_file() and 0 < report_path.stat().st_size <= 1 << 20, 'Bounded current owned worker report')
    report_binding = file_binding(report_path, root,parent_check)
    report = guard.guarded_action('source_cost_worker_report_read',lambda:strict_loads(report_path.read_text(encoding='utf8')))
    from assets import development_sampling_admission_v7 as admission
    card = admission.strict_json(confined(permission['context']['data_card']['path'], root),guard=guard)
    validate_parent_worker_report(report, receipt, permission, report_binding=report_binding,
        artifact_bindings=capture['worker_artifact_bindings'], source_before=source_before,
        expected_bank_audit=card['array_audit'])
    issued = capture['issued_utc']; expires = permission['expires_utc']
    admission.fresh(dict(issued_utc=issued, expires_utc=expires), time.time())
    admission.owned_shape(receipt, completed=True, stop_reason=None, caps=CAPS,
        issued_epoch=admission.utc_epoch(issued))
    require(receipt['elapsed_ticks'] < CAPS['wall_seconds']*descriptor['frequency_hz']
        and receipt['observed_worker_tree_peak_rss_bytes'] <= CAPS['host_rss_bytes'], 'Successful owned job inside original caps')
    validate_observations(report['observations'], descriptor=descriptor, execution_stop_sample=receipt['execution_stop_sample'])
    require(same(report['source_producer'], source_before)
        and same(file_binding(confined(PRODUCER, root), root,parent_check), source_before), 'Same current source producer before/worker/parent')
    raw = dict(schema=admission.RAW_SCHEMA, kind='source_cost', fixture_only=False,
        context_nonce=permission['context_nonce'], issued_utc=issued, expires_utc=expires,
        identity=permission['identity'], producer=source_before,
        supervisor=receipt, observations=report['observations'])
    raw_path = confined(PROOF_ROOT + '/source_cost_capture.json', root)
    proof_path = confined(PROOF_ROOT + '/source_cost.json', root)
    def final_check():
        guard.check('source_cost_parent_seal_before')
        require(same(current_permission(request, root=root,guard=guard), permission), 'Staged target/source changed during evidence seal')
        require(same(file_binding(report_path, root,parent_check), report_binding)
            and same(file_binding(confined(PRODUCER, root), root,parent_check), source_before), 'Current worker/source evidence changed during seal')
        for row in owned_capture_bindings:
            verify_file(row, root=root,check=parent_check)
        require(same(validate_durable_owned_capture(capture, output, root=root,check=parent_check), owned_capture_bindings),
            'Durable native supervision/members/source snapshot unchanged at parent seal')
        admission.fresh(dict(issued_utc=issued, expires_utc=expires), time.time())
        guard.check('source_cost_parent_seal_after')
    publication_custody = []
    publish_parent_evidence(raw_path, proof_path, raw, root=root, final_check=final_check,
        previous_encoded_bytes=receipt['aggregate_encoded_bytes'] + request_path.stat().st_size,
        publication_custody=publication_custody,guard=guard)
    from assets import development_sampling_final_outcome_v1 as outcome
    return dict(status='SOURCE_COLD200_PRODUCED_REQUIRES_INDEPENDENT_REVIEW', proof=file_binding(proof_path, root,parent_check),
        actual_field_calls=200, training_authorized=False, optimizer_updates=0, execution_ready=False,
        full_sampling_completion_proven=False, new_generated_quality_evaluated=False,
        publication_terminal=outcome.make_terminal('source_cost',publication_custody,root,guard))


class FixtureBackend:
    """Synthetic counters/shapes only; not a learned E9 model or cost measurement."""
    fixture_only = True
    def __init__(self, monitor, *, clock, calls=200, mutate=False, output_shape=SHAPE,
                 output_dtype='float32', nonfinite=False, gradients=False, raising=False):
        self.monitor = monitor; self.clock = clock; self.calls = calls; self.mutate = mutate
        self.output_shape = output_shape; self.output_dtype = output_dtype; self.nonfinite = nonfinite
        self.gradients = gradients; self.raising = raising; self.close_count = 0; self.sampled = False
        self.preparations = []; self.seeds = []; self.synchronizations = 0

    def assert_readonly(self):
        require(not self.gradients, 'Fixture gradients must be absent')

    def state_hash(self):
        return '0'*64 if self.sampled and self.mutate else ENCODER

    def prepare(self, wi, prefix):
        require(type(wi) is int and wi == 0 and prefix is None, 'Fixture cold-only preparation')
        self.preparations.append((wi, prefix)); return dict(cold=True)

    def seed(self, seed):
        require(type(seed) is int and seed == SEED, 'Fixture fixed seed'); self.seeds.append(seed)

    def synchronize(self):
        self.synchronizations += 1

    def sample(self, steps, prepared):
        require(type(steps) is int and steps == 50 and prepared == dict(cold=True), 'Fixture fixed cold RK4/50')
        self.sampled = True
        for _ in range(self.calls):
            self.monitor.before_forward()
        if self.raising:
            raise SourceCostError('Synthetic sample interruption')
        self.clock.advance(.25)
        return dict(shape=self.output_shape, dtype=self.output_dtype, finite=not self.nonfinite)

    def validate_output(self, value):
        require(value == dict(shape=SHAPE, dtype='float32', finite=True), 'Fixture exact output contract')

    def close(self):
        self.close_count += 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--owned-worker', action='store_true')
    parser.add_argument('--request')
    args = parser.parse_args(argv)
    require(not (args.execute and args.owned_worker), 'Choose parent or owned worker mode')
    request = None
    if args.request and not args.owned_worker:
        require(args.execute, 'Request metadata requires explicit execution mode')
        request = Path(args.request)
    if args.owned_worker:
        worker(request,request_path=args.request)
    elif args.execute:
        print(json.dumps(produce_source_cost(request), sort_keys=True, allow_nan=False))
    else:
        print(json.dumps(dict(status='SOURCE_COST_PRODUCER_CPU_PREPARED_NO_EXECUTION', spec=SPEC,
            resource_caps=CAPS, real_backend_implemented=True, real_gpu_execution_performed=False,
            numpy_imported='numpy' in sys.modules, torch_imported='torch' in sys.modules,
            process_library_imported='psutil' in sys.modules, arrays_decoded=False, checkpoint_read=False,
            model_calls=0, cuda_calls=0, process_launches=0, output_written=False,
            training_authorized=False, optimizer_updates=0, execution_ready=False,
            full_sampling_completion_proven=False, new_generated_quality_evaluated=False), sort_keys=True))


if __name__ == '__main__':
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    main()
