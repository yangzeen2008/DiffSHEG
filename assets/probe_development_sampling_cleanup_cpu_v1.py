"""E194 once-only CPU ownership diagnostics. Default is metadata, no I/O."""
from __future__ import annotations

import gc
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import unittest
import weakref

ROOT = Path(__file__).absolute().parents[1]
OUT = ROOT/'logs/e194_owned_backend_cleanup_20261011'
NEW = [
    'assets/development_sampling_live_monitor_v3.py',
    'assets/development_sampling_backend_cleanup_v1.py',
    'assets/development_sampling_full_backend_v2.py',
    'assets/probe_development_sampling_cleanup_cpu_v1.py',
    'tests/regression/development_sampling_live_monitor_v3_checks.py',
    'tests/regression/development_sampling_backend_cleanup_v1_checks.py',
    'tests/regression/development_sampling_full_backend_v2_checks.py']
FROZEN = [
    'assets/development_sampling_live_monitor_v1.py',
    'assets/development_sampling_live_monitor_v2.py',
    'assets/development_sampling_qpc_contract_v1.py',
    'assets/development_sampling_owned_clock_v1.py',
    'assets/development_sampling_full_backend_v1.py',
    'assets/development_sampling_job_admission_v3.py',
    'assets/probe_development_sampling_source_cost_v7.py',
    'assets/probe_development_sampling_full_cpu_v2.py',
    'tests/regression/development_sampling_live_monitor_v1_checks.py']
DOCS = ['paper-workbench/'+p for p in ('tasks.md', 'claims.md', 'figures.md',
    'experiments.md', 'decisions.md', 'records/README.md', 'DASHBOARD.md')]
TESTS = [p[:-3].replace('/', '.') for p in NEW if p.startswith('tests/')]


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def binding(path):
    from assets.probe_development_sampling_full_cpu_v2 import binding as original
    return original(path)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def publish(name, value):
    raw = (canonical(value)+'\n').encode('utf8')
    used = sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())
    require(0 < len(raw) <= 4 << 20 and used+len(raw)+(256 << 10) <= 32 << 20,
            'New namespace plus parent seal reservation within original export cap')
    import os
    with (OUT/name).open('xb') as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    return binding(OUT/name)


def load(name):
    return json.loads((OUT/name).read_text(encoding='utf8'))


def check_sources():
    protocol = load('protocol_v1.json')
    for expected in protocol['source_bindings']+protocol['runtime_bindings']:
        require(binding(ROOT/expected['path']) == expected, 'Frozen current source/runtime drift')
    return protocol


def check_history():
    rows = load('preservation_baseline_v1.json')['protected_files']
    for row in rows:
        require(binding(ROOT/row['path']) == row, 'Prior immutable evidence changed: '+row['path'])
    return dict(files=len(rows), bytes=sum(row['bytes'] for row in rows),
                raw_sha256_unchanged=True, scientific_arrays_decoded=False)


def prepare():
    require(not OUT.exists(), 'Fresh namespace required; no overwrite or resumption')
    previous = json.loads((ROOT/'logs/e193_full_cpu_dispatch_20261011_v2/preservation_baseline_v1.json').read_text())
    rows = {row['path']: row for row in previous['protected_files'] if row['path'] not in DOCS}
    previous_final = ROOT/'logs/e193_full_cpu_dispatch_20261011_v2/final_receipt_v1.json'
    require(binding(previous_final)['sha256'] == '66f8739ad9f06c2ff9887961c58904bc14b29dcaed49a0d73982f81438c961ea',
            'Original E193 final receipt required')
    final = json.loads(previous_final.read_text())
    for row in final['documentation_bindings']:
        require(binding(ROOT/row['path']) == row, 'Latest publication drift')
        if row['path'] not in DOCS:
            rows[row['path']] = row
    for path in previous_final.parent.rglob('*'):
        if path.is_file() and '__pycache__' not in path.parts:
            row = binding(path); rows[row['path']] = row
    for row in rows.values():
        require(binding(ROOT/row['path']) == row, 'Protected prior raw file drift')
    sources = [binding(ROOT/path) for path in NEW+FROZEN]
    OUT.mkdir()
    publish('preservation_baseline_v1.json', dict(schema='e194_preservation_v1',
        protected_files=sorted(rows.values(), key=lambda r:r['path']),
        mutable_workbench_before=[binding(ROOT/path) for path in DOCS],
        formal_thesis_body=final['formal_thesis_body']))
    publish('protocol_v1.json', dict(schema='e194_cpu_cleanup_protocol_v1',
        source_bindings=sources, runtime_bindings=[binding(Path(sys.executable))],
        cases=['owned_normal', 'external_model_alias', 'sample_first_cache_secondary', 'hook_remove_failure'],
        one_attempt_per_case=True, cpu_only=True, synthetic_body_and_allocator=True,
        resource_caps=dict(wall_seconds=900, field_calls=10000, cuda_allocated_bytes=2 << 30,
                           host_rss_bytes=8 << 30, raw_export_bytes=32 << 20),
        diagnostic_wall_seconds=30, parent_seal_reservation_bytes=256 << 10,
        model_calls=0, actual_gpu_launches=0, optimizer_updates=0,
        scientific_arrays_decoded=False, physical_cuda_reclamation_verified=False))
    return dict(status='PREPARED', protected_files=len(rows), source_files=len(sources))


def controls():
    check_sources()
    review = load('source_peer_review_v1.json')
    require(review['status'] == 'PASS' and review['source_bindings'] == load('protocol_v1.json')['source_bindings'],
            'Independent review must bind exact frozen current source')
    publish('controls_consumed_v1.json', dict(attempt=1, automatic_retries=0))
    started = time.perf_counter()
    output = io.StringIO()
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(name) for name in TESTS)
    result = unittest.TextTestRunner(stream=output, verbosity=2).run(suite)
    elapsed = time.perf_counter()-started
    receipt = dict(status='PASS' if result.wasSuccessful() else 'FAIL', tests=result.testsRun,
        failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped),
        elapsed_seconds=elapsed, stdout=output.getvalue(), one_run=True,
        gpu_launches=0, native_execution=0, scientific_arrays_decoded=False)
    publish('control_receipt_v1.json', receipt)
    check_sources()
    require(result.wasSuccessful() and not result.skipped, 'Original CPU controls did not all pass')
    return {key:value for key,value in receipt.items() if key != 'stdout'}


def _case(name):
    from assets import development_sampling_backend_cleanup_v1 as cleanup
    from assets.development_sampling_live_monitor_v3 import Monitor
    from tests.regression.development_sampling_live_monitor_v1_checks import Clock, CpuModel, Resources
    from tests.regression.development_sampling_backend_cleanup_v1_checks import FakeCuda, FakeProcess, Token
    from types import SimpleNamespace
    clock, resources, events = Clock(), Resources(), []
    monitor = Monitor(descriptor=clock.descriptor(), sample_reader=clock.sample,
        resource_reader=resources, host_rss_reader=lambda: 32 << 20,
        diagnostic_wall_seconds=30)
    def setup():
        model = CpuModel()
        hook = model.register_forward_pre_hook(monitor.before_forward)
        monitor.bind_registered_model_hook(model, hook)
        cuda = FakeCuda(events); cuda.model_ref = weakref.ref(model)
        core = SimpleNamespace(fixture_only=True, model=model, hook=hook, diffusion=Token(),
            mel=Token(), hubert=Token(), speaker=Token(), monitor=monitor, opt=Token(),
            torch=SimpleNamespace(cuda=cuda), device='cuda:fixture')
        monitor.resource_reader = cleanup.DetachedCudaResources(core.torch, core.device, FakeProcess())
        condition, kwargs = dict(gt=Token(), outpainting_mask=Token()), dict(audio_emb=Token())
        refs = [weakref.ref(value) for value in (*condition.values(), *kwargs.values())]
        prepared = dict(condition=condition, kwargs=kwargs)
        owner = cleanup.create_fixture_cleanup_owner(core, monitor, prepared=prepared, bank=Token())
        model()
        return owner, core, cuda, refs, prepared, condition, kwargs
    owner, core, cuda, tensor_refs, prepared, condition, kwargs = setup()
    body_calls = core.model.body_calls
    external = core.model if name == 'external_model_alias' else None
    first = secondary = None
    if name == 'sample_first_cache_secondary':
        first, secondary = ValueError('injected sample original'), OSError('injected cache secondary')
        monitor.failure_facts(first)
        cuda.failures['empty_cache'] = secondary
    elif name == 'hook_remove_failure':
        first = OSError('injected original hook remove failure')
        def fail_remove():
            raise first
        core.hook.remove = fail_remove
    started = time.perf_counter()
    caught = None
    try:
        owner.close()
    except BaseException as error:
        caught = error
    elapsed = time.perf_counter()-started
    require((caught is None) if first is None else caught is first, 'Original first exception identity must survive')
    require(secondary is None or secondary in first.job_monitor_secondary_failures,
            'Original cleanup secondary must be retained')
    require(owner.owned_refs_released and owner.close_attempts == 1 and monitor.cleanup_attempts == 1,
            'Known owned roots release and single cleanup required')
    require(prepared == condition == kwargs == {} and all(ref() is None for ref in tensor_refs),
            'Known prepared tensor tokens released even with retained container aliases')
    require(not any(hasattr(core, attr) for attr in cleanup.CORE_ROOTS), 'Known core roots released')
    require(body_calls == monitor.field_calls == 1, 'Independent one CPU body and hook call')
    if name == 'owned_normal':
        require(cuda.model_alive_at_cache is False and cuda.model_alive_at_sync is False,
                'Owned Python model must be dead before fake allocator cleanup')
    elif name == 'external_model_alias':
        require(cuda.model_ref() is external and cuda.model_alive_at_cache is True,
                'External Python model owner must remain visible')
    require(monitor.backend_lifecycle == ('CLOSED' if first is None else 'CLEANUP_FAILED'),
            'Honest cleanup terminal state')
    return dict(case=name, status='PASS_EXPECTATIONS', synthetic=True, elapsed_seconds=elapsed,
        observed_cpu_body_calls=body_calls, observed_hook_calls=monitor.field_calls,
        original_error_identity_preserved=first is None or caught is first,
        original_secondary_retained=secondary is None or secondary in first.job_monitor_secondary_failures,
        tensor_tokens_weak_dead=all(ref() is None for ref in tensor_refs),
        model_alive_at_fake_cache=cuda.model_alive_at_cache,
        model_alive_at_fake_sync=cuda.model_alive_at_sync,
        monitor=monitor.receipt(), cleanup=owner.receipt(),
        actual_diffsheg_model_calls=0, actual_cuda_api_calls=0, optimizer_updates=0,
        scientific_arrays_decoded=False, physical_cuda_reclamation_verified=False)


def run():
    protocol = check_sources()
    require(load('control_receipt_v1.json')['status'] == 'PASS', 'Original controls PASS required')
    publish('diagnostics_consumed_v1.json', dict(attempt=1, automatic_retries=0))
    outcomes = []
    for name in protocol['cases']:
        publish(name+'_consumed_v1.json', dict(case=name, attempt=1))
        row = _case(name)
        publish(name+'_receipt_v1.json', row)
        outcomes.append(row)
    check_sources()
    history = check_history()
    result = dict(status='PASS_CPU_OWNED_CLEANUP_DIAGNOSTICS', cases=outcomes,
        protected_history=history, actual_gpu_launches=0, native_process_dispatches=0,
        scientific_arrays_decoded=False, optimizer_updates=0, quality='NOT_EVALUATED',
        real_full_job_issuer_connected=False, physical_cuda_reclamation_verified=False)
    publish('actual_outcome_v1.json', result)
    return dict(status=result['status'], cases=len(outcomes), protected_history=history)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print(canonical(dict(status='DESCRIBE_ONLY_NO_IO', cpu_only=True, gpu_launches=0,
            optimizer_updates=0, physical_cuda_reclamation_verified=False)))
        return 0
    if args not in (['--prepare'], ['--controls'], ['--run']):
        return 2
    sys.path.insert(0, str(ROOT))
    try:
        result = {'--prepare': prepare, '--controls': controls, '--run': run}[args[0]]()
        print(canonical(result))
        return 0
    except BaseException as error:
        if OUT.exists():
            name = args[0][2:]+'_failure_receipt_v1.json'
            if not (OUT/name).exists():
                publish(name, dict(status='FAIL_ORIGINAL_ATTEMPT', type=type(error).__name__,
                                   message=str(error)[:2048], automatic_retries=0))
        raise


if __name__ == '__main__':
    raise SystemExit(main())
