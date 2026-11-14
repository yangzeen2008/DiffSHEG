"""One bounded read-only LMDB replay; no model, optimizer, backward or training."""
import copy
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import psutil
from assets import c010_owned_runtime_control_v4 as R
from assets.c010_windows_mapped_residency_v1 import MappedResidency

OUT = ROOT/'logs/c010_lmdb_rss_attribution_20261106_v1'


def worker():
    sys.stdout.buffer.write(R.PREFIX+json.dumps(dict(kind='HELLO', **R.current_identity())).encode()+b'\n')
    sys.stdout.buffer.flush()
    raw = sys.stdin.buffer.readline((1 << 20)+1)
    assert len(raw) <= 1 << 20 and raw.endswith(b'\n')
    grant = json.loads(raw)
    assert Path(grant['root']).resolve() == OUT.resolve() and not R.LIVE_OWNED_RUNTIME_ENABLED
    policy = R.RuntimeIO(OUT, grant['manifest'], role='worker')
    policy.install(grant['attestation'])

    def no_research(event, args):
        if event == 'import' and args[0].split('.')[0] in ('models', 'trainers', 'datasets', 'runner'):
            raise RuntimeError('No research model imports in memory attribution')

    sys.addaudithook(no_research)
    import numpy as np
    import torch
    import lmdb
    assert not torch.cuda.is_initialized()
    # Exactly the original first-epoch ordering, generated in this isolated CPU process.
    order_array = torch.randperm(38468, generator=torch.Generator().manual_seed(620935)).numpy()
    order_sha = hashlib.sha256(order_array.tobytes()).hexdigest()
    order = order_array.tolist()
    process = psutil.Process()
    api = MappedResidency()
    path = Path(grant['database'])
    before_stat = path.stat()
    rows = []
    base = None
    map_details = None
    started = time.monotonic()

    def snapshot(stage, reads, mapped):
        before = process.memory_full_info()
        begin = time.monotonic()
        residency = api.resident(base, before_stat.st_size) if mapped else None
        after = process.memory_full_info()
        row = dict(stage=stage, sample_reads=reads, elapsed_seconds=time.monotonic()-started,
            working_set_RSS_before_bytes=before.rss, working_set_RSS_after_bytes=after.rss,
            private_commit_before_bytes=before.private, private_commit_after_bytes=after.private,
            unique_working_set_before_bytes=before.uss, unique_working_set_after_bytes=after.uss,
            LMDB_residency=residency, residency_query_seconds=time.monotonic()-begin,
            measurement_is_interval_not_atomic=True)
        rows.append(row)
        print(json.dumps(dict(probe='LMDB_MEMORY_PROGRESS', snapshot=row)), flush=True)

    snapshot('IMPORTED_AND_ORDER_PREPARED', 0, False)
    environment = lmdb.open(str(path.parent), readonly=True, lock=False)
    assert environment.stat()['entries'] == 38468
    try:
        with environment.begin(write=False, buffers=True) as txn:
            view = txn.get(f'{order[0]:05d}'.encode('ascii'))
            assert view is not None
            array = np.frombuffer(view, dtype=np.uint8, count=1)
            base, map_details = api.identify(array.ctypes.data, path)
            del array, view
        snapshot('LMDB_OPEN_BEFORE_REPLAY', 0, True)
        byte_count = 0
        milestones = {1024, 8192, 16384, 32768, 35968, 38468}
        for i, index in enumerate(order, 1):
            with environment.begin(write=False) as txn:
                value = txn.get(f'{index:05d}'.encode('ascii'))
                assert isinstance(value, bytes) and value
                byte_count += len(value)
                del value
            if i in milestones:
                snapshot('READ_ONLY_REPLAY', i, True)
    finally:
        environment.close()
    remaining_name = api.mapped_name(base)
    selected_mapping_gone = not remaining_name or not remaining_name.casefold().endswith(str(path)[2:].casefold())
    assert selected_mapping_gone, 'Selected mapping must close before release measurement'
    snapshot('AFTER_LMDB_CLOSE', 38468, False)
    assert (path.stat().st_size, path.stat().st_mtime_ns) == (before_stat.st_size, before_stat.st_mtime_ns)
    assert not torch.cuda.is_initialized() and policy.denied_count == 0
    print(json.dumps(dict(probe='LMDB_MEMORY_ATTRIBUTION_ONLY', status='PASS_READ_ONLY_LMDB_ATTRIBUTION',
        database=str(path), database_bytes=before_stat.st_size, selected_mapping=map_details,
        order_seed=620935, order_count=len(order), order_sha256=order_sha,
        replay_sample_reads=38468, address_identification_buffer_lookups=1, copied_sample_bytes=byte_count,
        snapshots=rows, selected_mapping_gone_after_close=selected_mapping_gone,
        source_size_and_mtime_unchanged=True, source_content_hash_not_recomputed=True,
        raw_LMDB_records_read=True, record_unpickling=False, HuBERT_features_loaded=False,
        models_loaded=0, optimizer_updates=0, backward_or_VJP=0, new_quality_scores=0,
        CUDA_initialized=False, private_training_state_not_reproduced=True,
        IO_denied_events=policy.denied_count)), flush=True)


def owner():
    assert not OUT.exists(), 'One attribution probe; no automatic retry'
    assert not R.LIVE_OWNED_RUNTIME_ENABLED
    plan = R.read_json(ROOT/'logs/c010_pathlib_single_open_CPU_20261106/disabled_owned_runtime_plan_v4.json')
    for row in R.read_json(ROOT/'logs/c010_pathlib_single_open_CPU_20261106/static_readback_v1.json')['sources']:
        R.checked(row)
    R.checked(dict(path=str(ROOT/'assets/c010_windows_mapped_residency_v1.py'),
        bytes=(ROOT/'assets/c010_windows_mapped_residency_v1.py').stat().st_size,
        sha256=hashlib.sha256((ROOT/'assets/c010_windows_mapped_residency_v1.py').read_bytes()).hexdigest()))
    assert plan['training_authorized'] is False
    database = Path(plan['backend_spec']['cache_root'])/'train/bvh_rot_cache_len34_stride10/data.mdb'
    assert database.is_file() and database.stat().st_size == 9770000384
    assert psutil.virtual_memory().available >= 16*(1 << 30), 'Keep original host admission floor'
    started = time.monotonic()
    OUT.mkdir()
    me = psutil.Process()
    nonce = secrets.token_hex(24)
    protocol = dict(scope='LMDB_READ_ONLY_RSS_ATTRIBUTION_NO_MODEL_OR_UPDATES',
        total_seconds=180, worker_seconds=150, cleanup_seconds=15,
        tree_RSS_cap_bytes=12*(1 << 30), minimum_host_available_bytes=4*(1 << 30),
        output_cap_bytes=64 << 20, training_authorized=False)
    protocol_hash = R.digest(protocol)
    for name, value in [('runtime_spec_v1.json', protocol), ('owner_token_v1.json',
                        dict(pid=me.pid, create_time=me.create_time(), protocol_sha256=protocol_hash))]:
        with (OUT/name).open('x', encoding='utf-8') as stream:
            json.dump(value, stream)
    child = pump = sink = None
    known = {}
    peak = 0
    error = None
    cleanup_errors = []
    result = None
    last_print = 0
    try:
        sink = R.BoundedBootstrapSink(OUT/'worker_output_v1.txt', 1 << 20)
        env = R.child_environment(OUT, dict(os.environ, CUDA_VISIBLE_DEVICES='',
            C010_TRAINING_NONCE=nonce, PYTHONDONTWRITEBYTECODE='1'))
        child = subprocess.Popen([sys.executable, '-B', '-X', 'utf8', str(Path(__file__).resolve()), '--worker'],
            cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        pump = R.PipePump(child.stdout, sink)
        pump.start()
        while pump.hello.empty():
            assert time.monotonic() < started+10 and child.poll() is None and pump.error is None
            peak = max(peak, R.observe_tree(child, known))
            time.sleep(.02)
        subject = R.verify_descendant(child, pump.hello.get_nowait())
        known[subject.pid] = subject.create_time()
        manifest = copy.deepcopy(plan['io_manifest_template'])
        manifest.update(execution_enabled=True, training_authorized=False, execution_ready=False,
            output_root=str(OUT), writer_pid=subject.pid, protocol_sha256=protocol_hash,
            read_only_files=[dict(path=str(database), readers=['worker'])], read_only_trees=[], generation_gated_files=[])
        manifest['quotas']['output_bytes'] = 64 << 20
        manifest['quotas']['cache_and_temporary_bytes'] = 32 << 20
        attestation = R.attest(dict(pid=me.pid, create_time=me.create_time()),
            dict(pid=subject.pid, create_time=subject.create_time()), 'worker', nonce, protocol_hash, 'creator')
        child.stdin.write(json.dumps(dict(root=str(OUT), database=str(database), manifest=manifest,
                                         attestation=attestation)).encode()+b'\n')
        child.stdin.flush()
        child.stdin.close()
        while child.poll() is None:
            now = time.monotonic()
            assert now < started+150, 'Read-only attribution deadline'
            peak = max(peak, R.observe_tree(child, known))
            assert psutil.virtual_memory().available >= 4*(1 << 30), 'Host available floor'
            assert pump.error is None, 'Bounded output pump'
            assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) <= 64 << 20
            if now-last_print >= 20:
                print(json.dumps(dict(kind='READ_ONLY_MEMORY_PROBE_PROGRESS', elapsed_seconds=now-started,
                                      sampled_tree_RSS_peak_bytes=peak)), flush=True)
                last_print = now
            time.sleep(.2)
        pump.close()
        assert child.returncode == 0, 'Read-only attribution STOP; no retry'
        for line in (OUT/'worker_output_v1.txt').read_text(encoding='utf-8').splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get('probe') == 'LMDB_MEMORY_ATTRIBUTION_ONLY':
                result = row
        assert result and result['status'] == 'PASS_READ_ONLY_LMDB_ATTRIBUTION'
    except BaseException as exc:
        error = type(exc).__name__+': '+str(exc)
    finally:
        if child is not None:
            for action in (lambda: R.observe_tree(child, known, enforce=False),
                           lambda: R.stop_known(known, min(started+180, time.monotonic()+5)),
                           lambda: child.wait(timeout=5)):
                try:
                    action()
                except BaseException as exc:
                    cleanup_errors.append(type(exc).__name__+': '+str(exc))
        for item in (pump, sink):
            if item is not None:
                try:
                    item.close()
                except BaseException as exc:
                    cleanup_errors.append(type(exc).__name__+': '+str(exc))
        receipt = dict(status='STOP_ATTRIBUTION_NO_RETRY' if error or cleanup_errors else 'PASS_ZERO_UPDATE_LMDB_ATTRIBUTION',
            error=error, cleanup_errors=cleanup_errors, elapsed_seconds=time.monotonic()-started,
            sampled_owned_tree_RSS_peak_bytes=peak, worker_result=result,
            owned_exit_observation=R._owned_exit_observation(known), training_authorized=False,
            optimizer_updates=0, model_calls=0, automatic_retry=False, new_training_attempt_queued=False)
        with (OUT/'owner_result_v1.json').open('x', encoding='utf-8') as stream:
            json.dump(receipt, stream, indent=2)
        print(json.dumps({k:receipt[k] for k in ('status', 'error', 'elapsed_seconds',
            'sampled_owned_tree_RSS_peak_bytes', 'optimizer_updates')}), flush=True)
    assert error is None and not cleanup_errors, 'Attribution STOP; evidence retained'


if __name__ == '__main__':
    if sys.argv[1:] == ['--worker']:
        worker()
    else:
        assert sys.argv[1:] == ['--run-once']
        owner()
