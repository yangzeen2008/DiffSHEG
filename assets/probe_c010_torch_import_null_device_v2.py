"""One owned import-only probe under the disabled v3 IO policy; no training."""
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
from assets import c010_owned_runtime_control_v3 as R

OUT = ROOT/'logs/c010_torch_import_null_device_probe_20261106_v2'


def worker():
    sys.stdout.buffer.write(R.PREFIX+json.dumps(dict(kind='HELLO', **R.current_identity())).encode()+b'\n')
    sys.stdout.buffer.flush()
    raw = sys.stdin.buffer.readline((1 << 20) + 1)
    assert len(raw) <= 1 << 20 and raw.endswith(b'\n')
    grant = json.loads(raw)
    assert Path(grant['root']).resolve() == OUT.resolve()
    assert not R.LIVE_OWNED_RUNTIME_ENABLED
    assert not any(k.split('.')[0] in ('torch', 'numpy', 'models', 'trainers', 'datasets') for k in sys.modules)
    policy = R.RuntimeIO(OUT, grant['manifest'], role='worker')
    policy.install(grant['attestation'])

    def forbid_research_imports(event, args):
        if event == 'import' and args[0].split('.')[0] in ('models', 'trainers', 'datasets', 'runner'):
            raise RuntimeError('Import-only probe cannot import research actors')

    sys.addaudithook(forbid_research_imports)
    started = time.monotonic()
    import torch
    assert not torch.cuda.is_initialized(), 'Import-only probe must not initialize CUDA'
    assert not policy.payload_opens and policy.denied_count == 0
    assert not any(k.split('.')[0] in ('models', 'trainers', 'datasets') for k in sys.modules)
    print(json.dumps(dict(probe='TORCH_IMPORT_ONLY', status='PASS_TORCH_IMPORT_UNDER_V3_IO',
        torch_version=torch.__version__, import_elapsed_seconds=time.monotonic()-started,
        CUDA_initialized=False, research_payload_reads=0, research_model_imports=0,
        model_calls=0, optimizer_updates=0, sampling_calls=0, new_scores=0,
        IO_snapshot=policy.snapshot())), flush=True)


def owner():
    assert not OUT.exists(), 'One import probe; preserve any STOP, no automatic retry'
    assert not R.LIVE_OWNED_RUNTIME_ENABLED
    review = R.read_json(ROOT/'logs/c010_windows_null_device_CPU_20261106/static_readback_v1.json')
    for row in review['sources'] + review['preserved_sources']:
        R.checked(row)
    plan = R.read_json(ROOT/'logs/c010_windows_null_device_CPU_20261106/disabled_owned_runtime_plan_v3.json')
    assert plan['training_authorized'] is False
    started = time.monotonic()
    OUT.mkdir()
    me = psutil.Process()
    nonce = secrets.token_hex(24)
    proto = dict(scope='ONE_TORCH_IMPORT_ONLY_NO_NEURAL_WORK', total_seconds=60,
                 worker_seconds=45, cleanup_seconds=10, sampled_tree_RSS_cap_bytes=2 << 30,
                 output_cap_bytes=64 << 20, training_authorized=False)
    protocol_hash = R.digest(proto)
    for name, value in [('runtime_spec_v1.json', proto), ('owner_token_v1.json',
                        dict(pid=me.pid, create_time=me.create_time(), protocol_sha256=protocol_hash))]:
        with (OUT/name).open('x', encoding='utf-8') as stream:
            json.dump(value, stream)
    child = pump = sink = None
    known = {}
    error = None
    cleanup_errors = []
    peak = 0
    result = None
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
            assert time.monotonic() < started+10 and child.poll() is None and pump.error is None, 'Bounded existing identity handshake'
            peak = max(peak, R.observe_tree(child, known, enforce=False))
            time.sleep(.02)
        subject = R.verify_descendant(child, pump.hello.get_nowait())
        known[subject.pid] = subject.create_time()
        manifest = copy.deepcopy(plan['io_manifest_template'])
        manifest.update(execution_enabled=True, training_authorized=False, execution_ready=False,
            output_root=str(OUT), writer_pid=subject.pid, protocol_sha256=protocol_hash,
            read_only_files=[], read_only_trees=[], generation_gated_files=[])
        manifest['quotas']['output_bytes'] = 64 << 20
        manifest['quotas']['cache_and_temporary_bytes'] = 32 << 20
        attestation = R.attest(dict(pid=me.pid, create_time=me.create_time()),
            dict(pid=subject.pid, create_time=subject.create_time()), 'worker', nonce, protocol_hash, 'creator')
        grant = dict(root=str(OUT), manifest=manifest, attestation=attestation)
        child.stdin.write(json.dumps(grant).encode()+b'\n')
        child.stdin.flush()
        child.stdin.close()
        while child.poll() is None:
            assert time.monotonic() < started+45, 'Import probe deadline'
            peak = max(peak, R.observe_tree(child, known, enforce=False))
            assert peak <= 2 << 30, 'Import probe sampled RSS cap'
            assert pump.error is None, 'Bounded import output pump'
            size = sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())
            assert size <= 64 << 20, 'Import probe output cap'
            time.sleep(.1)
        pump.close()
        assert child.returncode == 0, 'Import probe STOP; no retry'
        for line in (OUT/'worker_output_v1.txt').read_text(encoding='utf-8').splitlines():
            try:
                item = json.loads(line)
            except ValueError:
                continue
            if item.get('probe') == 'TORCH_IMPORT_ONLY':
                result = item
        assert result and result['status'] == 'PASS_TORCH_IMPORT_UNDER_V3_IO'
    except BaseException as exc:
        error = type(exc).__name__+': '+str(exc)
    finally:
        if child is not None:
            for action in (lambda: R.observe_tree(child, known, enforce=False),
                           lambda: R.stop_known(known, min(started+60, time.monotonic()+5)),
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
        exits = R._owned_exit_observation(known)
        receipt = dict(status='STOP_IMPORT_PROBE_NO_RETRY' if error or cleanup_errors else 'PASS_OWNED_TORCH_IMPORT_ONLY',
            error=error, cleanup_errors=cleanup_errors, elapsed_seconds=time.monotonic()-started,
            sampled_owned_tree_RSS_peak_bytes=peak, worker_returncode=None if child is None else child.returncode,
            owned_exit_observation=exits, worker_result=result, training_authorized=False,
            research_owner_launches=0, training_actor_launches=0, import_probe_worker_launches=int(child is not None),
            model_calls=0, optimizer_updates=0, automatic_retry=False, new_training_attempt_queued=False)
        with (OUT/'owner_result_v1.json').open('x', encoding='utf-8') as stream:
            json.dump(receipt, stream, indent=2)
        print(json.dumps({k:receipt[k] for k in ('status','error','elapsed_seconds','worker_returncode',
            'sampled_owned_tree_RSS_peak_bytes','model_calls','optimizer_updates')}), flush=True)
    assert error is None and not cleanup_errors, 'Import probe STOP; preserve evidence'


if __name__ == '__main__':
    if sys.argv[1:] == ['--worker']:
        worker()
    else:
        assert sys.argv[1:] == ['--run-once']
        owner()
