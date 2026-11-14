"""One metadata-only regression check under the actual installed owned IO.

No model, optimizer, numerical library, checkpoint load, generation or score.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time
import types

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import psutil
from assets import c010_owned_runtime_control_v5 as R

OUT = ROOT/'logs/c010_endpoint_publication_CPU_20261106_v1'
CLOSURE = ROOT/'logs/c010_auxiliary_pair_launch_20261106_single_v4/activation_consumption_v1.json'


def worker():
    sys.stdout.buffer.write(R.PREFIX+json.dumps(dict(kind='HELLO', **R.current_identity())).encode()+b'\n')
    sys.stdout.buffer.flush()
    raw = sys.stdin.buffer.readline((1 << 20)+1)
    assert len(raw) <= 1 << 20 and raw.endswith(b'\n')
    grant = json.loads(raw)
    assert Path(grant['root']).resolve() == OUT.resolve() and not R.LIVE_OWNED_RUNTIME_ENABLED
    policy = R.RuntimeIO(OUT, grant['manifest'], role='worker')
    policy.install(grant['attestation'])
    from assets.c010_owned_backend_v6 import OwnedBackend
    from assets.c010_owned_backend_v5 import OwnedBackend as Previous
    # Only the publisher is exercised; no backend constructor or run method.
    obj = types.SimpleNamespace(out=OUT.resolve(), context=types.SimpleNamespace(io=policy))
    endpoints = R.read_json(CLOSURE)['last_clean_endpoints']
    checks = []
    def denied(label, function, expected):
        try:
            function()
        except (RuntimeError, FileExistsError) as exc:
            assert expected in str(exc), (label, str(exc))
            checks.append(dict(check=label, result='DENIED_AS_EXPECTED', error=str(exc)))
        else:
            raise AssertionError(label+' unexpectedly succeeded')
    denied('v5_existing_root_mkdir_reproduction',
           lambda: Previous._save_json(obj, 'endpoints.json', endpoints), 'Unknown output directory')
    OwnedBackend._save_json(obj, 'endpoints.json', endpoints)
    assert R.read_json(OUT/'endpoints.json') == endpoints
    checks.append(dict(check='v6_root_endpoint_publication', result='PASS'))
    OwnedBackend._save_json(obj, 'A_nine/parent_restoration.json', dict(metadata_probe_only=True))
    checks.append(dict(check='v6_declared_nested_publication', result='PASS'))
    before = hashlib.sha256((OUT/'endpoints.json').read_bytes()).hexdigest()
    denied('overwrite_remains_blocked', lambda: OwnedBackend._save_json(obj, 'endpoints.json', {}), 'Published/read-only')
    assert hashlib.sha256((OUT/'endpoints.json').read_bytes()).hexdigest() == before
    denied('unknown_root_output_remains_blocked', lambda: OwnedBackend._save_json(obj, 'unknown.json', {}), 'Unknown output path')
    denied('path_escape_remains_blocked', lambda: OwnedBackend._save_json(obj, '../c010_endpoint_escape.json', {}), 'Owned JSON boundary')
    assert not (OUT/'unknown.json').exists()
    assert not any(k.split('.')[0] in ('torch', 'numpy', 'models', 'trainers', 'datasets') for k in sys.modules)
    policy.inventory(force=True)
    print(json.dumps(dict(probe='ENDPOINT_PUBLICATION_CPU_ONLY', status='PASS', checks=checks,
        endpoint_metadata_sha256=before, installed_IO_snapshot=policy.snapshot(),
        model_calls=0, optimizer_updates=0, checkpoint_loads=0, generation_calls=0,
        new_quality_scores=0, numerical_libraries_imported=False)), flush=True)


def owner():
    assert not OUT.exists(), 'Single CPU check; preserve existing receipt and do not retry'
    OUT.mkdir()
    started = time.monotonic()
    plan = R.read_json(ROOT/'logs/c010_lmdb_mapping_integration_CPU_20261106/disabled_owned_runtime_plan_v5.json')
    nonce = secrets.token_hex(24)
    protocol = dict(scope='ROOT_ENDPOINT_JSON_METADATA_ONLY', total_seconds=30,
        training_authorized=False, checkpoint_loads=0, model_calls=0, automatic_retry=False)
    protocol_hash = R.digest(protocol)
    me = R.current_identity()
    for name, value in [('runtime_spec_v1.json', protocol), ('owner_token_v1.json', me)]:
        with (OUT/name).open('x', encoding='utf-8') as stream:
            json.dump(value, stream)
    child = pump = sink = None
    known = {}
    peak = 0
    error = None
    cleanup_errors = []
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
            assert time.monotonic() < started+10 and child.poll() is None and pump.error is None
            peak = max(peak, R.observe_tree(child, known))
            time.sleep(.02)
        subject = R.verify_descendant(child, pump.hello.get_nowait())
        known[subject.pid] = subject.create_time()
        manifest = copy.deepcopy(plan['io_manifest_template'])
        manifest.update(execution_enabled=True, training_authorized=False, execution_ready=False,
            output_root=str(OUT), writer_pid=subject.pid, protocol_sha256=protocol_hash,
            read_only_files=[dict(R.binding(CLOSURE), readers=['worker'])],
            read_only_trees=[], generation_gated_files=[])
        manifest['quotas']['output_bytes'] = 16 << 20
        manifest['quotas']['cache_and_temporary_bytes'] = 4 << 20
        attestation = R.attest(me, dict(pid=subject.pid, create_time=subject.create_time()),
            'worker', nonce, protocol_hash, 'creator')
        child.stdin.write(json.dumps(dict(root=str(OUT), manifest=manifest, attestation=attestation)).encode()+b'\n')
        child.stdin.flush()
        child.stdin.close()
        while child.poll() is None:
            assert time.monotonic() < started+20 and pump.error is None, 'CPU publication deadline/pump'
            peak = max(peak, R.observe_tree(child, known))
            assert peak < 512 << 20, 'Metadata-only process tree RSS cap'
            time.sleep(.05)
        pump.close()
        assert child.returncode == 0, 'Metadata publication CPU STOP; no retry'
        for line in (OUT/'worker_output_v1.txt').read_text('utf-8').splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get('probe') == 'ENDPOINT_PUBLICATION_CPU_ONLY':
                result = row
        assert result and result['status'] == 'PASS'
    except BaseException as exc:
        error = type(exc).__name__+': '+str(exc)
    finally:
        if child is not None:
            for action in (lambda: R.observe_tree(child, known, enforce=False),
                           lambda: R.stop_known(known, min(started+27, time.monotonic()+3)),
                           lambda: child.wait(timeout=3)):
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
        receipt = dict(status='STOP_NO_RETRY' if error or cleanup_errors else 'PASS_METADATA_ONLY_PUBLICATION',
            error=error, cleanup_errors=cleanup_errors, elapsed_seconds=time.monotonic()-started,
            sampled_owned_tree_RSS_peak_bytes=peak, worker_result=result, owned_exit_observation=exits,
            optimizer_updates=0, model_calls=0, checkpoint_loads=0, automatic_retry=False)
        with (OUT/'owner_result_v1.json').open('x', encoding='utf-8') as stream:
            json.dump(receipt, stream, indent=2)
        print(json.dumps({k: receipt[k] for k in ('status', 'error', 'elapsed_seconds', 'sampled_owned_tree_RSS_peak_bytes')}))
    assert error is None and not cleanup_errors and exits['all_recorded_owned_identities_exited']


if __name__ == '__main__':
    if sys.argv[1:] == ['--worker']:
        worker()
    else:
        assert sys.argv[1:] == ['--run-once']
        owner()
