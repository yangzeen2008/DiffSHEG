"""Read only four current predictions and original condition fields on pinned LAN."""
import ast
import gc
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import sys
import time
from types import SimpleNamespace

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'logs/c010_audio_seed_readback_real_LAN_20261108_once_v1'
WORK = ROOT/'.lan-runtime/audio_seed_readback_v1'
CONTEXT = ROOT/'logs/c010_audio_seed_readback_CPU_20261108_v1/plan.json'
START = time.monotonic()


def require(value, message):
    if not value:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save(name, value):
    raw = json.dumps(value, indent=2, allow_nan=False).encode('utf-8')
    require(len(raw) <= 1 << 20, 'Single scalar JSON1MiB')
    with (RUN/name).open('xb') as f:
        f.write(raw)


def main():
    import psutil
    me = psutil.Process()
    plan = json.loads(CONTEXT.read_text(encoding='utf-8'))
    require(plan['role'] == 'existing_E9_audio_seed_CPU_once', 'Exact role')
    require(sys.version_info[:3] == (3, 9, 13) and Path(sys.base_prefix).resolve() == Path(plan['runtime_base_prefix']).resolve(), 'Private Python identity')
    require(plan['remaining_wall_seconds'] == 60 and plan['owner_wall_seconds'] == 90, 'Frozen60/90 bounds')
    RUN.mkdir(exist_ok=False)
    identity = dict(pid=me.pid, create_time=me.create_time())
    save('claim.json', dict(identity=identity, nonce=plan['nonce']))
    allowed = {str(Path(e['path']).resolve()) for e in plan['input_bindings']}
    outputs = {'preflight_cpu.json', 'pairing.json', 'analysis.json', 'input_final_SHA.json', 'result.json', 'STOP.json'}
    base = Path(sys.base_prefix).resolve()

    def audit(event, args):
        if event in ('subprocess.Popen', 'os.system', 'os.fork', 'os.posix_spawn', 'socket.connect', 'socket.bind'):
            raise PermissionError('CPU reader cannot spawn/connect')
        if event == 'import' and str(args[0]).split('.')[0] in ('torch', 'models', 'trainers'):
            raise PermissionError('No neural imports')
        if event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        p = Path(os.fsdecode(args[0])).resolve()
        mode, flags = args[1] or '', args[2]
        writing = any(c in str(mode) for c in 'wax+') or bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
        if writing:
            require(p.parent == RUN and p.name in outputs, 'Only current named scalar output writable')
        elif p.is_relative_to(ROOT):
            library = p.is_relative_to(ROOT/'.venv') or p.is_relative_to(base/'Lib') or p.is_relative_to(base/'DLLs') or p == base/'python39.zip'
            require(str(p) in allowed or p == CONTEXT or p == WORK/'monitor_ready.json' or library, 'Unbound project read: '+str(p))
    sys.addaudithook(audit)
    peak = 0
    reads = []
    decoded_bytes = 0
    np = host = flags = restoration = None
    error = None
    pairing = {}
    rows = []
    final_hashes = []

    def check():
        nonlocal peak
        peak = max(peak, me.memory_info().rss)
        require(time.monotonic()-START < 60, 'Worker60 deadline')
        require(peak <= 2 << 30 and not me.children(recursive=True), 'CPU tree2GiB/no child')
        require(sum(p.stat().st_size for p in RUN.iterdir() if p.is_file()) <= 2 << 20, 'Scalar output2MiB')

    def original_function(path, name, ns):
        tree = ast.parse(Path(path).read_text(encoding='utf-8'))
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
        require(len(nodes) == 1 and not nodes[0].decorator_list, 'Unique original hash function')
        exec(compile(ast.Module(body=nodes, type_ignores=[]), '<original-hash-only>', 'exec'), ns)
        return ns[name]

    def decode(z, name, file):
        nonlocal decoded_bytes
        reads.append(dict(path=str(file), member=name, completed=False))
        value = z[name].copy()
        reads[-1].update(completed=True, shape=list(value.shape), dtype=value.dtype.str, bytes=value.nbytes)
        decoded_bytes += value.nbytes
        require(decoded_bytes <= 32 << 20 and value.dtype != object, 'Decoded input32MiB/no object')
        return value

    try:
        while not (WORK/'monitor_ready.json').exists():
            require(time.monotonic()-START < 10, 'Current owner registration')
            time.sleep(.02)
        attach = json.loads((WORK/'monitor_ready.json').read_text())
        require(attach['pid'] == me.pid and attach['nonce'] == plan['nonce'], 'Current monitor identity')
        check()
        resource = dict(available_RAM_bytes=psutil.virtual_memory().available, available_disk_bytes=psutil.disk_usage(str(ROOT)).free)
        save('preflight_cpu.json', resource)
        require(resource['available_RAM_bytes'] >= 4 << 30 and resource['available_disk_bytes'] >= 16 << 30, 'CPU RAM4GiB/disk16GiB')
        require(sum(e['bytes'] for e in plan['input_bindings']) <= 32 << 20, 'Bound input32MiB')
        for e in plan['input_bindings']:
            check()
            p = Path(e['path'])
            require(p.resolve() == p and not p.is_symlink() and p.stat().st_size == e['bytes'] and sha(p) == e['sha256'], 'Input SHA/size/path: '+str(p))
        with Path(plan['payloads']['generation_complete']['path']).open('r', encoding='utf-8') as f:
            complete = json.load(f)
        receipts = complete['receipts']
        require(len(receipts) == 30, 'Original all30 barrier')
        selected = {}
        for a, start in enumerate((0, 1000)):
            for s, seed in enumerate((1234, 4321)):
                case = 'val_chain_%05d_seed_%d' % (start, seed)
                matches = [x for x in receipts if x['case_id'] == case and x['track'] == 'E9']
                require(len(matches) == 1, 'Unique current E9 receipt')
                x = matches[0]
                require(x['status'] == 'GENERATION_COMPLETE' and x['frames'] == 60 and x['split'] == 'val' and x['mode'] == 'cold_self_history' and x['label_payload_reads'] == 0, 'Original generation policy')
                require(x['cache_id'] == '95337d7cf22c4b16b4a7c3906ad40658', 'Fixed val cache')
                expected = plan['payloads']['prediction_captures'][a*2+s]
                require(Path(expected['path']).parent.name == 'captures' and Path(expected['path']).name == case+'_E9.npz', 'Exact captures role not scoring_inputs')
                require(x['file']['sha256'] == expected['sha256'] and x['file']['bytes'] == expected['bytes'], 'Receipt prediction binding')
                selected[a, s] = x
        noise_pairs = []
        for s in range(2):
            same = selected[0, s]['noise_sha256'] == selected[1, s]['noise_sha256']
            noise_pairs.append(dict(seed=(1234, 4321)[s], same=same, hashes=[selected[a, s]['noise_sha256'] for a in range(2)]))
        pairing['noise_pairs'] = noise_pairs
        require(all(x['same'] for x in noise_pairs), 'INCONCLUSIVE_NOT_PAIRED_AUDIO_COUNTERFACTUAL: actual noise mismatch')
        import numpy as numpy
        np = numpy
        host = (random.getstate(), np.random.get_state())
        flags = np.geterr()
        ns = dict(hashlib=hashlib, json=json)
        digest = original_function(plan['prepare_source'], 'digest', ns)
        ns['C'] = SimpleNamespace(digest=digest)
        array_hash = original_function(plan['backend_source'], 'array_hash', ns)
        hns = {'__name__': 'current_bound_algebra'}
        exec(compile(Path(plan['helper_source']).read_text(encoding='utf-8'), '<current-bound-algebra>', 'exec'), hns)
        fp = Path(plan['payloads']['generation_features']['path'])
        with np.load(fp, allow_pickle=False) as z:
            require(set(z.files) == {'indices', 'id', 'aud_feat', 'pretrain_aud_feat'}, 'Separated original condition fields only')
            package = {name: decode(z, name, fp) for name in ('indices', 'id', 'aud_feat', 'pretrain_aud_feat')}
        require(package['indices'].dtype == np.int64 and package['indices'].shape == (100,) and len(set(package['indices'].tolist())) == 100, 'Unique original100 indices')
        for name, shape, dtype in (('id', (100, 1), np.int32), ('aud_feat', (100, 34, 128), np.float32), ('pretrain_aud_feat', (100, 34, 1024), np.float32)):
            require(package[name].shape == shape and package[name].dtype == dtype and np.isfinite(package[name]).all(), 'Original condition schema: '+name)
        idx = {int(v): i for i, v in enumerate(package['indices'])}
        conditions = []
        for a, start in enumerate((0, 1000)):
            indices = list(range(start, start+4))
            positions = [idx[i] for i in indices]
            x = {name: package[name][positions].copy() for name in ('id', 'aud_feat', 'pretrain_aud_feat')}
            x['indices'] = np.asarray(indices, dtype=np.int64)
            require((x['id'] == x['id'][0]).all(), 'Same person over four windows')
            actual = digest({k: array_hash(v) for k, v in sorted(x.items())})
            require(all(selected[a, s]['conditions_sha256'] == actual for s in range(2)), 'Actual decoded original conditions hash')
            conditions.append(x)
        require(np.array_equal(conditions[0]['id'], conditions[1]['id']) and 0 <= int(conditions[0]['id'][0, 0]) < 30, 'INCONCLUSIVE_NOT_PAIRED_AUDIO_COUNTERFACTUAL: person mismatch')
        changes = {name: dict(equal=bool(np.array_equal(conditions[0][name], conditions[1][name])), hashes=[array_hash(x[name]) for x in conditions]) for name in ('aud_feat', 'pretrain_aud_feat')}
        require(not all(x['equal'] for x in changes.values()), 'INCONCLUSIVE_NOT_PAIRED_AUDIO_COUNTERFACTUAL: no audio contrast')
        pairing.update(status='PAIRED_JOINT_AUDIO_TOTAL_EFFECT_ONLY', person_id=int(conditions[0]['id'][0, 0]), audio_fields=changes, original_conditions_hash_verified=True)
        save('pairing.json', pairing)
        values = []
        for a in range(2):
            row = []
            for s in range(2):
                check()
                e = plan['payloads']['prediction_captures'][a*2+s]
                with np.load(e['path'], allow_pickle=False) as z:
                    require(z.files == ['prediction'], 'Only prediction member')
                    y = decode(z, 'prediction', e['path'])
                require(y.shape == (60, 192) and y.dtype == np.float32 and np.isfinite(y).all(), 'Original finite FP32 prediction')
                require(array_hash(y) == selected[a, s]['committed_sha256'], 'Original committed prediction bytes')
                row.append(y)
            values.append(row)
        rows = hns['decompose'](np, np.stack(values))
        save('analysis.json', dict(status='FINITE_AUDIO_SEED_COORDINATE_DECOMPOSITION_NOT_QUALITY', rows=rows,
            boundary='Two sources and two seeds, normalized output coordinates; not population variance, physical quality or semantic correctness.'))
        check()
    except BaseException as exc:
        error = repr(exc)
    finally:
        if host is not None:
            try:
                random.setstate(host[0]); np.random.set_state(host[1]); np.seterr(**flags)
                restoration = dict(RNG=random.getstate() == host[0] and pickle.dumps(np.random.get_state(), protocol=4) == pickle.dumps(host[1], protocol=4), numpy_error_flags=np.geterr() == flags)
                require(all(restoration.values()), 'CPU state restoration')
            except BaseException as exc:
                error = (error or '') + ' RESTORATION '+repr(exc)
        try:
            for e in plan['input_bindings']:
                final_hashes.append(dict(path=e['path'], match=Path(e['path']).stat().st_size == e['bytes'] and sha(e['path']) == e['sha256']))
            require(all(e['match'] for e in final_hashes), 'Final input SHA unchanged')
            save('input_final_SHA.json', dict(files=final_hashes, match=True))
        except BaseException as exc:
            error = (error or '') + ' FINAL_SHA '+repr(exc)
        gc.collect()
        elapsed = time.monotonic()-START
        if elapsed >= 60 and error is None:
            error = 'Worker60 terminal deadline'
        report = dict(status='COMPLETE_EXISTING_AUDIO_SEED_CPU_NOT_QUALITY' if error is None else 'STOP_NO_AUTOMATIC_RETRY', error=error,
            identity=identity, nonce=plan['nonce'], pairing=pairing, decoded_members=reads, decoded_bytes=decoded_bytes, groups_completed=len(rows),
            state_restoration=restoration, max_RSS_bytes=peak, elapsed_seconds=elapsed, model_calls=0, GPU_calls=0, VJP=0, updates=0,
            generation=0, quality_scores=0, historical_neural_RNG_flags='UNKNOWN_PRESERVED')
        save('result.json' if error is None else 'STOP.json', report)
    if error:
        raise RuntimeError(error)
    print(json.dumps(dict(status=report['status'], identity=identity, groups=len(rows))), flush=True)


if __name__ == '__main__':
    main()
