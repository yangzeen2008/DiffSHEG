"""Read fixed four outputs; relative-log DC/centered and original temporal math."""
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
RUN = ROOT/'logs/c010_static_dynamic_response_real_LAN_20261108_once_v1'
WORK = ROOT/'.lan-runtime/static_dynamic_response_v1'
CONTEXT = ROOT/'logs/c010_static_dynamic_response_CPU_20261108_v1/plan.json'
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
    require(plan['role'] == 'existing_E9_static_dynamic_response_CPU_once', 'Exact role')
    require(sys.version_info[:3] == (3, 9, 13) and Path(sys.base_prefix).resolve() == Path(plan['runtime_base_prefix']).resolve(), 'Private Python identity')
    require(plan['remaining_wall_seconds'] == 90 and plan['owner_wall_seconds'] == 120, 'Frozen90/120 bounds')
    RUN.mkdir(exist_ok=False)
    identity = dict(pid=me.pid, create_time=me.create_time())
    save('claim.json', dict(identity=identity, nonce=plan['nonce']))
    allowed = {str(Path(e['path']).resolve()) for e in plan['input_bindings']}
    outputs = {'preflight_cpu.json', 'math_control.json', 'pairing.json', 'analysis.json', 'input_final_SHA.json', 'result.json', 'STOP.json'}
    base = Path(sys.base_prefix).resolve()

    def audit(event, args):
        if event in ('subprocess.Popen', 'os.system', 'os.fork', 'os.posix_spawn', 'socket.connect', 'socket.bind'):
            raise PermissionError('CPU reader cannot spawn/connect')
        if event == 'import' and str(args[0]).split('.')[0] in ('models', 'trainers'):
            raise PermissionError('No model/trainer imports')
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
    np = torch = host = flags = restoration = None
    torch_host = torch_flags = None
    error = None
    pairing = {}
    rows = []
    final_hashes = []

    def check():
        nonlocal peak
        peak = max(peak, me.memory_info().rss)
        require(time.monotonic()-START < 90, 'Worker90 deadline')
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
        proof = json.loads(Path(plan['pairing_proof']['path']).read_text(encoding='utf-8'))
        require(proof['status'] == 'PAIRED_JOINT_AUDIO_TOTAL_EFFECT_ONLY' and proof['original_conditions_hash_verified']
                and proof['person_id'] == 0 and all(x['same'] for x in proof['noise_pairs'])
                and all(not x['equal'] for x in proof['audio_fields'].values()), 'Certified prior exact pairing')
        pairing = dict(status='REUSED_MATCHED_PAIRING_SHA_NOT_NEW_CONDITION_READ',
                       proof_sha256=plan['pairing_proof']['sha256'], person_id=proof['person_id'])
        save('pairing.json', pairing)
        import numpy as numpy
        import torch as pytorch
        np, torch = numpy, pytorch
        host = (random.getstate(), np.random.get_state())
        flags = np.geterr()
        torch_host = torch.get_rng_state().clone()
        torch_flags = dict(grad=torch.is_grad_enabled(), threads=torch.get_num_threads(),
                           interop=torch.get_num_interop_threads(), default_dtype=str(torch.get_default_dtype()))
        require(not torch.cuda.is_initialized(), 'CPU only at import')
        def forbidden(*args, **kwargs):
            raise RuntimeError('Forbidden model/load/optimizer/backward/CUDA operation')
        torch.load = torch.save = torch.autograd.grad = forbidden
        torch.Tensor.backward = torch.nn.Module.__init__ = torch.optim.Optimizer.__init__ = forbidden
        torch.cuda._lazy_init = forbidden
        torch.set_num_threads(1)
        torch.set_grad_enabled(False)
        hns = {'__name__': 'current_bound_physical_algebra'}
        exec(compile(Path(plan['helper_source']).read_text(encoding='utf-8'), '<bound-physical-helper>', 'exec'), hns)
        ns = hns['load_math'](torch, plan['math_sources'])
        # New data-free DC identity and temporal-order controls only.
        z = torch.zeros((1, 60, 192), dtype=torch.float64)
        u = z.clone()
        index = torch.arange(60, dtype=torch.float64)-29.5
        u[..., :141].reshape(1, 60, 47, 3)[..., 0] = (.2+.001*index)[None, :, None]
        u[..., 141:] = (.1+.002*index)[None, :, None]
        synthetic_stats = dict(mean_axis_angle=np.zeros(141), std_axis_angle=np.ones(141),
                               face_mean=np.zeros(51), face_std=np.ones(51))
        linear = hns['analyze_pair'](ns, z, u, synthetic_stats)
        expected_centered = .001**2*(60**2-1)/12
        for d in linear['decomposition']['gesture'].values():
            require(abs(d['DC_mean_square']-.04)<1e-12 and abs(d['centered_mean_square']-expected_centered)<1e-12, 'Synthetic DC identity')
        for m in linear['temporal']:
            expected = (.015 if m['kind']=='gesture' else .03) if m['derivative_order']==1 else 0.
            require(abs(m['RMS']-expected)<1e-9, 'Synthetic linear temporal order/support')
        zero = hns['decomposition'](z[..., :141].reshape(1,60,47,3), True)
        require(zero['total_mean_square']==0 and zero['DC_fraction'] is None, 'Zero denominator remains null')
        time_grid = torch.arange(60,dtype=torch.float64)/15
        u.zero_()
        u[..., :141].reshape(1,60,47,3)[..., 0] = (.02*time_grid.square())[None,:,None]
        u[..., 141:] = (.03*time_grid**3)[None,:,None]
        polynomial = hns['analyze_pair'](ns, z, u, synthetic_stats)
        for m in polynomial['temporal']:
            if m['kind']=='gesture' and m['derivative_order']==2:
                require(abs(m['RMS']-.04)<1e-9, 'Quadratic angular acceleration')
            if m['kind']=='gesture' and m['derivative_order']==3:
                require(m['RMS']<1e-9, 'Quadratic angular jerk')
            if m['kind']=='face' and m['derivative_order']==3:
                require(abs(m['RMS']-.18)<1e-9, 'Cubic face jerk')
        save('math_control.json', dict(status='PASS_NEW_FIXED_SYNTHETIC_DC_TEMPORAL_NOT_QUALITY',
            linear_expected_gesture_DC=.04, linear_expected_gesture_centered=expected_centered,
            polynomial_gesture_acceleration=.04, polynomial_face_jerk=.18, zero_fraction=None,
            support_lengths=[59,58,57]))
        stats = {}
        for name, e in plan['stats'].items():
            with Path(e['path']).open('rb') as f:
                value = np.load(f, allow_pickle=False)
            reads.append(dict(path=e['path'], member='npy', completed=True, shape=list(value.shape),
                              dtype=value.dtype.str, bytes=value.nbytes))
            decoded_bytes += value.nbytes
            count = 141 if 'axis_angle' in name else 51
            require(value.shape == (count,) and value.dtype.kind == 'f' and value.dtype.itemsize in (4, 8)
                    and np.isfinite(value).all(), 'Exact normalization schema')
            stats[name] = value
        values = []
        for e in plan['captures']:
            check()
            require(Path(e['path']).parent.name == 'captures', 'Never scoring_inputs')
            with np.load(e['path'], allow_pickle=False) as zf:
                require(zf.files == ['prediction'], 'Prediction only')
                y = decode(zf, 'prediction', e['path'])
            require(y.shape == (60, 192) and y.dtype == np.float32 and np.isfinite(y).all(), 'Original finite FP32 prediction')
            values.append(torch.from_numpy(y.astype(np.float64))[None])
        require(decoded_bytes <= 32 << 20, 'Decoded input32MiB')
        pairs = [('source', 0, 2), ('source', 1, 3), ('seed', 0, 1), ('seed', 2, 3)]
        for contrast, a, b in pairs:
            check()
            rows.append(dict(contrast=contrast, first=Path(plan['captures'][a]['path']).name,
                             second=Path(plan['captures'][b]['path']).name,
                             measurements=hns['analyze_pair'](ns, values[a], values[b], stats)))
        summaries = hns['summarize'](rows)
        save('analysis.json', dict(status='FIXED_STATIC_DYNAMIC_PAIR_RESPONSES_NOT_QUALITY', rows=rows, summaries=summaries,
            source_math='Original _physical/_groups/_rotation_log/_temporal; fixed per-joint DC/centered identity',
            boundary='Relative principal-log DC is coordinate diagnostic, not intrinsic SO3 variance. Temporal derivatives are original noncovariant body components. No GT quality, semantic correctness, jitter-cause fraction or population inference.'))
        check()
    except BaseException as exc:
        error = repr(exc)
    finally:
        if host is not None:
            try:
                random.setstate(host[0]); np.random.set_state(host[1]); np.seterr(**flags)
                restoration = dict(RNG=random.getstate() == host[0] and pickle.dumps(np.random.get_state(), protocol=4) == pickle.dumps(host[1], protocol=4), numpy_error_flags=np.geterr() == flags)
                if torch_host is not None:
                    torch.set_rng_state(torch_host)
                    torch.set_grad_enabled(torch_flags['grad'])
                    torch.set_num_threads(torch_flags['threads'])
                    restoration.update(torch_CPU_RNG=torch.equal(torch.get_rng_state(), torch_host),
                        torch_grad=torch.is_grad_enabled() == torch_flags['grad'],
                        torch_threads=torch.get_num_threads() == torch_flags['threads'],
                        torch_interop=torch.get_num_interop_threads() == torch_flags['interop'],
                        torch_default_dtype=str(torch.get_default_dtype()) == torch_flags['default_dtype'],
                        CUDA_uninitialized=not torch.cuda.is_initialized())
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
        if elapsed >= 90 and error is None:
            error = 'Worker90 terminal deadline'
        report = dict(status='COMPLETE_EXISTING_STATIC_DYNAMIC_RESPONSE_CPU_NOT_QUALITY' if error is None else 'STOP_NO_AUTOMATIC_RETRY', error=error,
            identity=identity, nonce=plan['nonce'], pairing=pairing, decoded_members=reads, decoded_bytes=decoded_bytes, groups_completed=len(rows),
            state_restoration=restoration, max_RSS_bytes=peak, elapsed_seconds=elapsed, model_calls=0, GPU_calls=0, VJP=0, updates=0,
            generation=0, quality_scores=0, historical_neural_RNG_flags='UNKNOWN_PRESERVED')
        save('result.json' if error is None else 'STOP.json', report)
    if error:
        raise RuntimeError(error)
    print(json.dumps(dict(status=report['status'], identity=identity, groups=len(rows))), flush=True)


if __name__ == '__main__':
    main()
