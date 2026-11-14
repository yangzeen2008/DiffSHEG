"""Bound E163 saved-primal CPU output VJPs; no network, checkpoint or GPU."""
from __future__ import annotations

import argparse
import builtins
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import secrets
import subprocess
import sys
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_REL = 'bvh_output/root_motion_validation/principal_v5_temporalA/rollout_component_diagnostic_v1/protocol.json'
MANIFEST_REL = 'logs/rollout_component_diagnostic_remote_20261011/collected_v1/run/component_evidence/component_manifest.json'
PROTOCOL_SHA = '2b651b181f1b9988dae8a5960345e0f7f437c9452b16325de820dc00c496101c'
MANIFEST_SHA = '20d78d7af9d5ba59a860822a0a31392dcbc0691aee94363f58566faff200a988'
INPUT_SHA = 'd659d15d0357f58c7c57263ef78d524366bd26f0ad5246e76ef5dcdfd6cd996d'
PAIRED_SHA = '629c04815416f4b417cc69b6cc9b164bb47935de21a9671e74e14c9ee647cb72'
BASE_E162_SHA = 'a5eeeb7766b7b7138f4579269e64dbcb1346d635fcfeeb633ecd0f5e6b3f4ce9'
BASE_E161_SHA = 'ca716ee4ad7b847f6f404b0b936559ae3a71930ca41b4383483c7f4c2ab12da2'
COMPONENTS = ('gesture_pose', 'gesture_velocity', 'gesture_acceleration', 'gesture_jerk',
              'face_reconstruction', 'face_velocity', 'face_acceleration', 'face_jerk')
USED_SOURCES = ('utils/rollout_objectives.py', 'datasets/rotation_converter.py',
                'datasets/beat_bvh_layout.py', 'utils/deployment_contract.py', 'utils/__init__.py')
RSS_CAP = 2 << 30
ARRAY_CAP = 1 << 20


def require(value, message):
    if not value:
        raise ValueError(message)


def safe_file(root, relative):
    rel = PurePosixPath(relative)
    require(not rel.is_absolute() and rel.as_posix() == relative and '..' not in rel.parts
            and '\\' not in relative and ':' not in relative, 'Unsafe relative file')
    path = Path(root) / relative
    require(path.is_file() and not path.is_symlink() and all(not p.is_symlink() for p in path.parents)
            and Path(root).resolve() in path.resolve().parents, 'File must be regular and confined')
    return path


def sha(path, check=lambda: None):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(1 << 20):
            check()
            digest.update(block)
    check()
    return digest.hexdigest()


def read_bound(path, expected, check, *, cap=16 << 20):
    require(Path(path).stat().st_size <= cap, 'Bound file exceeds metadata limit')
    require(sha(path, check) == expected, 'Bound file SHA differs: ' + Path(path).name)
    return json.loads(Path(path).read_text(encoding='utf-8'))


def assert_cpu_only():
    require(not any(n == 'models' or n == 'trainers' or n.startswith(('models.', 'trainers.'))
                    for n in sys.modules), 'Project model/trainer import forbidden')
    torch = sys.modules.get('torch')
    if torch is not None:
        require(not torch.cuda.is_initialized(), 'CUDA must remain uninitialized')


def source_checks(root, bindings, check):
    result = {}
    for name in USED_SOURCES:
        check()
        actual = sha(safe_file(root, name), check)
        require(actual == bindings[name], 'Frozen formula source changed: ' + name)
        result[name] = actual
    return result


def private_formula(root, bindings, check):
    """Execute exact frozen bytes with local dependency imports, no package mutation."""
    identities = source_checks(root, bindings, check)
    def compiled(name, imports=None):
        path = safe_file(root, name)
        source = path.read_bytes()
        require(hashlib.sha256(source).hexdigest() == identities[name], 'Formula source changed during read')
        module = ModuleType('_e163_cpu_' + Path(name).stem)
        module.__file__ = str(path)
        local_builtins = dict(vars(builtins))
        if imports is not None:
            local_builtins['__import__'] = imports
        module.__dict__['__builtins__'] = local_builtins
        exec(compile(source, str(path), 'exec'), module.__dict__)
        assert_cpu_only()
        check()
        return module
    rotations = compiled('datasets/rotation_converter.py')
    layout = compiled('datasets/beat_bvh_layout.py')
    dataset_namespace = SimpleNamespace(rotation_converter=rotations)
    def imports(name, globals=None, locals=None, fromlist=(), level=0):
        if name == 'datasets' and fromlist == ('rotation_converter',) and level == 0:
            return dataset_namespace
        if name == 'datasets.beat_bvh_layout' and fromlist == ('CANONICAL_SPINE_NECK_141_JOINTS',) and level == 0:
            return layout
        return builtins.__import__(name, globals, locals, fromlist, level)
    objectives = compiled('utils/rollout_objectives.py', imports)
    require(tuple(objectives.COMPONENTS) == COMPONENTS, 'Frozen component order differs')
    return objectives.compute_rollout_objectives, identities


def validate_prediction(value):
    require(isinstance(value, np.ndarray) and value.shape == (1, 60, 192)
            and value.dtype == np.dtype('float32') and value.flags.c_contiguous
            and np.isfinite(value).all(), 'Prediction must be finite contiguous float32 [1,60,192]')


def compare(reference, actual):
    import torch
    require(reference.shape == actual.shape and reference.dtype == actual.dtype == torch.float32
            and reference.device.type == actual.device.type == 'cpu', 'CPU cotangent metadata differs')
    require(bool(torch.isfinite(reference).all() and torch.isfinite(actual).all()), 'Nonfinite cotangent')
    difference = (actual - reference).abs()
    allowance = 1e-6 + 1e-4 * reference.abs()
    failed = difference > allowance
    index = int(difference.reshape(-1).argmax())
    return {'reference_direction': 'first_argument', 'rtol': 1e-4, 'atol': 1e-6,
        'coordinates': reference.numel(), 'over_tolerance': int(failed.sum()),
        'matches': not bool(failed.any()), 'bitwise_equal': np.array_equal(
            reference.numpy().view('uint8'), actual.numpy().view('uint8')),
        'max_absolute_difference': float(difference.max()), 'max_abs_flat_index': index,
        'reference_at_max_abs': float(reference.reshape(-1)[index]),
        'actual_at_max_abs': float(actual.reshape(-1)[index]),
        'allowance_at_max_abs': float(allowance.reshape(-1)[index]),
        'connected_zero_matches': bool(torch.count_nonzero(reference) == 0) == bool(torch.count_nonzero(actual) == 0)}


def output_vjps(prediction, target, statistics, compute, check):
    import torch
    validate_prediction(prediction)
    validate_prediction(target)
    assert_cpu_only()
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        leaf = torch.tensor(prediction, dtype=torch.float32, device='cpu', requires_grad=True)
        truth = torch.tensor(target, dtype=torch.float32, device='cpu')
        check()
        objectives = compute(leaf, truth, unit_kind='cold_start', dt=1/15, amplitude_block_frames=10,
            mean_axis_angle=statistics['aa_mean'], std_axis_angle=statistics['aa_std'],
            face_mean=statistics['face_mean'], face_std=statistics['face_std'])
        losses = objectives['losses']
        require(tuple(losses) == COMPONENTS, 'All eight ordered frozen losses required')
        values = {name: float(losses[name].detach()) for name in COMPONENTS}
        combined = sum(losses[name] * .125 for name in COMPONENTS)
        arrays, counts = {}, {'output_vjps': 0, 'parameter_vjps': 0, 'field_calls': 0}
        def vjp(loss, *, retain_graph):
            check()
            require(loss.numel() == 1 and loss.device.type == 'cpu' and bool(torch.isfinite(loss)), 'Invalid CPU scalar')
            counts['output_vjps'] += 1
            value, = torch.autograd.grad(loss, (leaf,), allow_unused=True,
                retain_graph=retain_graph, create_graph=False)
            require(value is not None and bool(torch.isfinite(value).all()), 'Disconnected/nonfinite output cotangent')
            check()
            return value.detach().to(device='cpu', copy=True)
        first = vjp(combined, retain_graph=True)
        repeat = vjp(combined, retain_graph=True)
        reference = None
        for index, name in enumerate(COMPONENTS):
            endpoint = vjp(losses[name], retain_graph=index < 7)
            arrays['endpoint_' + name] = endpoint.numpy().copy()
            if reference is None:
                reference = endpoint.clone().mul_(.125)
            else:
                reference.add_(endpoint, alpha=.125)
            check()
        require(counts == {'output_vjps': 10, 'parameter_vjps': 0, 'field_calls': 0}, 'Unexpected VJP inventory')
        require(leaf.is_leaf and leaf.grad is None and truth.grad is None, 'Output probe must not assign .grad')
        arrays.update(combined_first=first.numpy().copy(), combined_repeat=repeat.numpy().copy(),
                      reference_ordered_sum=reference.numpy().copy())
        require(sum(v.nbytes for v in arrays.values()) < ARRAY_CAP, 'Tiny cotangents exceed 1 MiB')
        check()
        return {'counts': counts, 'prediction_is_leaf': True, 'cpu_threads_during_vjps': 1,
            'component_order': list(COMPONENTS), 'coefficient': .125, 'endpoint_losses': values,
            'combined_repeat': compare(first, repeat), 'reference_ordered_sum_vs_combined': compare(reference, first),
            'cotangent_raw_sha256': {name: hashlib.sha256(value.tobytes()).hexdigest() for name, value in arrays.items()},
            'cotangent_array_bytes': sum(v.nbytes for v in arrays.values())}, arrays
    finally:
        torch.set_num_threads(old_threads)


def audit(root=ROOT):
    root = Path(root).resolve()
    started = time.monotonic()
    assert_cpu_only()
    from assets.rollout_component_accumulation import peak_rss_bytes
    peak = 0
    def check():
        nonlocal peak
        assert_cpu_only()
        if time.monotonic() - started >= 60:
            raise TimeoutError('CPU output-cotangent cooperative 60 second cap')
        peak = max(peak, peak_rss_bytes())
        if peak > RSS_CAP:
            raise MemoryError('CPU output-cotangent cooperative 2 GiB RSS cap')
    check()
    protocol_path = safe_file(root, PROTOCOL_REL)
    protocol = read_bound(protocol_path, PROTOCOL_SHA, check, cap=256 << 10)
    base_path = safe_file(protocol_path.parent, 'base_e162/protocol.json')
    read_bound(base_path, BASE_E162_SHA, check, cap=256 << 10)
    original_path = safe_file(base_path.parent, 'base_e161/protocol.json')
    original = read_bound(original_path, BASE_E161_SHA, check, cap=256 << 10)
    require(original['inputs_path'] == 'inputs.npz', 'Frozen inputs path differs')
    input_path = safe_file(original_path.parent, 'inputs.npz')
    require(sha(input_path, check) == INPUT_SHA, 'Input NPZ SHA differs')
    manifest_path = safe_file(root, MANIFEST_REL)
    manifest = read_bound(manifest_path, MANIFEST_SHA, check)
    require(manifest['protocol_sha256'] == PROTOCOL_SHA and manifest['case'] == original['cases'][0]
            and manifest['case']['source_index'] == 0 and manifest['case']['mode'] == 'cold_start'
            and manifest['case']['score_relative_frames'] == [0, 60]
            and manifest['components'] == list(COMPONENTS) and manifest['coefficient'] == .125,
            'Frozen cold case or objective recipe differs')
    predictions, read_paths = [], [str(input_path)]
    for branch in ('combined', 'reference'):
        cell = manifest['paired'][branch]['generated']
        identity = cell['file']
        require(cell['kind'] == 'array' and cell['shape'] == [1, 60, 192] and cell['dtype'] == 'float32'
                and identity == manifest['files'][identity['path']] and identity['path'] == 'paired/' + branch + '_generated.npy'
                and identity['sha256'] == PAIRED_SHA and identity['bytes'] == 46208
                and manifest['paired'][branch]['entry'] == {'kind': 'none'}, 'Paired prediction metadata differs')
        path = safe_file(manifest_path.parent, identity['path'])
        require(path.stat().st_size == identity['bytes'] and sha(path, check) == PAIRED_SHA, 'Paired prediction SHA/size differs')
        array = np.load(path, allow_pickle=False, max_header_size=10000)
        validate_prediction(array)
        predictions.append(array)
        read_paths.append(str(path))
    require(np.array_equal(predictions[0].view('uint8'), predictions[1].view('uint8')), 'Paired saved primals differ')
    with np.load(input_path, allow_pickle=False) as bank:
        gt = bank['gt_normalized']
        require(gt.shape == (2, 74, 192) and gt.dtype == np.dtype('float32'), 'Frozen target bank layout differs')
        target = gt[0, :60].copy()[None]
        stats = {name: bank[name].copy() for name in ('aa_mean', 'aa_std', 'face_mean', 'face_std')}
    validate_prediction(target)
    require(all(v.dtype == np.dtype('float32') and v.shape == ((141,) if name.startswith('aa_') else (51,))
                and np.isfinite(v).all() for name, v in stats.items()), 'Frozen statistics layout differs')
    bindings = original['source_bindings']
    compute, identities = private_formula(root, bindings, check)
    import torch
    require(torch.__version__ == '2.1.0+cu121', 'Use the pinned E163 PyTorch version')
    with ExitStack() as stack:
        for name in ('load', 'cuda.init', 'cuda._lazy_init'):
            stack.enter_context(patch('torch.' + name, side_effect=AssertionError('Checkpoint/CUDA forbidden')))
        stack.enter_context(patch.object(subprocess, 'Popen', side_effect=AssertionError('Worker cannot spawn children')))
        result, arrays = output_vjps(predictions[0], target, stats, compute, check)
    require(source_checks(root, bindings, check) == identities, 'Formula source changed during audit')
    for path, expected in ((protocol_path, PROTOCOL_SHA), (manifest_path, MANIFEST_SHA), (input_path, INPUT_SHA)):
        require(sha(path, check) == expected, 'Bound input changed during audit')
    check()
    result.update(schema='e163_cpu_output_cotangent_isolation_v1', status='CPU_OUTPUT_COTANGENT_OBSERVATIONS_COMPLETE',
        scope='SAVED_PRIMAL_CPU_OUTPUT_GRADIENTS_ONLY', protocol_sha256=PROTOCOL_SHA,
        manifest_sha256=MANIFEST_SHA, input_npz_sha256=INPUT_SHA, paired_file_sha256=PAIRED_SHA,
        formula_source_sha256=identities, formula_execution='EXACT_FROZEN_BYTES_PRIVATE_MODULES_WITH_LOCAL_DATASET_DEPENDENCIES',
        numeric_payload_paths_read=read_paths, raw_parameter_gradient_files_read=0, checkpoint_read=False,
        model_runtime_imported=False, cuda_initialized=False, optimizer_updates=0, training_authorized=False,
        scientific_passed=False, quality_admission='NOT_EVALUATED', elapsed_seconds=time.monotonic() - started,
        cooperative_wall_cap_seconds=60, peak_rss_bytes=peak, cooperative_rss_cap_bytes=RSS_CAP,
        rss_enforcement='COOPERATIVE_OBSERVATION_NOT_WINDOWS_HARD_RSS_LIMIT', torch_version=torch.__version__,
        limits=['CPU output cotangents do not identify the CUDA parameter-VJP operator or prove CUDA equivalence.',
                'J^T(sum of output cotangents) cannot replace the original sum of parameter VJPs.',
                'The original reference-directed float32 coordinate tolerances remain unchanged.'])
    return result, arrays, check


def worker(out, root):
    result, arrays, check = audit(root)
    check()
    arrays_path = out.with_name(out.stem + '_arrays.npz')
    with arrays_path.open('xb') as stream:
        np.savez(stream, **arrays)
    check()
    require(arrays_path.stat().st_size < ARRAY_CAP, 'Cotangent archive exceeds 1 MiB')
    result['cotangent_archive'] = {'path': str(arrays_path), 'bytes': arrays_path.stat().st_size, 'sha256': sha(arrays_path, check)}
    data = json.dumps(result, indent=2, allow_nan=False).encode('utf-8')
    require(len(data) < ARRAY_CAP, 'Summary JSON exceeds 1 MiB')
    check()
    with out.open('xb') as stream:
        stream.write(data)
    print(json.dumps({'status': result['status'], 'output': str(out), 'counts': result['counts']}))


def main(argv=None):
    assert_cpu_only()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--worker-token', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    require(not sys.flags.optimize, 'Non-optimized Python required')
    out = args.out.resolve()
    root = args.root.resolve()
    require(root in out.parents and not out.exists(), 'Fresh confined output required')
    paths = [out, out.with_name(out.stem + '_arrays.npz'), out.with_name(out.stem + '_execution_receipt.json'),
             out.with_name(out.stem + '_worker.log')]
    if args.worker_token:
        require(args.worker_token == os.environ.get('DIFFSHEG_OUTPUT_COTANGENT_TOKEN'), 'Worker requires its owned parent token')
        worker(out, root)
        return 0
    require(all(not path.exists() for path in paths), 'Automatic overwrite/retry forbidden')
    out.parent.mkdir(parents=True, exist_ok=True)
    token = secrets.token_hex(16)
    began = time.monotonic()
    timed_out = False
    code = 1
    with paths[3].open('x', encoding='utf-8') as log:
        process = subprocess.Popen([sys.executable, '-B', '-u', str(Path(__file__).resolve()), '--root', str(root),
            '--out', str(out), '--worker-token', token], cwd=root, stdin=subprocess.DEVNULL, stdout=log,
            stderr=subprocess.STDOUT, env={**os.environ, 'DIFFSHEG_OUTPUT_COTANGENT_TOKEN': token})
        try:
            code = process.wait(timeout=75)
        except subprocess.TimeoutExpired:
            timed_out = True
            process.kill()
            process.wait(timeout=5)
            code = 2
    receipt = {'schema': 'e163_cpu_output_cotangent_execution_v1',
        'status': 'CPU_OUTPUT_COTANGENT_WORKER_COMPLETE' if code == 0 and out.is_file() else 'STOP_INCOMPLETE',
        'exit_code': code, 'parent_timeout': timed_out, 'parent_wall_cap_seconds': 75,
        'parent_elapsed_including_cleanup_seconds': time.monotonic() - began, 'worker_cooperative_wall_cap_seconds': 60,
        'worker_cooperative_rss_cap_bytes': RSS_CAP, 'hard_rss_limit_enforced': False,
        'cleanup_scope': 'Owned direct Python child; worker forbids spawning subprocesses; kill uses held Popen child identity.',
        'worker_reaped': process.poll() is not None, 'worker_exit_code': process.returncode,
        'script_sha256': sha(Path(__file__)), 'output': str(out), 'automatic_retry': False,
        'model_parameter_vjps': 0, 'field_calls': 0, 'optimizer_updates': 0, 'gpu_execution': False,
        'scientific_passed': False, 'training_authorized': False}
    if code == 0 and out.is_file():
        receipt['output_sha256'] = sha(out)
    with paths[2].open('x', encoding='utf-8') as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
    print(json.dumps(receipt))
    return code if receipt['status'] == 'CPU_OUTPUT_COTANGENT_WORKER_COMPLETE' else 2


if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))
    raise SystemExit(main())
