"""E156 bounded ownership microbenchmark. Default is validation, never training.

One full self-history RK4/50 graph supports new/old/new ownership checks. This
does not evaluate CFM, endpoint objectives or a complete stage-0 case.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def write_json(path, value):
    text = json.dumps(value, indent=2, allow_nan=False) + '\n'
    with Path(path).open('x', encoding='utf-8') as stream:
        stream.write(text)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def process_peak_rss_bytes():
    """OS lifetime peak includes allocations before guard/model construction."""
    if os.name != 'nt':
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value if sys.platform == 'darwin' else value * 1024)
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                'PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage',
                'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    psapi = ctypes.WinDLL('psapi', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    counters = Counters(); counters.cb = ctypes.sizeof(counters)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(counters.PeakWorkingSetSize)


def create_guard(budget, device, *, started=None, clock=time.monotonic, rss_reader=None, peak_reader=None):
    """Keep torch out of the parent; reject call 2201 before model execution."""
    from utils.rollout_stage0_runtime import ResourceGuard, ResourceStop
    class ProbeGuard(ResourceGuard):
        def check(self):
            elapsed = super().check()
            self.peak_rss = max(self.peak_rss, self.peak_reader())
            if self.peak_rss > self.budget['host_rss_bytes']:
                raise ResourceStop('Process lifetime host RSS cap reached')
            return elapsed

        def before_forward(self):
            if self.calls >= self.budget['max_field_calls']:
                raise ResourceStop('Field-call cap reached before the next forward')
            super().before_forward()
    guard = ProbeGuard(budget, device, clock=clock, rss_reader=rss_reader)
    guard.peak_reader = peak_reader or process_peak_rss_bytes
    if started is not None:
        guard.started = started
    return guard


def validate_adam(model, optimizer, *, expected_adam_step):
    import torch
    parameters = list(model.parameters())
    grouped = [p for group in optimizer.param_groups for p in group['params']]
    if (not isinstance(optimizer, torch.optim.Adam) or len(grouped) != len(parameters)
            or set(grouped) != set(parameters) or set(optimizer.state) != set(parameters)):
        raise ValueError('Complete Adam parameter groups and state are required')
    if type(expected_adam_step) is not int or expected_adam_step < 0:
        raise ValueError('Expected Adam step must be a nonnegative integer')
    if any(p.grad is not None for p in parameters):
        raise ValueError('Existing parameter gradients are not allowed')
    for parameter in parameters:
        state = optimizer.state[parameter]
        step = float(state['step'])
        if (not math.isfinite(step) or step != expected_adam_step
                or state['exp_avg'].shape != parameter.shape or state['exp_avg_sq'].shape != parameter.shape
                or not torch.isfinite(state['exp_avg']).all() or not torch.isfinite(state['exp_avg_sq']).all()):
            raise ValueError('Adam step or finite moment shape mismatch')
    return parameters


def state_identity(model, optimizer, device):
    from utils.rollout_stage0_runtime import nested_tensor_hash, execution_state_hash
    return {'model': nested_tensor_hash(model.state_dict()),
            'adam': nested_tensor_hash(optimizer.state_dict()),
            'execution': execution_state_hash(model, device),
            'grad': nested_tensor_hash([p.grad for p in model.parameters()])}


def evaluate_probe(model, optimizer, sampler, opt, bank, case, budget, guard, reference, *, journal,
                   expected_adam_step):
    """Return verified report, committed array and actual generated entry history."""
    import numpy as np
    import torch
    from assets.run_v5_rollout_stage0 import case_features
    from utils.rollout_stage0_optimized import run_stage0_rollout_optimized, verify_direct_commit_ownership
    from utils.rollout_stage0_runtime import nested_tensor_hash
    if (case['mode'] != 'self_history' or case['window_indices'] != [1, 2, 3, 4]
            or case['warmup_window_indices'] != [0]):
        raise ValueError('The probe requires the frozen four-window self-history branch')
    if (not isinstance(reference, np.ndarray) or reference.dtype != np.float32
            or reference.shape != (1, 40, 192) or not np.isfinite(reference).all()):
        raise ValueError('Reference must be finite float32 committed motion')
    if guard.calls != 0 or budget['max_field_calls'] != 2200:
        raise ValueError('The probe requires a fresh guard with exactly 2200 calls available')
    parameters = validate_adam(model, optimizer, expected_adam_step=expected_adam_step)
    synchronize = lambda: torch.cuda.synchronize(opt.device) if opt.device.type == 'cuda' else None
    timings, counts, probes = {}, {}, {}

    def emit(stage, **details):
        synchronize(); guard.check()
        details['peak_host_rss_bytes_process'] = guard.peak_rss
        if opt.device.type == 'cuda':
            details['peak_cuda_allocated_bytes_process'] = torch.cuda.max_memory_allocated(opt.device)
            details['peak_cuda_reserved_bytes_process'] = torch.cuda.max_memory_reserved(opt.device)
        journal.record(case['case_id'], stage, field_calls=guard.calls, details=details)

    synchronize(); started = time.monotonic()
    before = state_identity(model, optimizer, opt.device)
    emit('state_before_verified', state_identities=before)
    features = case_features(bank, case, opt, opt.device)
    synchronize(); phase = time.monotonic()
    result = run_stage0_rollout_optimized(sampler, model, features, shape=(1, 34, 192), branch='self_history',
        seed=case['seed'], mode='checkpoint', device=opt.device, before_forward=guard.before_forward)
    synchronize(); timings['checkpoint_forward'] = time.monotonic() - phase
    counts['checkpoint_forward'] = guard.calls
    if guard.calls != 1000:
        raise RuntimeError('Full self-history forward must use exactly 1000 field calls')
    emit('checkpoint_forward', seconds=timings['checkpoint_forward'], additional_field_calls=1000)

    def optimized(name):
        synchronize(); phase = time.monotonic(); previous = guard.calls
        probes[name] = verify_direct_commit_ownership(result)
        synchronize(); timings[name] = time.monotonic() - phase
        counts[name] = guard.calls - previous
        if counts[name] != 0:
            raise RuntimeError('Optimized ownership unexpectedly recomputed a field')
        emit(name, seconds=timings[name], additional_field_calls=counts[name], checks=probes[name])
    optimized('optimized_before')
    legacy, legacy_raw, deltas, chunk_seconds = [], [], [], []
    synchronize(); legacy_started = time.monotonic()
    offset = 0
    for index, (output, (begin, end)) in enumerate(zip(result['outputs'], result['commit_slices'])):
        synchronize(); phase = time.monotonic(); previous = guard.calls
        width = end - begin
        value = torch.autograd.grad(result['committed'][:, offset:offset+width].sum(), output, retain_graph=True)[0]
        expected = torch.zeros_like(output); expected[:, begin:end] = 1
        if not torch.equal(value, expected):
            raise RuntimeError('Legacy direct committed-frame ownership mask failed')
        synchronize(); seconds = time.monotonic() - phase
        delta = guard.calls - previous
        if delta != [600, 400, 200, 0][index]:
            raise RuntimeError('Legacy ownership recomputation count differs from the frozen probe')
        record = {'local_gradient_l1': float(value.abs().sum()),
                  'lookahead_output_gradient_max': float(value[:, 30:].abs().max()), 'extra_field_calls': delta}
        legacy.append(record); deltas.append(delta); chunk_seconds.append(seconds)
        legacy_raw.append(value.detach().cpu().numpy().copy())
        emit('legacy_chunk_'+str(index), seconds=seconds, additional_field_calls=delta, check=record)
        offset += width
    timings['legacy_total'] = time.monotonic() - legacy_started
    timings['legacy_by_chunk'] = chunk_seconds
    probes['legacy'] = legacy; counts['legacy_by_chunk'] = deltas; counts['legacy_total'] = sum(deltas)
    emit('legacy_finished', seconds=timings['legacy_total'], additional_field_calls=counts['legacy_total'])
    optimized('optimized_after')
    if probes['optimized_before'] != probes['optimized_after']:
        raise RuntimeError('Ownership checks changed after legacy recomputation')
    # Save small actual Jacobians for independent mask review. Keep this
    # evidence capture outside both timed implementations being compared.
    synchronize(); phase = time.monotonic(); previous = guard.calls
    local_raw, routes_raw, offset = [], [], 0
    for output, piece, (begin, end) in zip(result['outputs'], result['commit_pieces'], result['commit_slices']):
        width = end-begin
        routes = torch.autograd.grad(result['committed'][:, offset:offset+width].sum(),
                                     result['commit_pieces'], retain_graph=True)
        local = torch.autograd.grad(piece.sum(), output, retain_graph=True)[0]
        local_raw.append(local.detach().cpu().numpy().copy())
        routes_raw.append(np.stack([value.detach().cpu().numpy().copy() for value in routes]))
        offset += width
    jacobians = {'legacy_local': np.stack(legacy_raw), 'optimized_local': np.stack(local_raw),
                 'optimized_routes': np.stack(routes_raw)}
    synchronize(); timings['raw_local_jacobian_capture'] = time.monotonic()-phase
    counts['raw_local_jacobian_capture'] = guard.calls-previous
    if counts['raw_local_jacobian_capture'] != 0:
        raise RuntimeError('Raw local Jacobian capture unexpectedly recomputed a field')
    emit('raw_local_jacobian_capture', seconds=timings['raw_local_jacobian_capture'], additional_field_calls=0)
    generated = result['committed'].detach().cpu().numpy().copy()
    history = result['prefix_history'][0]['gt'][:, :20].detach().cpu().numpy().copy()
    error = float(np.max(np.abs(generated-reference)))
    if not np.isfinite(error) or error > 1e-5:
        raise RuntimeError('Frozen reference committed-motion parity failed')
    emit('reference_verified', max_abs=error)
    synchronize(); phase = time.monotonic()
    after = state_identity(model, optimizer, opt.device)
    if before != after or any(p.grad is not None for p in parameters):
        raise RuntimeError('Zero-update model/buffer/Adam/modes/RNG/grad identity failed')
    counts['total'] = guard.calls
    if counts['total'] != 2200:
        raise RuntimeError('The complete probe must use exactly 2200 field calls')
    timings['final_state_hash'] = time.monotonic()-phase
    timings['evaluate_probe'] = time.monotonic()-started
    value_hashes = {'committed': nested_tensor_hash(generated), 'entry_history': nested_tensor_hash(history)}
    jacobian_value_hashes = {key: nested_tensor_hash(value) for key, value in jacobians.items()}
    emit('state_verified', state_identities=after, array_value_sha256=value_hashes,
         raw_jacobians_value_sha256=jacobian_value_hashes)
    report = {'status': 'LOCAL_OWNERSHIP_PROBE_COMPLETE_REQUIRES_REVIEW', 'case': deepcopy(case),
        'protocol_sha256': journal.protocol_sha256, 'state_before': before, 'state_after': after,
        'state_unchanged': True, 'expected_adam_step': expected_adam_step, 'adam_parameter_count': len(parameters),
        'reference_max_abs': error, 'counts': counts, 'probes': probes, 'timing_seconds': timings,
        'array_value_sha256': value_hashes, 'phase_journal_head_sha256': journal.head_sha256,
        'raw_jacobians_value_sha256': jacobian_value_hashes,
        'stage0_cases_completed': 0, 'full_eight_case_run_completed': False,
        'optimizer_updates': 0, 'quality_admission': 'NOT_EVALUATED', 'training_authorized': False}
    return report, generated, history, jacobians


def save_probe_arrays(output, report, generated, history, jacobians):
    """Array writes precede completion. Bad state/array identity saves nothing."""
    import numpy as np
    from utils.rollout_stage0_runtime import nested_tensor_hash
    if (report.get('state_unchanged') is not True or report.get('state_before') != report.get('state_after')
            or report.get('optimizer_updates') != 0 or report.get('training_authorized') is not False):
        raise ValueError('Verified zero-update state is required before saving')
    arrays = {'committed': generated, 'entry_history': history}
    for name, array in arrays.items():
        if (not isinstance(array, np.ndarray) or array.dtype != np.float32
                or array.shape != (1, 40 if name == 'committed' else 20, 192) or not np.isfinite(array).all()
                or report['array_value_sha256'][name] != nested_tensor_hash(array)):
            raise ValueError('Verified array identity mismatch')
    shapes = {'legacy_local': (4, 1, 34, 192), 'optimized_local': (4, 1, 34, 192),
              'optimized_routes': (4, 4, 1, 10, 192)}
    if set(jacobians) != set(shapes):
        raise ValueError('All actual local Jacobian arrays are required')
    for name, array in jacobians.items():
        if (not isinstance(array, np.ndarray) or array.dtype != np.float32 or array.shape != shapes[name]
                or not np.isfinite(array).all() or report['raw_jacobians_value_sha256'][name] != nested_tensor_hash(array)):
            raise ValueError('Verified local Jacobian identity mismatch')
    output = Path(output)
    paths = {name: output / (name+'.npy') for name in arrays}
    raw_path = output/'raw_jacobians.npz'
    if any(path.exists() for path in paths.values()) or (output/'result.json').exists() or raw_path.exists():
        raise FileExistsError('Probe artifacts cannot overwrite an earlier run')
    artifacts = {}
    for name, array in arrays.items():
        with paths[name].open('xb') as stream:
            np.save(stream, array, allow_pickle=False)
        artifacts[name] = {'path': paths[name].name, 'sha256': file_sha256(paths[name]),
                           'value_sha256': report['array_value_sha256'][name]}
    with raw_path.open('xb') as stream:
        np.savez(stream, **jacobians)
    raw_artifact = {'path': raw_path.name, 'sha256': file_sha256(raw_path),
                    'value_sha256': report['raw_jacobians_value_sha256']}
    return artifacts, raw_artifact


def worker(protocol_path, root, output, *, parent_started):
    worker_started = time.monotonic()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    from assets.prepare_v5_rollout_cost_probe import load_envelope, validate_protocol
    envelope = load_envelope(protocol_path)
    digest = file_sha256(protocol_path)
    import gc
    import numpy as np
    import torch
    from models.flow_matching import FlowMatching
    from models.transformer import UniDiffuser
    from utils.rotation_contract import validate_training_logic_checkpoint
    from utils.rollout_stage0_optimized_runtime import PhaseJournal
    device = torch.device('cuda:0')
    budget = envelope['budget']; case = envelope['case']
    with PhaseJournal(output/'phase_journal.jsonl', protocol_sha256=digest) as journal:
        journal.record(case['case_id'], 'worker_started', field_calls=0,
                       details={'parent_elapsed_seconds': time.monotonic()-parent_started})
        protocol, old, inputs_path, reference_path = validate_protocol(protocol_path, root=root)
        journal.record(case['case_id'], 'validated', field_calls=0,
                       details={'parent_elapsed_seconds': time.monotonic()-parent_started})
        if not torch.cuda.is_available():
            raise RuntimeError('Execution requires CUDA; validation is CPU-only')
        # Availability checks do not initialize the CUDA allocator. Initialize
        # explicitly before resetting its counters, still before loading state.
        torch.cuda.init()
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
        free, total = torch.cuda.mem_get_info(device)
        if free < budget['min_cuda_free_bytes'] or total < budget['cuda_allocated_bytes']:
            raise RuntimeError('Insufficient free CUDA memory for the frozen resource protocol')
        torch.cuda.set_per_process_memory_fraction(budget['cuda_allocated_bytes']/total, device)
        torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        guard = create_guard(budget, device, started=parent_started); guard.check()
        journal.record(case['case_id'], 'runtime_ready', field_calls=0,
                       details={'peak_host_rss_bytes_process': guard.peak_rss})
        source = torch.load(str(root/old['checkpoint']['path']), map_location='cpu', weights_only=True, mmap=True)
        if not isinstance(source.get('config'), dict) or not source.get('opt_encoder', {}).get('state'):
            raise RuntimeError('Complete saved config and Adam state are required')
        config = source['config']; validate_training_logic_checkpoint(config)
        old_dir = (root/protocol['source_protocol']['path']).parent
        if config != json.loads((old_dir/old['local_config_bundle_path']).read_text(encoding='utf-8')):
            raise RuntimeError('Saved checkpoint config differs from the frozen configuration')
        opt = SimpleNamespace(**config)
        opt.device, opt.mode, opt.is_train, opt.resume = device, 'test', False, False
        opt.mean_pose_path = str(old_dir/'statistics')+'/'
        opt.gradient_diagnostics_every = 0
        actual = (opt.n_poses, opt.stride, opt.fm_prefix_frames, opt.fm_future_lookahead_frames,
            opt.fm_solver, opt.fm_sample_steps, opt.fm_expression_condition, opt.fm_transition_blend,
            opt.fm_rotation_speed_limit_deg, opt.fm_rotation_smoothing_strength)
        if actual != (34, 10, 20, 4, 'rk4', 50, 'x0', 0, 0, 0) or config['axis_angle_stats_id'] != old['statistics']['axis_angle_stats_id']:
            raise RuntimeError('Checkpoint violates the frozen sampling/statistics contract')
        model = UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
            aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim, num_frames=opt.n_poses,
            num_layers=opt.num_layers, latent_dim=opt.latent_dim, no_clip=opt.no_clip, no_eff=opt.no_eff, pe_type=opt.PE)
        model.load_state_dict(source['encoder'], strict=True); model.to(device).eval()
        optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr); optimizer.load_state_dict(source['opt_encoder'])
        validate_adam(model, optimizer, expected_adam_step=old['checkpoint']['expected_adam_step'])
        del source; gc.collect(); guard.check()
        journal.record(case['case_id'], 'state_loaded', field_calls=0,
            details={'peak_host_rss_bytes_process': guard.peak_rss,
                     'peak_cuda_allocated_bytes_process': torch.cuda.max_memory_allocated(device),
                     'peak_cuda_reserved_bytes_process': torch.cuda.max_memory_reserved(device)})
        with np.load(inputs_path, allow_pickle=False) as archive:
            bank = {key: archive[key] for key in archive.files}
        reference = np.load(reference_path, allow_pickle=False)
        sampler = FlowMatching(opt); sampler.set_axis_angle_stats(bank['aa_mean'], bank['aa_std'], 141)
        report, generated, history, jacobians = evaluate_probe(model, optimizer, sampler, opt, bank, case, budget, guard, reference,
            journal=journal, expected_adam_step=old['checkpoint']['expected_adam_step'])
        arrays, raw_artifact = save_probe_arrays(output, report, generated, history, jacobians); guard.check()
        journal.record(case['case_id'], 'arrays_saved', field_calls=guard.calls,
                       details={'arrays': arrays, 'raw_jacobians': raw_artifact})
        report.update(arrays=arrays, phase_journal_head_sha256=journal.head_sha256,
            phase_journal_sha256=file_sha256(output/'phase_journal.jsonl'), raw_jacobians=raw_artifact,
            reference_array_sha256=file_sha256(reference_path),
            peak_host_rss_bytes_process=guard.peak_rss,
            peak_cuda_allocated_bytes_process=torch.cuda.max_memory_allocated(device),
            peak_cuda_reserved_bytes_process=torch.cuda.max_memory_reserved(device),
            elapsed_since_parent_start_seconds=guard.check(),
            worker_elapsed_seconds=time.monotonic()-worker_started,
            runtime_environment={'torch': torch.__version__, 'cuda': torch.version.cuda, 'numpy': np.__version__,
                                 'python': sys.version, 'device': torch.cuda.get_device_name(device)})
        write_json(output/'result.json', report)
        guard.check()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--_worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--_parent-started', type=float, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.protocol, args.root = args.protocol.resolve(), args.root.resolve()
    from assets.prepare_v5_rollout_cost_probe import load_envelope, validate_protocol
    if args._worker:
        if args.out is None or args._parent_started is None or not math.isfinite(args._parent_started):
            parser.error('Internal worker requires output and parent monotonic start')
        try:
            worker(args.protocol, args.root, args.out, parent_started=args._parent_started)
            return 0
        except Exception as exc:
            write_json(args.out/'stopped.json', {'status': 'LOCAL_PROBE_STOPPED_INCOMPLETE',
                'error_type': type(exc).__name__, 'reason': str(exc), 'optimizer_updates': 0,
                'stage0_cases_completed': 0, 'quality_admission': 'NOT_EVALUATED', 'training_authorized': False})
            return 1
    if not args.execute:
        protocol, _, _, _ = validate_protocol(args.protocol, root=args.root)
        print(json.dumps({'status': 'VALIDATED_NOT_EXECUTED', 'case': protocol['case'],
                          'budget': protocol['budget'], 'training_authorized': False}))
        return 0
    protocol = load_envelope(args.protocol)
    digest = file_sha256(args.protocol)
    output = (args.out or args.protocol.parent/'run').resolve(); output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic(); cap = protocol['budget']['wall_time_seconds']
    command = [sys.executable, str(Path(__file__).resolve()), '--protocol', str(args.protocol),
        '--root', str(args.root), '--out', str(output), '--_worker', '--_parent-started', repr(started)]
    flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0) if os.name == 'nt' else 0
    with (output/'worker.log').open('x', encoding='utf-8') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
        try:
            remaining = cap-(time.monotonic()-started)
            if remaining <= 0:
                raise subprocess.TimeoutExpired(command, cap)
            code = process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            process.kill(); process.wait()
            write_json(output/'watchdog_stop.json', {'status': 'LOCAL_PROBE_WALL_CAP_STOPPED_INCOMPLETE',
                'deadline_seconds': cap, 'elapsed_parent_seconds': time.monotonic()-started,
                'optimizer_updates': 0, 'stage0_cases_completed': 0, 'training_authorized': False})
            return 2
    receipt = {'status': 'WORKER_STOPPED_INCOMPLETE', 'child_exit_code': code, 'protocol_sha256': digest,
               'deadline_seconds': cap, 'optimizer_updates': 0, 'stage0_cases_completed': 0, 'training_authorized': False}
    if code == 0:
        try:
            result = json.loads((output/'result.json').read_text(encoding='utf-8'))
            if (result['status'] != 'LOCAL_OWNERSHIP_PROBE_COMPLETE_REQUIRES_REVIEW'
                    or result['protocol_sha256'] != digest or result['counts']['total'] != 2200
                    or result['optimizer_updates'] != 0 or result['training_authorized'] is not False):
                raise ValueError('Worker completion receipt is inconsistent')
            receipt.update(status='WORKER_COMPLETED_REQUIRES_REVIEW', result_sha256=file_sha256(output/'result.json'),
                           phase_journal_head_sha256=result['phase_journal_head_sha256'])
        except Exception as exc:
            receipt.update(reason=str(exc)); code = 1
    receipt['elapsed_parent_seconds'] = time.monotonic()-started
    if receipt['elapsed_parent_seconds'] > cap:
        receipt['status'] = 'LOCAL_PROBE_WALL_CAP_STOPPED_INCOMPLETE'; code = 2
    write_json(output/'parent_receipt.json', receipt)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
