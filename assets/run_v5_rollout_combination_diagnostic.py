"""E162: validate by default; explicitly execute supervised CUDA zero-update checks.

The combined branch is timed separately from its fresh eight-VJP reference.
Neither path assigns parameter gradients, clips, steps Adam or saves weights.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def file_sha256(path, *, limit=None):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        if limit is not None:
            payload = stream.read(limit + 1)
            if len(payload) > limit:
                raise ValueError('Bounded protocol digest read exceeded its size limit')
            return hashlib.sha256(payload).hexdigest()
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


class WorkerHeartbeat:
    """An independent writer keeps telemetry live during a long C++ backward.

    It never synchronizes CUDA. A stalled or failed writer cannot prevent the
    independent parent deadline and RSS checks from terminating this worker.
    """
    def __init__(self, output, first_case_id, *, interval=1., telemetry=None):
        self.output = Path(output).resolve()
        expected = os.environ.get('DIFFSHEG_SUPERVISOR_DIR')
        self.nonce = os.environ.get('DIFFSHEG_SUPERVISOR_NONCE')
        if not expected or Path(expected).resolve() != self.output or not self.nonce:
            raise ValueError('Internal worker requires an owned supervisor directory and nonce')
        self.interval = interval
        self.case_id, self.stage, self.seq = first_case_id, 'worker_started', 0
        self.telemetry = telemetry or (lambda: (0, 0, 0))
        self.lock = threading.Lock()
        self.write_lock = threading.Lock()
        self.stop = threading.Event()
        self.failure = None
        self.thread = threading.Thread(target=self._loop, name='rollout-resource-heartbeat', daemon=True)

    def _write(self):
        with self.write_lock:
            allocated, reserved, gradients = self.telemetry()
            with self.lock:
                self.seq += 1
                value = {'schema_version': 1, 'nonce': self.nonce, 'pid': os.getpid(),
                         'seq': self.seq, 'case_id': self.case_id, 'stage': self.stage,
                         'monotonic_seconds': time.monotonic(),
                         'cuda_allocated_bytes': allocated, 'cuda_reserved_bytes': reserved,
                         'cpu_gradient_storage_bytes': gradients, 'optimizer_updates': 0}
            path = self.output / 'heartbeat.json'
            temporary = self.output / 'heartbeat.pending'
            with temporary.open('w', encoding='utf-8') as stream:
                json.dump(value, stream, allow_nan=False)
            # Windows scanners can hold a sharing handle briefly. This bounded
            # file operation never retries a model case or resets its deadline.
            rename_deadline = time.monotonic() + .1
            while True:
                try:
                    os.replace(temporary, path)
                    break
                except PermissionError:
                    if os.name != 'nt' or time.monotonic() >= rename_deadline:
                        raise
                    time.sleep(.005)

    def _loop(self):
        try:
            while not self.stop.wait(self.interval):
                self._write()
        except Exception as exc:
            self.failure = exc

    def start(self):
        self._write()
        self.thread.start()

    def check(self):
        if self.failure is not None:
            raise RuntimeError('Resource heartbeat failed: ' + str(self.failure))

    def set_case(self, case_id, stage):
        self.check()
        with self.lock:
            self.case_id, self.stage = case_id, stage
        self._write()

    def close(self):
        self.stop.set()
        if self.thread.is_alive():
            self.thread.join(timeout=2.)
        if self.thread.is_alive():
            raise RuntimeError('Resource heartbeat writer could not be stopped')
        self.check()

    def finish(self, case_ids):
        self.close()
        self.stage = 'worker_complete'
        self._write()
        write_json(self.output / 'worker_finish.json', {
            'schema_version': 1, 'nonce': self.nonce, 'pid': os.getpid(),
            'status': 'WORKER_COMPLETE_REQUIRES_REVIEW', 'case_ids': case_ids,
            'optimizer_updates': 0, 'training_authorized': False,
            'heartbeat_seq': self.seq})


def create_guard(budget, device, heartbeat, *, case_started, aggregate_started):
    """Check both deadlines, allocator peaks, RSS and field-call limits."""
    import torch
    from assets.run_v5_rollout_cost_probe import process_peak_rss_bytes
    from utils.rollout_stage0_runtime import ResourceGuard, ResourceStop

    class CombinationGuard(ResourceGuard):
        def check(self):
            heartbeat.check()
            elapsed = super().check()
            if self.clock() - aggregate_started >= budget['aggregate_wall_time_seconds']:
                raise ResourceStop('Aggregate wall time cap reached')
            self.peak_rss = max(self.peak_rss, process_peak_rss_bytes())
            if self.peak_rss > self.budget['host_rss_bytes']:
                raise ResourceStop('Process lifetime host RSS cap reached')
            if self.device.type == 'cuda':
                peak = torch.cuda.max_memory_allocated(self.device)
                if peak > self.budget['cuda_allocated_bytes']:
                    raise ResourceStop('CUDA allocator peak cap reached')
            if self.gradient_bytes > self.budget['cpu_gradient_storage_bytes']:
                raise ResourceStop('CPU gradient storage cap reached')
            with heartbeat.lock:
                heartbeat.stage = self.stage
            return elapsed

        def before_forward(self):
            if self.calls >= self.budget['max_field_calls']:
                raise ResourceStop('Field-call cap reached before the next model forward')
            super().before_forward()

    guard = CombinationGuard(budget, device)
    guard.started = case_started
    guard.stage = 'case_started'
    guard.gradient_bytes = guard.peak_gradient_bytes = 0
    guard.check()
    return guard


def initialize_cuda(budget):
    """Only called by the supervised worker after bindings have validated."""
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Execution requires CUDA; default validation does not load a model')
    device = torch.device('cuda:0')
    torch.cuda.init()
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    free, total = torch.cuda.mem_get_info(device)
    if free < budget['min_cuda_free_bytes'] or total < budget['cuda_allocated_bytes']:
        raise RuntimeError('Insufficient free CUDA memory for the frozen resource budget')
    torch.cuda.set_per_process_memory_fraction(budget['cuda_allocated_bytes'] / total, device)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return device


def load_research_state(root, protocol, config_path, statistics_dir, device):
    """Load exactly the bound E9 and complete Adam, with no update entry point."""
    import torch
    from models.transformer import UniDiffuser
    from utils.rotation_contract import validate_training_logic_checkpoint
    from assets.run_v5_rollout_cost_probe import validate_adam

    source = torch.load(str(root / protocol['checkpoint']['path']), map_location='cpu',
                        weights_only=True, mmap=True)
    if file_sha256(root / protocol['checkpoint']['path']) != protocol['checkpoint']['sha256']:
        raise ValueError('Checkpoint bytes changed during loading')
    frozen_config = json.loads(config_path.read_text(encoding='utf-8'))
    if source.get('config') != frozen_config or type(source.get('ep')) is not int or source['ep'] != 9:
        raise ValueError('Bound E9 saved configuration or epoch differs')
    if not isinstance(source.get('opt_encoder'), dict) or not source['opt_encoder'].get('state'):
        raise ValueError('Complete saved Adam is required')
    validate_training_logic_checkpoint(frozen_config)
    opt = SimpleNamespace(**frozen_config)
    actual = (opt.n_poses, opt.stride, opt.fm_prefix_frames, opt.fm_future_lookahead_frames,
              opt.fm_solver, opt.fm_sample_steps, opt.fm_expression_condition,
              opt.fm_transition_blend, opt.fm_rotation_speed_limit_deg, opt.fm_rotation_smoothing_strength)
    if actual != (34, 10, 20, 4, 'rk4', 50, 'x0', 0, 0, 0):
        raise ValueError('Bound checkpoint sampling or postprocessing contract differs')
    opt.device, opt.mode, opt.is_train, opt.resume = device, 'test', False, False
    opt.mean_pose_path = str(statistics_dir) + '/'
    opt.gradient_diagnostics_every = 0
    model = UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
                       aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim,
                       num_frames=opt.n_poses, num_layers=opt.num_layers, latent_dim=opt.latent_dim,
                       no_clip=opt.no_clip, no_eff=opt.no_eff, pe_type=opt.PE)
    model.load_state_dict(source['encoder'], strict=True)
    model.to(device).eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr)
    optimizer.load_state_dict(source['opt_encoder'])
    parameters = validate_adam(model, optimizer, expected_adam_step=1510)
    if len(parameters) != 552:
        raise ValueError('Bound model must have exactly 552 parameter tensors')
    del source
    gc.collect()
    return model, optimizer, opt


def close_heartbeat_preserving_error(heartbeat, pending_error):
    """A telemetry shutdown failure cannot replace an already rejected case."""
    try:
        heartbeat.close()
    except Exception as close_error:
        if pending_error is None:
            raise
        if getattr(pending_error, 'primary_error', None) is None:
            pending_error.primary_error = {'type': type(pending_error).__name__,
                                           'message': str(pending_error), 'stage': 'worker'}
        if getattr(pending_error, 'secondary_errors', None) is None:
            pending_error.secondary_errors = []
        pending_error.secondary_errors.append({'type': type(close_error).__name__,
                                               'message': str(close_error), 'stage': 'heartbeat_close'})


def evaluate_with_failure_export(evaluate, args, kwargs, directory, *, protocol_sha256, check,
                                 on_export_start=None):
    """Archive only already available evidence before propagating the first failure.

    The writer shares the existing case/aggregate guard. An export failure is
    secondary evidence and never changes the primary model rejection to PASS.
    """
    from assets.rollout_combination_diagnostic_runtime import CombinationDiagnosticFailure
    from assets.rollout_combination_failure_evidence import write_failure_evidence
    try:
        return evaluate(*args, **kwargs)
    except CombinationDiagnosticFailure as failure:
        # A field-call stop is sticky even if the next wall/RSS check succeeds.
        # State-hash cleanup may also have reported ResourceStop secondarily.
        observed_errors = [failure.primary_error, *failure.secondary_errors]
        resource_stopped = (getattr(failure, 'resource_stopped', False) is True or
                            any(error.get('type') == 'ResourceStop' for error in observed_errors))
        if resource_stopped:
            failure.resource_stopped = True
            failure.payload['diagnostic_report']['resource_stopped'] = True
            failure.payload['diagnostic_report']['export_skipped_reason'] = 'ResourceStop already observed'
            raise
        try:
            check()
            if on_export_start is not None:
                on_export_start()
            write_failure_evidence(directory, failure.payload,
                                   protocol_sha256=protocol_sha256, check=check,
                                   max_bytes=8 * 2**30, chunk_bytes=1 << 20,
                                   primary_error=failure.primary_error,
                                   secondary_errors=failure.secondary_errors)
            check()
        except Exception as export_error:
            failure.secondary_errors.append({'type': type(export_error).__name__,
                                             'message': str(export_error), 'stage': 'failure_export'})
            from utils.rollout_stage0_runtime import ResourceStop
            if isinstance(export_error, ResourceStop):
                failure.resource_stopped = True
                failure.payload['diagnostic_report']['resource_stopped'] = True
            print('failure evidence export incomplete: ' + type(export_error).__name__ + ': ' + str(export_error),
                  file=sys.stderr, flush=True)
        raise


def worker(protocol_path, root, output, *, expected_protocol_sha256):
    from assets.prepare_v5_rollout_combination_diagnostic import load_envelope, validate_protocol

    envelope = load_envelope(protocol_path)
    digest = file_sha256(protocol_path, limit=256 << 10)
    if digest != expected_protocol_sha256:
        raise ValueError('Protocol changed after parent validation')
    heartbeat = WorkerHeartbeat(output, envelope['cases'][0]['case_id'])
    active = {'device': None, 'guard': None}

    def telemetry():
        device, guard = active['device'], active['guard']
        if device is None:
            return (0, 0, 0)
        import torch
        return (int(torch.cuda.memory_allocated(device)), int(torch.cuda.memory_reserved(device)),
                int(guard.gradient_bytes) if guard is not None else 0)

    heartbeat.telemetry = telemetry
    heartbeat.start()
    worker_started = time.monotonic()
    aggregate_started = float(os.environ['DIFFSHEG_SUPERVISOR_STARTED_MONOTONIC'])
    first_case_started = float(os.environ['DIFFSHEG_SUPERVISOR_FIRST_CASE_STARTED'])
    try:
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        protocol, inputs_path, config_path, statistics_dir = validate_protocol(protocol_path, root=root)
        import numpy as np
        import torch
        from models.flow_matching import FlowMatching
        from assets.rollout_combination_diagnostic_runtime import evaluate_combination_case
        from assets.verify_v5_rollout_combination import save_case, verify_case

        device = initialize_cuda(protocol['budget'])
        active['device'] = device
        with heartbeat.lock:
            heartbeat.stage = 'load_model'
        model, optimizer, opt = load_research_state(root, protocol, config_path, statistics_dir, device)
        with np.load(inputs_path, allow_pickle=False) as archive:
            bank = {key: archive[key] for key in archive.files}
        sampler = FlowMatching(opt)
        sampler.set_axis_angle_stats(bank['aa_mean'], bank['aa_std'], 141)
        results = []
        for index, case in enumerate(protocol['cases']):
            started = first_case_started if index == 0 else time.monotonic()
            heartbeat.set_case(case['case_id'], 'case_started')
            case_budget = dict(protocol['budget'],
                               wall_time_seconds=protocol['budget']['case_wall_time_seconds'],
                               aggregate_wall_time_seconds=protocol['budget']['wall_time_seconds'],
                               max_field_calls=protocol['counts'][case['mode']]['total_field_calls'])
            guard = create_guard(case_budget, device, heartbeat, case_started=started,
                                 aggregate_started=aggregate_started)
            active['guard'] = guard
            print('case', case['case_id'], flush=True)
            report, generated, entry, raw = evaluate_with_failure_export(
                evaluate_combination_case,
                (model, optimizer, sampler, opt, bank, case, case_budget, guard),
                {'epoch': 10, 'expected_adam_step': 1510,
                 'tolerances': protocol['comparison_contract']['parameter_gradients']},
                output / 'failed_cases' / case['mode'], protocol_sha256=digest, check=guard.check,
                on_export_start=lambda: setattr(guard, 'stage', 'failure_evidence_export'))
            guard.stage = 'saving_raw_gradients'
            guard.check()
            report.update(protocol_sha256=digest, peak_host_rss_bytes=guard.peak_rss,
                          peak_cuda_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
                          peak_cuda_reserved_bytes=int(torch.cuda.max_memory_reserved(device)),
                          peak_cpu_gradient_storage_bytes=int(guard.peak_gradient_bytes),
                          elapsed_case_seconds_including_loading=guard.clock() - guard.started)
            saved = save_case(output, case, report, generated, entry, raw, protocol_sha256=digest)
            guard.check()
            saved['elapsed_case_seconds_including_saving'] = guard.clock() - guard.started
            del raw
            guard.gradient_bytes = 0
            gc.collect()
            guard.stage = 'saved_raw_coordinate_review'
            guard.check()
            verify_case(output, saved, case, protocol_sha256=digest)
            guard.check()
            saved['elapsed_case_seconds_including_saving'] = guard.clock() - guard.started
            results.append(saved)
            del report, generated, entry
            guard.gradient_bytes = 0
            gc.collect()
            torch.cuda.empty_cache()
            guard.stage = 'case_saved'
            guard.check()
        if file_sha256(root / protocol['checkpoint']['path']) != protocol['checkpoint']['sha256']:
            raise ValueError('Checkpoint bytes changed during the zero-update check')
        result = {'schema_version': 1, 'status': 'COMPLETE_REQUIRES_INDEPENDENT_REVIEW', 'protocol_sha256': digest,
                  'cases': results, 'optimizer_updates': 0, 'quality_admission': 'NOT_EVALUATED',
                  'training_authorized': False, 'worker_elapsed_seconds': time.monotonic() - worker_started,
                  'parent_elapsed_seconds': time.monotonic() - aggregate_started,
                  'runtime_environment': {'torch': torch.__version__, 'cuda': torch.version.cuda,
                                          'numpy': np.__version__, 'python': sys.version,
                                          'device': torch.cuda.get_device_name(device)}}
        write_json(output / 'result.json', result)
        guard.check()
        heartbeat.finish([case['case_id'] for case in protocol['cases']])
    finally:
        close_heartbeat_preserving_error(heartbeat, sys.exc_info()[1])


def review_worker(protocol_path, root, output, *, expected_protocol_sha256):
    """A separate CPU process rechecks the archive within the same hard budget."""
    heartbeat_dir = Path(os.environ['DIFFSHEG_SUPERVISOR_DIR'])
    if heartbeat_dir.resolve() != (output / 'review_supervision').resolve():
        raise ValueError('Independent review requires its owning supervisor')
    heartbeat = WorkerHeartbeat(heartbeat_dir, 'independent_review')
    heartbeat.start()
    try:
        if file_sha256(protocol_path, limit=256 << 10) != expected_protocol_sha256:
            raise ValueError('Protocol changed before independent review')
        from assets.verify_v5_rollout_combination_diagnostic import verify_run
        try:
            review = verify_run(protocol_path, output, root=root)
        except Exception as exc:
            review = {'passed': False, 'status': 'INDEPENDENT_REVIEW_FAILED',
                      'error_type': type(exc).__name__, 'reason': str(exc),
                      'optimizer_updates': 0, 'quality_admission': 'NOT_EVALUATED', 'training_authorized': False}
        write_json(output / 'independent_review.json', review)
        heartbeat.check()
        if review.get('passed') is not True:
            return 2
        heartbeat.finish(['independent_review'])
        return 0
    finally:
        close_heartbeat_preserving_error(heartbeat, sys.exc_info()[1])


def main(argv=None):
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--expected-protocol-sha256')
    parser.add_argument('--_worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--_review-worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.protocol, args.root = args.protocol.resolve(), args.root.resolve()
    if args._worker or args._review_worker:
        if args.out is None or args.expected_protocol_sha256 is None:
            parser.error('Internal worker requires output and the parent protocol digest')
        if args._worker and args._review_worker:
            parser.error('Internal worker roles are mutually exclusive')
        expected_directory = args.out.resolve() / 'review_supervision' if args._review_worker else args.out.resolve()
        if (not os.environ.get('DIFFSHEG_SUPERVISOR_NONCE') or
                os.environ.get('DIFFSHEG_SUPERVISOR_DIR') != str(expected_directory)):
            raise ValueError('An internal worker cannot run without its owning supervisor')
        try:
            if args._review_worker:
                return review_worker(args.protocol, args.root, args.out.resolve(),
                                     expected_protocol_sha256=args.expected_protocol_sha256)
            worker(args.protocol, args.root, args.out.resolve(),
                   expected_protocol_sha256=args.expected_protocol_sha256)
            return 0
        except Exception as exc:
            traceback.print_exc()
            if args.out.is_dir() and not (args.out / 'stopped.json').exists():
                write_json(args.out / 'stopped.json', {'status': 'STOP_INCOMPLETE',
                    'error_type': type(exc).__name__, 'reason': str(exc),
                    'primary_error': getattr(exc, 'primary_error', None),
                    'secondary_errors': getattr(exc, 'secondary_errors', []),
                    'resource_stopped': getattr(exc, 'resource_stopped', False),
                    'optimizer_updates': 0, 'quality_admission': 'NOT_EVALUATED', 'training_authorized': False})
            return 1

    from assets.prepare_v5_rollout_combination_diagnostic import load_envelope, validate_protocol
    # Broad checkpoint/source hashes belong to the already supervised worker.
    # The parent extracts only a size-bounded fixed envelope before launching.
    if args.execute:
        protocol = load_envelope(args.protocol)
    else:
        protocol, _, _, _ = validate_protocol(args.protocol, root=args.root)
    digest = file_sha256(args.protocol, limit=256 << 10)
    if args.expected_protocol_sha256 is not None and args.expected_protocol_sha256 != digest:
        raise ValueError('Expected frozen protocol digest differs')
    if not args.execute:
        print(json.dumps({'status': 'VALIDATED_NOT_EXECUTED', 'protocol_sha256': digest,
                          'cases': [case['case_id'] for case in protocol['cases']],
                          'budget': protocol['budget'], 'optimizer_updates': 0,
                          'quality_admission': 'NOT_EVALUATED', 'training_authorized': False}))
        return 0
    output = (args.out or args.protocol.parent / 'run_v1').resolve()
    if output == args.root or args.root not in output.parents or args.protocol.parent == output:
        raise ValueError('Execution output must be a fresh directory inside the repository')
    output.mkdir(parents=True, exist_ok=False)
    from utils.rollout_process_supervisor import BUDGET_KEYS, supervise_worker
    command = [sys.executable, str(Path(__file__).resolve()), '--protocol', str(args.protocol),
               '--root', str(args.root), '--out', str(output), '--_worker',
               '--expected-protocol-sha256', digest]
    parent_budget = dict({key: value for key, value in protocol['budget'].items() if key in BUDGET_KEYS},
                         case_ids=[case['case_id'] for case in protocol['cases']],
                         aggregate_started_monotonic=started)
    receipt = supervise_worker(command, output, parent_budget, cwd=args.root)
    write_json(output / 'parent_receipt.json', receipt)
    if (receipt.get('completed') is not True or receipt.get('exit_code') != 0
            or receipt.get('cleanup_verified') is not True):
        write_json(output / 'acceptance_receipt.json', {'accepted': False, 'stage': 'gpu_worker',
                   'protocol_sha256': digest, 'reason': receipt.get('stop_reason')})
        print(json.dumps({'status': 'STOP_INCOMPLETE', 'reason': receipt.get('stop_reason')}))
        return 2
    review_directory = output / 'review_supervision'
    review_directory.mkdir(exist_ok=False)
    review_command = [sys.executable, str(Path(__file__).resolve()), '--protocol', str(args.protocol),
                      '--root', str(args.root), '--out', str(output), '--_review-worker',
                      '--expected-protocol-sha256', digest]
    review_budget = dict(parent_budget, case_ids=['independent_review'])
    review_receipt = supervise_worker(review_command, review_directory, review_budget, cwd=args.root)
    write_json(output / 'review_parent_receipt.json', review_receipt)
    if (review_receipt.get('completed') is not True or review_receipt.get('exit_code') != 0
            or review_receipt.get('cleanup_verified') is not True):
        write_json(output / 'acceptance_receipt.json', {'accepted': False, 'stage': 'independent_review',
                   'protocol_sha256': digest, 'reason': review_receipt.get('stop_reason')})
        print(json.dumps({'status': 'STOP_INCOMPLETE', 'reason': review_receipt.get('stop_reason'),
                          'stage': 'independent_review'}))
        return 2
    review = json.loads((output / 'independent_review.json').read_text(encoding='utf-8'))
    if time.monotonic() - started >= protocol['budget']['wall_time_seconds']:
        write_json(output / 'acceptance_receipt.json', {'accepted': False, 'stage': 'parent_acceptance',
                   'protocol_sha256': digest, 'reason': 'Aggregate deadline before final acceptance'})
        print(json.dumps({'status': 'STOP_INCOMPLETE', 'reason': 'Aggregate deadline before final parent acceptance'}))
        return 2
    acceptance = {'accepted': review.get('passed') is True,
               'protocol_sha256': digest, 'elapsed_parent_seconds': time.monotonic() - started,
               'independent_review_sha256': file_sha256(output / 'independent_review.json'),
               'review_parent_receipt_sha256': file_sha256(output / 'review_parent_receipt.json'),
               'optimizer_updates': 0, 'quality_admission': 'NOT_EVALUATED', 'training_authorized': False}
    acceptance_path = output / 'acceptance_receipt.json'
    write_json(acceptance_path, acceptance)
    if time.monotonic() - started >= protocol['budget']['wall_time_seconds']:
        acceptance.update(accepted=False, reason='Aggregate deadline during final receipt seal',
                          elapsed_parent_seconds=time.monotonic() - started)
        temporary = output / 'acceptance_rejected.pending'
        write_json(temporary, acceptance)
        os.replace(temporary, acceptance_path)
        print(json.dumps({'status': 'STOP_INCOMPLETE', 'reason': acceptance['reason']}))
        return 2
    print(json.dumps(review, allow_nan=False))
    return 0 if review.get('passed') is True else 2


if __name__ == '__main__':
    raise SystemExit(main())
