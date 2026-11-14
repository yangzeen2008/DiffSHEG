"""E158 bounded five-case tail, serial isolated workers and zero updates.

Default validation never imports torch. The one parent budget includes source
hashing, loading, saved artifacts and model-free review; it never retries.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assets.run_v5_rollout_cost_probe import create_guard, file_sha256, validate_adam, write_json

COMPONENTS = ('cfm_main', 'original_total', 'gesture_pose', 'gesture_velocity',
              'gesture_acceleration', 'gesture_jerk', 'face_reconstruction',
              'face_velocity', 'face_acceleration', 'face_jerk')
COUNTS = {
    'cold_start': {'total': 8600, 'checkpoint_model_forward_calls_total': 7800,
                   'checkpoint_forward_network_calls': 800},
    'self_history': {'total': 9000, 'checkpoint_model_forward_calls_total': 8000,
                     'checkpoint_forward_network_calls': 1000},
}


def case_budget(protocol, case):
    budget = dict(protocol['budget'])
    budget['wall_time_seconds'] = budget['case_wall_time_seconds']
    budget['max_field_calls'] = budget['case_max_field_calls'][case['mode']]
    budget['max_cases'] = 1
    return budget


def validate_case_report(report, calls, *, expected_parameter_count=None):
    """Reject incomplete diagnostics before any completion artifact is saved."""
    mode = report['case']['mode']; expected = COUNTS[mode]
    gradients, counts = report['gradients'], report['sampler_counts']
    if (calls != expected['total'] or counts != {
            'model_forward_calls_total': expected['checkpoint_model_forward_calls_total'],
            'forward_network_calls': expected['checkpoint_forward_network_calls'],
            'rk4_steps_per_window': 50, 'nfe_per_complete_window': 200,
            'gradient_windows': 4, 'warmup_windows': int(mode == 'self_history')}):
        raise RuntimeError('Complete optimized field-call counts differ')
    pairs = [(left, right) for index, left in enumerate(COMPONENTS) for right in COMPONENTS[index+1:]]
    if (list(gradients['components']) != list(COMPONENTS)
            or [(row['left'], row['right']) for row in gradients['pairwise']] != pairs):
        raise RuntimeError('All ten components and 45 distinct ordered comparisons are required')
    if expected_parameter_count is not None and gradients['parameter_tensor_count'] != expected_parameter_count:
        raise RuntimeError('Complete saved model parameter count differs')
    if (report.get('state_unchanged') is not True or report.get('optimizer_updates') != 0
            or report.get('training_authorized') is not False or report.get('quality_admission') != 'NOT_EVALUATED'):
        raise RuntimeError('Verified zero-update tail-case report is required')
    json.dumps(report, allow_nan=False)


def evaluate_and_save_case(model, optimizer, sampler, opt, bank, case, budget, guard,
                           output, *, epoch, journal, expected_adam_step, expected_parameter_count=None):
    """Reuse E155 unchanged, including its cold None and actual self entry."""
    from assets.evaluate_v5_rollout_stage0_optimized import evaluate_verified_case, save_verified_case
    cold = case['mode'] == 'cold_start'
    if (case['mode'] not in COUNTS
            or case['window_indices'] != ([0, 1, 2, 3] if cold else [1, 2, 3, 4])
            or case['warmup_window_indices'] != ([] if cold else [0])
            or guard.calls != 0 or budget['max_field_calls'] != COUNTS[case['mode']]['total']):
        raise ValueError('A fresh complete frozen cold/self replay is required')
    parameters = validate_adam(model, optimizer, expected_adam_step=expected_adam_step)
    if expected_parameter_count is not None and len(parameters) != expected_parameter_count:
        raise ValueError('Complete saved model parameter count differs')
    started = time.monotonic()
    report, generated, history = evaluate_verified_case(model, optimizer, sampler, opt, bank, case,
        budget, guard, epoch=epoch, journal=journal, expected_adam_step=expected_adam_step)
    evaluator_seconds = time.monotonic()-started
    validate_case_report(report, guard.calls, expected_parameter_count=expected_parameter_count)
    started = time.monotonic()
    report_path = save_verified_case(output, case, report, generated, history,
                                    protocol_sha256=journal.protocol_sha256)
    saved = json.loads(report_path.read_text(encoding='utf-8'))
    artifact = {'path': report_path.relative_to(Path(output)).as_posix(), 'sha256': file_sha256(report_path)}
    guard.check()
    journal.record(case['case_id'], 'artifacts_saved', field_calls=guard.calls,
                   details={'report': artifact, 'artifacts_sha256': saved['artifacts_sha256']})
    return {'status': 'TAIL_CASE_COMPLETE_REQUIRES_REVIEW', 'case': deepcopy(case),
        'protocol_sha256': journal.protocol_sha256, 'counts': dict(COUNTS[case['mode']]), 'report': artifact,
        'artifacts_sha256': saved['artifacts_sha256'], 'state_unchanged': True,
        'state_identities': report['state_identities'], 'array_value_sha256': report['array_value_sha256'],
        'saved_entry_history': not cold, 'phase_journal_head_sha256': journal.head_sha256,
        'expected_adam_step': expected_adam_step, 'adam_parameter_count': len(parameters), 'epoch': epoch,
        'cpu_gradient_storage_bytes': report['gradients']['cpu_storage_bytes'],
        'timing_seconds': {'evaluator_verified': evaluator_seconds,
            'evaluator_diagnostics': report['timing_seconds']['whole_case'],
            'state_verification_and_wrapper_overhead': evaluator_seconds-report['timing_seconds']['whole_case'],
            'save_and_bind_artifacts': time.monotonic()-started},
        'field_call_scope': str(guard.calls)+' RK4 forward and recompute calls; excludes one batch-4 CFM forward',
        'cfm_forward_calls_outside_guard': 1, 'cfm_parameter_vjps_outside_guard': 2,
        'optimizer_updates': 0, 'stage0_cases_completed': 1, 'distinct_coverage_additions': 1,
        'full_eight_case_run_completed': False, 'quality_admission': 'NOT_EVALUATED', 'training_authorized': False}


def worker(protocol_path, root, output, *, case_index, parent_started, case_started):
    worker_started = time.monotonic()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    from assets.prepare_v5_rollout_tail import load_envelope, validate_protocol
    envelope = load_envelope(protocol_path); digest = file_sha256(protocol_path)
    if type(case_index) is not int or not 0 <= case_index < len(envelope['cases']):
        raise ValueError('Worker case index is outside the frozen tail')
    case = envelope['cases'][case_index]; budget = case_budget(envelope, case)
    import gc
    import numpy as np
    import torch
    from models.flow_matching import FlowMatching
    from models.transformer import UniDiffuser
    from utils.rotation_contract import validate_training_logic_checkpoint
    from utils.rollout_stage0_optimized_runtime import PhaseJournal
    device = torch.device('cuda:0')
    with PhaseJournal(output/'phase_journal.jsonl', protocol_sha256=digest) as journal:
        journal.record(case['case_id'], 'worker_started', field_calls=0,
                       details={'parent_elapsed_seconds': time.monotonic()-parent_started})
        protocol, old, inputs_path = validate_protocol(protocol_path, root=root)
        journal.record(case['case_id'], 'validated', field_calls=0,
                       details={'parent_elapsed_seconds': time.monotonic()-parent_started})
        if not torch.cuda.is_available():
            raise RuntimeError('Execution requires CUDA; validation is CPU-only')
        torch.cuda.init(); torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
        free, total = torch.cuda.mem_get_info(device)
        if free < budget['min_cuda_free_bytes'] or total < budget['cuda_allocated_bytes']:
            raise RuntimeError('Insufficient free CUDA memory for the frozen resource protocol')
        torch.cuda.set_per_process_memory_fraction(budget['cuda_allocated_bytes']/total, device)
        torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        guard = create_guard(budget, device, started=case_started); guard.check()
        journal.record(case['case_id'], 'runtime_ready', field_calls=0,
                       details={'peak_host_rss_bytes_process': guard.peak_rss})
        source = torch.load(str(root/old['checkpoint']['path']), map_location='cpu', weights_only=True, mmap=True)
        if not isinstance(source.get('config'), dict) or not source.get('opt_encoder', {}).get('state'):
            raise RuntimeError('Complete saved config and Adam state are required')
        config = source['config']; validate_training_logic_checkpoint(config)
        old_dir = (root/protocol['source_protocol']['path']).parent
        if config != json.loads((old_dir/old['local_config_bundle_path']).read_text(encoding='utf-8')):
            raise RuntimeError('Saved checkpoint config differs from the frozen configuration')
        if type(source.get('ep')) is not int or source['ep'] != 9:
            raise RuntimeError('The frozen E9 checkpoint epoch is required')
        epoch = source['ep']+1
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
        parameters = validate_adam(model, optimizer, expected_adam_step=old['checkpoint']['expected_adam_step'])
        if len(parameters) != 552:
            raise RuntimeError('Complete checkpoint must contain 552 parameter tensors')
        del source; gc.collect(); guard.check()
        journal.record(case['case_id'], 'state_loaded', field_calls=0,
            details={'peak_host_rss_bytes_process': guard.peak_rss,
                     'peak_cuda_allocated_bytes_process': torch.cuda.max_memory_allocated(device),
                     'peak_cuda_reserved_bytes_process': torch.cuda.max_memory_reserved(device)})
        with np.load(inputs_path, allow_pickle=False) as archive:
            bank = {key: archive[key] for key in archive.files}
        sampler = FlowMatching(opt); sampler.set_axis_angle_stats(bank['aa_mean'], bank['aa_std'], 141)
        loading_seconds = time.monotonic()-worker_started
        result = evaluate_and_save_case(model, optimizer, sampler, opt, bank, case, budget, guard,
            output, epoch=epoch, journal=journal, expected_adam_step=old['checkpoint']['expected_adam_step'],
            expected_parameter_count=552)
        result['timing_seconds']['worker_validation_imports_loading'] = loading_seconds
        result.update(case_index=case_index, phase_journal_sha256=file_sha256(output/'phase_journal.jsonl'),
            peak_host_rss_bytes_process=guard.peak_rss,
            peak_cuda_allocated_bytes_process=torch.cuda.max_memory_allocated(device),
            peak_cuda_reserved_bytes_process=torch.cuda.max_memory_reserved(device),
            elapsed_since_parent_start_seconds=time.monotonic()-parent_started,
            elapsed_since_case_start_seconds=guard.check(), worker_elapsed_seconds=time.monotonic()-worker_started,
            runtime_environment={'torch': torch.__version__, 'cuda': torch.version.cuda, 'numpy': np.__version__,
                                 'python': sys.version, 'device': torch.cuda.get_device_name(device)})
        write_json(output/'result.json', result); guard.check()


def _confined_artifact(output, relative):
    if not isinstance(relative, str) or not relative:
        raise ValueError('Artifact path must be a string')
    value = PurePosixPath(relative)
    if value.is_absolute() or '..' in value.parts or '\\' in relative or ':' in relative or value.as_posix() != relative:
        raise ValueError('Artifact path escapes output')
    path = (output/relative).resolve()
    if output.resolve() not in path.parents:
        raise ValueError('Artifact path escapes output')
    return path


def validate_worker_completion(output, digest, case, case_index):
    """Lightweight sealing, followed by the independent numerical reviewer."""
    if any((output/name).exists() for name in ('stopped.json', 'watchdog_stop.json')):
        raise ValueError('A stopped run cannot complete')
    result = json.loads((output/'result.json').read_text(encoding='utf-8'))
    if (result['status'] != 'TAIL_CASE_COMPLETE_REQUIRES_REVIEW'
            or result['protocol_sha256'] != digest or result['case'] != case or result['case_index'] != case_index
            or result['counts'] != COUNTS[case['mode']] or result['optimizer_updates'] != 0
            or result['training_authorized'] is not False or result['state_unchanged'] is not True
            or result['full_eight_case_run_completed'] is not False
            or result['stage0_cases_completed'] != 1 or result['distinct_coverage_additions'] != 1):
        raise ValueError('Worker completion receipt is inconsistent')
    report_path = _confined_artifact(output, result['report']['path'])
    if result['report']['path'] != case['case_id']+'.json' or file_sha256(report_path) != result['report']['sha256']:
        raise ValueError('Saved report hash or case identity differs')
    report = json.loads(report_path.read_text(encoding='utf-8'))
    validate_case_report(report, COUNTS[case['mode']]['total'], expected_parameter_count=552)
    if (report['protocol_sha256'] != digest or report['case'] != case
            or report['artifacts_sha256'] != result['artifacts_sha256']
            or report['state_identities'] != result['state_identities']
            or report['array_value_sha256'] != result['array_value_sha256']):
        raise ValueError('Report and completion identity differ')
    for relative, expected in result['artifacts_sha256'].items():
        if file_sha256(_confined_artifact(output, relative)) != expected:
            raise ValueError('Saved motion artifact hash differs')
    if file_sha256(output/'phase_journal.jsonl') != result['phase_journal_sha256']:
        raise ValueError('Phase journal file hash differs')
    return result


class ParentStop(RuntimeError):
    def __init__(self, reason, code=1):
        super().__init__(reason); self.code = code


def run_parent(protocol_path, root, output):
    """Exactly five serial owned children; every reviewed case consumes time."""
    started = time.monotonic()  # Includes envelope/full hashes and all reviews.
    output.mkdir(parents=True, exist_ok=False)
    completed, children_started, digest = [], 0, None
    cap, case_cap = 7200, 1800
    try:
        from assets.prepare_v5_rollout_tail import load_envelope, validate_protocol
        from assets.verify_v5_rollout_tail import _review_case_validated
        protocol = load_envelope(protocol_path)
        cap, case_cap = protocol['budget']['wall_time_seconds'], protocol['budget']['case_wall_time_seconds']
        digest = file_sha256(protocol_path)
        validated, _, inputs_path = validate_protocol(protocol_path, root=root)
        if protocol != validated:
            raise ParentStop('Protocol changed during validation')
        for index, case in enumerate(protocol['cases']):
            remaining = cap-(time.monotonic()-started)
            if remaining < protocol['budget']['start_next_case_min_remaining_seconds']:
                raise ParentStop('Less than 1800 seconds remain; next case was not started', 2)
            case_started = time.monotonic()
            directory = output/'cases'/str(index+1).zfill(2)
            directory.mkdir(parents=True, exist_ok=False)
            command = [sys.executable, str(Path(__file__).resolve()), '--protocol', str(protocol_path),
                '--root', str(root), '--out', str(directory), '--_worker', '--_case-index', str(index),
                '--_parent-started', repr(started), '--_case-started', repr(case_started)]
            flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0) if os.name == 'nt' else 0
            with (directory/'worker.log').open('x', encoding='utf-8') as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
                children_started += 1
                try:
                    remaining = min(case_cap-(time.monotonic()-case_started), cap-(time.monotonic()-started))
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(command, remaining)
                    code = process.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    process.kill(); process.wait()
                    write_json(directory/'watchdog_stop.json', {'status': 'TAIL_CASE_WALL_CAP_STOPPED_INCOMPLETE',
                        'deadline_seconds': case_cap, 'elapsed_parent_seconds': time.monotonic()-case_started,
                        'optimizer_updates': 0, 'stage0_cases_completed': 0, 'training_authorized': False})
                    raise ParentStop('Owned case worker exceeded its remaining wall budget', 2)
            receipt = {'status': 'WORKER_STOPPED_INCOMPLETE', 'child_exit_code': code, 'protocol_sha256': digest,
                'case_index': index, 'deadline_seconds': case_cap, 'optimizer_updates': 0,
                'stage0_cases_completed': 0, 'training_authorized': False}
            if code == 0:
                try:
                    result = validate_worker_completion(directory, digest, case, index)
                    receipt.update(status='WORKER_COMPLETED_REQUIRES_REVIEW', result_sha256=file_sha256(directory/'result.json'),
                        phase_journal_head_sha256=result['phase_journal_head_sha256'], stage0_cases_completed=1)
                except Exception as exc:
                    receipt['reason'] = str(exc); code = 1
            receipt.update(elapsed_parent_seconds=time.monotonic()-case_started,
                           aggregate_parent_elapsed_seconds=time.monotonic()-started)
            if receipt['elapsed_parent_seconds'] > case_cap or receipt['aggregate_parent_elapsed_seconds'] > cap:
                receipt['status'] = 'TAIL_CASE_WALL_CAP_STOPPED_INCOMPLETE'; code = 2
            write_json(directory/'parent_receipt.json', receipt)
            if code:
                raise ParentStop('Case '+str(index)+' did not complete; all later cases stopped', 2 if code == 2 else 1)
            review = _review_case_validated(protocol, protocol_path, directory, inputs_path, index, root=root)
            write_json(directory/'case_review.json', review)
            if review.get('status') != 'PASS_COMPLETE_TAIL_CASE_DIAGNOSTICS_ONLY':
                raise ParentStop('Independent case review failed; all later cases stopped')
            def artifact(path):
                return {'path': path.relative_to(output).as_posix(), 'sha256': file_sha256(path)}
            completed_case = {'case_index': index, 'case_id': case['case_id'],
                'directory': directory.relative_to(output).as_posix(),
                'result': artifact(directory/'result.json'), 'parent_receipt': artifact(directory/'parent_receipt.json'),
                'case_review': artifact(directory/'case_review.json'), 'phase_journal': artifact(directory/'phase_journal.jsonl'),
                'report': artifact(_confined_artifact(directory, result['report']['path'])),
                'artifacts_sha256': {(directory/relative).relative_to(output).as_posix(): value
                                     for relative, value in result['artifacts_sha256'].items()},
                'field_calls': result['counts']['total']}
            review_finished = time.monotonic()
            if review_finished-case_started > case_cap or review_finished-started > cap:
                raise ParentStop('Case review and sealing exceeded the wall budget; all later cases stopped', 2)
            completed_case.update(case_elapsed_including_review_seconds=review_finished-case_started,
                                  aggregate_elapsed_after_review_seconds=review_finished-started)
            completed.append(completed_case)
        if len(completed) != 5 or sum(row['field_calls'] for row in completed) != 44200:
            raise ParentStop('The aggregate requires exactly five reviewed cases and 44200 field calls')
        elapsed = time.monotonic()-started
        if elapsed > cap:
            raise ParentStop('Aggregate sealing exceeded the wall budget', 2)
        aggregate = {'status': 'TAIL_FIVE_CASES_COMPLETE_REQUIRES_REVIEW', 'protocol_sha256': digest,
            'cases': completed, 'counts': {'total': 44200, 'per_case': [row['field_calls'] for row in completed],
                'cfm_forward_calls_outside_guard': 5, 'cfm_parameter_vjps_outside_guard': 10},
            'completed_case_ids': [row['case_id'] for row in completed], 'state_unchanged': True,
            'stage0_cases_completed': 5, 'distinct_coverage_additions': 5, 'full_tail_run_completed': True,
            'full_eight_case_run_completed': False, 'optimizer_updates': 0, 'quality_admission': 'NOT_EVALUATED',
            'training_authorized': False, 'elapsed_parent_seconds': elapsed}
        write_json(output/'result.json', aggregate)
        result_digest = file_sha256(output/'result.json')
        elapsed = time.monotonic()-started
        if elapsed > cap:
            raise ParentStop('Aggregate artifact sealing exceeded the wall budget', 2)
        write_json(output/'parent_receipt.json', {'status': 'TAIL_PARENT_COMPLETED_REQUIRES_REVIEW',
            'protocol_sha256': digest, 'deadline_seconds': cap, 'result_sha256': result_digest,
            'stage0_cases_completed': 5, 'child_processes_started': children_started, 'elapsed_parent_seconds': elapsed,
            'optimizer_updates': 0, 'training_authorized': False})
        return 0
    except Exception as exc:
        code = exc.code if isinstance(exc, ParentStop) else 1
        stopped = {'status': 'TAIL_PARENT_STOPPED_INCOMPLETE', 'protocol_sha256': digest,
            'deadline_seconds': cap, 'elapsed_parent_seconds': time.monotonic()-started,
            'stage0_cases_completed': len(completed), 'completed_case_ids': [row['case_id'] for row in completed],
            'child_processes_started': children_started, 'error_type': type(exc).__name__, 'reason': str(exc),
            'optimizer_updates': 0, 'quality_admission': 'NOT_EVALUATED', 'training_authorized': False}
        write_json(output/'stopped.json', stopped)
        if not (output/'parent_receipt.json').exists():
            write_json(output/'parent_receipt.json', stopped)
        return code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--_worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--_case-index', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--_parent-started', type=float, help=argparse.SUPPRESS)
    parser.add_argument('--_case-started', type=float, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.protocol, args.root = args.protocol.resolve(), args.root.resolve()
    if args._worker:
        starts = (args._parent_started, args._case_started)
        if args.out is None or args._case_index is None or any(value is None or not math.isfinite(value) for value in starts):
            parser.error('Internal worker requires output, case index and both monotonic starts')
        try:
            worker(args.protocol, args.root, args.out, case_index=args._case_index,
                   parent_started=args._parent_started, case_started=args._case_started)
            return 0
        except Exception as exc:
            write_json(args.out/'stopped.json', {'status': 'TAIL_CASE_STOPPED_INCOMPLETE',
                'error_type': type(exc).__name__, 'reason': str(exc), 'optimizer_updates': 0,
                'stage0_cases_completed': 0, 'quality_admission': 'NOT_EVALUATED', 'training_authorized': False})
            return 1
    if not args.execute:
        from assets.prepare_v5_rollout_tail import validate_protocol
        protocol, _, _ = validate_protocol(args.protocol, root=args.root)
        print(json.dumps({'status': 'VALIDATED_NOT_EXECUTED', 'cases': protocol['cases'],
                          'budget': protocol['budget'], 'training_authorized': False}))
        return 0
    return run_parent(args.protocol, args.root, (args.out or args.protocol.parent/'run').resolve())


if __name__ == '__main__':
    raise SystemExit(main())
