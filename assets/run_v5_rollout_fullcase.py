"""E157 bounded complete optimized replay; default validates without CUDA.

Exactly one frozen self-history case, complete saved Adam, ten independent
gradient components and 45 comparisons. No optimizer update or training step.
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
COUNTS = {'total': 9000, 'checkpoint_model_forward_calls_total': 8000,
          'checkpoint_forward_network_calls': 1000}


def validate_fullcase_report(report, calls, *, expected_parameter_count=None):
    """Reject partial diagnostics before writing their completion artifact."""
    gradients, counts = report['gradients'], report['sampler_counts']
    if (calls != 9000 or counts != {'model_forward_calls_total': 8000,
            'forward_network_calls': 1000, 'rk4_steps_per_window': 50,
            'nfe_per_complete_window': 200, 'gradient_windows': 4, 'warmup_windows': 1}):
        raise RuntimeError('Complete optimized self-history field-call counts differ')
    expected_pairs = [(left, right) for index, left in enumerate(COMPONENTS) for right in COMPONENTS[index+1:]]
    if (list(gradients['components']) != list(COMPONENTS)
            or [(item['left'], item['right']) for item in gradients['pairwise']] != expected_pairs):
        raise RuntimeError('All ten components and 45 distinct ordered comparisons are required')
    if expected_parameter_count is not None and gradients['parameter_tensor_count'] != expected_parameter_count:
        raise RuntimeError('Complete saved model parameter count differs')
    if (report.get('state_unchanged') is not True or report.get('optimizer_updates') != 0
            or report.get('training_authorized') is not False or report.get('quality_admission') != 'NOT_EVALUATED'):
        raise RuntimeError('Verified zero-update full-case report is required')
    json.dumps(report, allow_nan=False)


def evaluate_and_save_case(model, optimizer, sampler, opt, bank, case, budget, guard, reference,
                           output, *, epoch, journal, expected_adam_step, expected_parameter_count=None):
    """Call the unchanged E155 evaluator and bind its exclusive artifacts."""
    import numpy as np
    from assets.evaluate_v5_rollout_stage0_optimized import evaluate_verified_case, save_verified_case
    if (case['mode'] != 'self_history' or case['window_indices'] != [1, 2, 3, 4]
            or case['warmup_window_indices'] != [0] or guard.calls != 0
            or budget['max_field_calls'] != 9000):
        raise ValueError('A fresh 9000-call full self-history replay is required')
    if (not isinstance(reference, np.ndarray) or reference.dtype != np.float32
            or reference.shape != (1, 40, 192) or not np.isfinite(reference).all()):
        raise ValueError('Finite float32 archived committed-motion reference is required')
    parameters = validate_adam(model, optimizer, expected_adam_step=expected_adam_step)
    if expected_parameter_count is not None and len(parameters) != expected_parameter_count:
        raise ValueError('Complete saved model parameter count differs')
    started = time.monotonic()
    report, generated, history = evaluate_verified_case(model, optimizer, sampler, opt, bank, case,
        budget, guard, epoch=epoch, journal=journal, expected_adam_step=expected_adam_step)
    evaluator_seconds = time.monotonic()-started
    validate_fullcase_report(report, guard.calls, expected_parameter_count=expected_parameter_count)
    reference_max_abs = float(np.max(np.abs(generated-reference)))
    if (not math.isfinite(reference_max_abs) or generated.dtype != reference.dtype
            or generated.shape != reference.shape or generated.tobytes() != reference.tobytes()):
        raise RuntimeError('Archived committed-motion parity failed')
    started = time.monotonic()
    report_path = save_verified_case(output, case, report, generated, history,
                                     protocol_sha256=journal.protocol_sha256)
    saved = json.loads(report_path.read_text(encoding='utf-8'))
    report_artifact = {'path': report_path.relative_to(Path(output)).as_posix(),
                       'sha256': file_sha256(report_path)}
    guard.check()
    journal.record(case['case_id'], 'artifacts_saved', field_calls=guard.calls,
        details={'report': report_artifact, 'artifacts_sha256': saved['artifacts_sha256'],
                 'reference_max_abs': reference_max_abs})
    save_seconds = time.monotonic()-started
    return {'status': 'FULL_CASE_COMPLETE_REQUIRES_REVIEW', 'case': deepcopy(case),
        'protocol_sha256': journal.protocol_sha256, 'counts': dict(COUNTS), 'report': report_artifact,
        'artifacts_sha256': saved['artifacts_sha256'], 'reference_max_abs': reference_max_abs,
        'state_unchanged': True, 'state_identities': report['state_identities'],
        'array_value_sha256': report['array_value_sha256'], 'saved_entry_history': True,
        'phase_journal_head_sha256': journal.head_sha256, 'expected_adam_step': expected_adam_step,
        'adam_parameter_count': len(parameters), 'epoch': epoch,
        'cpu_gradient_storage_bytes': report['gradients']['cpu_storage_bytes'],
        'timing_seconds': {'evaluator_verified': evaluator_seconds,
            'evaluator_diagnostics': report['timing_seconds']['whole_case'],
            'state_verification_and_wrapper_overhead': evaluator_seconds-report['timing_seconds']['whole_case'],
            'save_and_bind_artifacts': save_seconds},
        'field_call_scope': '9000 RK4 forward and recompute calls; excludes one batch-4 CFM forward',
        'optimizer_updates': 0, 'stage0_cases_completed': 1, 'distinct_coverage_additions': 0,
        'full_eight_case_run_completed': False, 'quality_admission': 'NOT_EVALUATED',
        'training_authorized': False}


def worker(protocol_path, root, output, *, parent_started):
    worker_started = time.monotonic()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    from assets.prepare_v5_rollout_fullcase import load_envelope, validate_protocol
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
        reference = np.load(reference_path, allow_pickle=False)
        sampler = FlowMatching(opt); sampler.set_axis_angle_stats(bank['aa_mean'], bank['aa_std'], 141)
        loading_seconds = time.monotonic()-worker_started
        result = evaluate_and_save_case(model, optimizer, sampler, opt, bank, case, budget, guard,
            reference, output, epoch=epoch, journal=journal,
            expected_adam_step=old['checkpoint']['expected_adam_step'], expected_parameter_count=552)
        result['timing_seconds']['worker_validation_imports_loading'] = loading_seconds
        result.update(phase_journal_sha256=file_sha256(output/'phase_journal.jsonl'),
            reference_array_sha256=file_sha256(reference_path),
            peak_host_rss_bytes_process=guard.peak_rss,
            peak_cuda_allocated_bytes_process=torch.cuda.max_memory_allocated(device),
            peak_cuda_reserved_bytes_process=torch.cuda.max_memory_reserved(device),
            elapsed_since_parent_start_seconds=guard.check(),
            worker_elapsed_seconds=time.monotonic()-worker_started,
            runtime_environment={'torch': torch.__version__, 'cuda': torch.version.cuda, 'numpy': np.__version__,
                                 'python': sys.version, 'device': torch.cuda.get_device_name(device)})
        write_json(output/'result.json', result)
        guard.check()


def _confined_artifact(output, relative):
    if not isinstance(relative, str):
        raise ValueError('Artifact path must be a string')
    value = PurePosixPath(relative)
    if value.is_absolute() or '..' in value.parts or '\\' in relative or ':' in relative:
        raise ValueError('Artifact path escapes output')
    path = (output/relative).resolve()
    if output.resolve() not in path.parents:
        raise ValueError('Artifact path escapes output')
    return path


def validate_worker_completion(output, digest, protocol):
    """Lightweight parent sealing: no torch import or model deserialization."""
    if any((output/name).exists() for name in ('stopped.json', 'watchdog_stop.json')):
        raise ValueError('A stopped run cannot complete')
    result = json.loads((output/'result.json').read_text(encoding='utf-8'))
    if (result['status'] != 'FULL_CASE_COMPLETE_REQUIRES_REVIEW'
            or result['protocol_sha256'] != digest or result['case'] != protocol['case']
            or result['counts'] != COUNTS or result['optimizer_updates'] != 0
            or result['training_authorized'] is not False or result['state_unchanged'] is not True
            or result['full_eight_case_run_completed'] is not False
            or result['stage0_cases_completed'] != 1 or result['distinct_coverage_additions'] != 0):
        raise ValueError('Worker completion receipt is inconsistent')
    report_path = _confined_artifact(output, result['report']['path'])
    if result['report']['path'] != protocol['case']['case_id']+'.json' or file_sha256(report_path) != result['report']['sha256']:
        raise ValueError('Saved report hash or case identity differs')
    report = json.loads(report_path.read_text(encoding='utf-8'))
    validate_fullcase_report(report, 9000, expected_parameter_count=552)
    if (report['protocol_sha256'] != digest or report['case'] != protocol['case']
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
    from assets.prepare_v5_rollout_fullcase import load_envelope, validate_protocol
    if args._worker:
        if args.out is None or args._parent_started is None or not math.isfinite(args._parent_started):
            parser.error('Internal worker requires output and parent monotonic start')
        try:
            worker(args.protocol, args.root, args.out, parent_started=args._parent_started)
            return 0
        except Exception as exc:
            write_json(args.out/'stopped.json', {'status': 'FULL_CASE_STOPPED_INCOMPLETE',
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
            write_json(output/'watchdog_stop.json', {'status': 'FULL_CASE_WALL_CAP_STOPPED_INCOMPLETE',
                'deadline_seconds': cap, 'elapsed_parent_seconds': time.monotonic()-started,
                'optimizer_updates': 0, 'stage0_cases_completed': 0, 'training_authorized': False})
            return 2
    receipt = {'status': 'WORKER_STOPPED_INCOMPLETE', 'child_exit_code': code, 'protocol_sha256': digest,
               'deadline_seconds': cap, 'optimizer_updates': 0, 'stage0_cases_completed': 0, 'training_authorized': False}
    if code == 0:
        try:
            result = validate_worker_completion(output, digest, protocol)
            receipt.update(status='WORKER_COMPLETED_REQUIRES_REVIEW', result_sha256=file_sha256(output/'result.json'),
                           phase_journal_head_sha256=result['phase_journal_head_sha256'], stage0_cases_completed=1)
        except Exception as exc:
            receipt.update(reason=str(exc)); code = 1
    receipt['elapsed_parent_seconds'] = time.monotonic()-started
    if receipt['elapsed_parent_seconds'] > cap:
        receipt['status'] = 'FULL_CASE_WALL_CAP_STOPPED_INCOMPLETE'; code = 2
    write_json(output/'parent_receipt.json', receipt)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
