"""E163 full-component cold diagnostic. Validate by default, execute explicitly."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def write(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def evaluate_and_export(evaluate, args, kwargs, writer):
    """Keep first mathematical failure; never complete exports after ResourceStop."""
    from assets.rollout_component_diagnostic_runtime import ComponentDiagnosticFailure
    try:
        report, generated, entry, raw = evaluate(*args, endpoint_observer=writer.observe, **kwargs)
    except ComponentDiagnosticFailure as failure:
        diagnostic = failure.payload['diagnostic_report']
        errors = [failure.primary_error, *failure.secondary_errors, diagnostic.get('primary_error'),
                  *diagnostic.get('secondary_errors', [])]
        failure.resource_stopped = bool(failure.resource_stopped or diagnostic.get('resource_stopped')
            or any(e and e.get('type') == 'ResourceStop' for e in errors))
        if failure.resource_stopped:
            diagnostic['resource_stopped'] = True
            raise
        try:
            writer.finish(failure.payload)
        except Exception as exc:
            from utils.rollout_stage0_runtime import ResourceStop
            failure.secondary_errors.append({'type': type(exc).__name__, 'message': str(exc), 'stage': 'component_export'})
            failure.resource_stopped = failure.resource_stopped or isinstance(exc, ResourceStop)
            diagnostic['secondary_errors'] = list(failure.secondary_errors)
            diagnostic['resource_stopped'] = failure.resource_stopped
        raise
    writer.finish(raw['component_success_payload'])
    return report


def worker(protocol_path, root, output, *, expected_protocol_sha256):
    from assets.prepare_v5_rollout_component_diagnostic import sha, validate_protocol
    from assets.run_v5_rollout_combination_diagnostic import (
        WorkerHeartbeat, close_heartbeat_preserving_error, create_guard, initialize_cuda, load_research_state)
    heartbeat = WorkerHeartbeat(output, '2_scott_0_26_26/144123/cold_start')
    active = {'device': None, 'guard': None}
    def telemetry():
        if active['device'] is None:
            return 0, 0, 0
        import torch
        device, guard = active['device'], active['guard']
        return int(torch.cuda.memory_allocated(device)), int(torch.cuda.memory_reserved(device)), int(guard.gradient_bytes if guard else 0)
    heartbeat.telemetry = telemetry
    heartbeat.start()
    try:
        if sha(protocol_path) != expected_protocol_sha256:
            raise ValueError('Protocol identity changed before worker')
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        protocol, inputs_path, config_path, statistics_dir = validate_protocol(protocol_path, root=root)
        import numpy as np
        import torch
        from models.flow_matching import FlowMatching
        from assets.rollout_component_diagnostic_runtime import evaluate_combination_case
        from assets.rollout_component_evidence import ComponentEvidenceWriter
        from assets.rollout_component_evidence_contract import validate_parameter_layout
        from utils.rollout_stage0_runtime import ResourceStop
        device = initialize_cuda(protocol['budget'])
        active['device'] = device
        with heartbeat.lock:
            heartbeat.stage = 'load_model'
        model, optimizer, opt = load_research_state(root, protocol, config_path, statistics_dir, device)
        with np.load(inputs_path, allow_pickle=False) as archive:
            bank = {key: archive[key] for key in archive.files}
        sampler = FlowMatching(opt)
        sampler.set_axis_angle_stats(bank['aa_mean'], bank['aa_std'], 141)
        case = protocol['cases'][0]
        aggregate_started = float(os.environ['DIFFSHEG_SUPERVISOR_STARTED_MONOTONIC'])
        case_started = float(os.environ['DIFFSHEG_SUPERVISOR_FIRST_CASE_STARTED'])
        case_budget = dict(protocol['budget'], aggregate_wall_time_seconds=1800, max_field_calls=9600)
        heartbeat.set_case(case['case_id'], 'case_started')
        guard = create_guard(case_budget, device, heartbeat, case_started=case_started, aggregate_started=aggregate_started)
        active['guard'] = guard
        parameters = [{'name': name, 'shape': list(p.shape), 'dtype': str(p.dtype).removeprefix('torch.'), 'numel': p.numel()}
                      for name, p in model.named_parameters()]
        validate_parameter_layout(parameters, production=True)
        writer = ComponentEvidenceWriter(output / 'component_evidence', protocol_sha256=expected_protocol_sha256,
                                         parameters=parameters, check=guard.check, stop_exception=ResourceStop)
        report = evaluate_and_export(evaluate_combination_case,
            (model, optimizer, sampler, opt, bank, case, case_budget, guard),
            {'epoch': 10, 'expected_adam_step': 1510, 'tolerances': protocol['comparison_contract']['parameter_gradients']}, writer)
        guard.check()
        if sha(root / protocol['checkpoint']['path']) != protocol['checkpoint']['sha256']:
            raise ValueError('E9 checkpoint bytes changed during zero-update diagnostic')
        guard.check()
        write(output / 'result.json', {'status': 'COMPLETE_COMPONENT_OBSERVATIONS_EQUIVALENCE_PASSED',
            'protocol_sha256': expected_protocol_sha256, 'case': case, 'optimizer_updates': 0,
            'scientific_passed': False, 'training_authorized': False, 'quality_admission': 'NOT_EVALUATED'})
        heartbeat.finish([case['case_id']])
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
    args = parser.parse_args(argv)
    args.protocol, args.root = args.protocol.resolve(), args.root.resolve()
    from assets.prepare_v5_rollout_component_diagnostic import sha, load_envelope, validate_protocol
    digest = sha(args.protocol)
    if args.expected_protocol_sha256 is not None and digest != args.expected_protocol_sha256:
        raise ValueError('Expected protocol digest differs')
    if args._worker:
        if args.out is None or args.expected_protocol_sha256 is None:
            parser.error('Internal worker requires output and expected digest')
        output = args.out.resolve()
        if not os.environ.get('DIFFSHEG_SUPERVISOR_NONCE') or os.environ.get('DIFFSHEG_SUPERVISOR_DIR') != str(output):
            raise ValueError('Internal worker requires its owning supervisor')
        try:
            worker(args.protocol, args.root, output, expected_protocol_sha256=digest)
            return 0
        except Exception as exc:
            traceback.print_exc()
            from utils.rollout_stage0_runtime import ResourceStop
            write(output / 'stopped.json', {'status': 'STOP_INCOMPLETE', 'error_type': type(exc).__name__,
                'reason': str(exc), 'primary_error': getattr(exc, 'primary_error', None),
                'secondary_errors': getattr(exc, 'secondary_errors', []),
                'resource_stopped': isinstance(exc, ResourceStop) or getattr(exc, 'resource_stopped', False),
                'optimizer_updates': 0, 'training_authorized': False, 'scientific_passed': False})
            return 1
    protocol = load_envelope(args.protocol) if args.execute else validate_protocol(args.protocol, root=args.root)[0]
    if not args.execute:
        print(json.dumps({'status': 'VALIDATED_NOT_EXECUTED', 'protocol_sha256': digest,
            'case_ids': protocol['budget']['case_ids'], 'budget': protocol['budget'],
            'optimizer_updates': 0, 'training_authorized': False, 'quality_admission': 'NOT_EVALUATED'}))
        return 0
    output = (args.out or args.protocol.parent / 'run_v1').resolve()
    if args.root not in output.parents or output == args.protocol.parent:
        raise ValueError('Execution output must be fresh and inside repository')
    output.mkdir(parents=True, exist_ok=False)
    from utils.rollout_process_supervisor import BUDGET_KEYS, supervise_worker
    command = [sys.executable, str(Path(__file__).resolve()), '--protocol', str(args.protocol),
        '--root', str(args.root), '--out', str(output), '--_worker', '--expected-protocol-sha256', digest]
    budget = {key: value for key, value in protocol['budget'].items() if key in BUDGET_KEYS}
    budget['aggregate_started_monotonic'] = started
    receipt = supervise_worker(command, output, budget, cwd=args.root)
    write(output / 'parent_receipt.json', receipt)
    write(output / 'acceptance_receipt.json', {'accepted': False, 'scientific_passed': False,
        'protocol_sha256': digest, 'artifact_review': 'NOT_RUN_SEPARATE_CPU_REVIEW_REQUIRED',
        'reason': receipt.get('stop_reason'), 'cleanup_verified': receipt.get('cleanup_verified'),
        'optimizer_updates': 0, 'training_authorized': False, 'quality_admission': 'NOT_EVALUATED'})
    print(json.dumps({'status': receipt['status'], 'completed': receipt['completed'],
        'cleanup_verified': receipt['cleanup_verified'], 'accepted': False, 'scientific_passed': False,
        'artifact_review': 'SEPARATE_CPU_REVIEW_REQUIRED'}))
    return 0 if receipt['completed'] and receipt['cleanup_verified'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
