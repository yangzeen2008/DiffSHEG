"""E155 candidate case evaluator; no checkpoint loader, launcher or training step.

The frozen E154 evaluator stays unchanged. This building block retains its CFM,
eight separate endpoint VJPs and history probe, while using the audited cheaper
ownership check, cached gradient energies and fail-closed phase records.
It is not an admitted replacement for the E154 remote runner.
"""
from pathlib import Path, PurePosixPath
from copy import deepcopy
import hashlib
import json
import math
import time

import numpy as np
import torch

from assets.run_v5_rollout_stage0 import case_features, cfm_diagnostic_losses
from utils.rollout_objectives import compute_rollout_objectives
from utils.rollout_stage0_optimized import run_stage0_rollout_optimized, verify_direct_commit_ownership
from utils.rollout_stage0_optimized_runtime import CachedGradientBank
from utils.rollout_stage0_runtime import isolated_model_state, json_scalars, nested_tensor_hash, execution_state_hash


def evaluate_case_optimized(model, sampler, opt, bank, case, budget, guard, *, epoch, journal):
    """Return report, committed motion and actual entry history (None for cold).

    Case completion/state verification belongs to evaluate_verified_case below.
    No endpoint loss is combined, no gradient is detached across active windows,
    and the original CFM graph remains alive until the diagnostic completes.
    """
    device = opt.device
    started = time.monotonic()
    gradients = CachedGradientBank(model.named_parameters(), budget['cpu_gradient_storage_bytes'])
    synchronize = lambda: torch.cuda.synchronize(device) if device.type == 'cuda' else None

    def emit(stage, **details):
        guard.check()
        details['peak_host_rss_bytes_observed'] = guard.peak_rss
        if device.type == 'cuda':
            details['peak_cuda_allocated_bytes'] = torch.cuda.max_memory_allocated(device)
            details['peak_cuda_reserved_bytes'] = torch.cuda.max_memory_reserved(device)
        journal.record(case['case_id'], stage, field_calls=guard.calls, details=details)

    emit('case_started')
    cfm_started = time.monotonic()
    with isolated_model_state(model, seed=case['seed']+1000000, training=True, device=device):
        cfm_losses, cfm_log = cfm_diagnostic_losses(model, sampler, opt, bank, case, epoch=epoch, device=device)
        for name, loss in cfm_losses.items():
            guard.check()
            gradients.add(name, loss)
            synchronize()
            emit('gradient.'+name, loss=gradients.summaries[name]['loss'], l2=gradients.summaries[name]['l2'],
                 cpu_gradient_storage_bytes=gradients.bytes)
    synchronize()
    cfm_seconds = time.monotonic()-cfm_started
    emit('cfm_finished', seconds=cfm_seconds)

    features = case_features(bank, case, opt, device)
    kwargs = dict(shape=(1, 34, 192), branch=case['mode'], seed=case['seed'], device=device,
                  before_forward=guard.before_forward)
    synchronize(); phase = time.monotonic()
    ordinary = run_stage0_rollout_optimized(sampler, model, features, mode='normal', **kwargs)
    synchronize(); ordinary_seconds = time.monotonic()-phase
    reference = [value.detach().cpu() for value in ordinary['outputs']]
    del ordinary
    emit('ordinary_finished', seconds=ordinary_seconds)
    synchronize(); phase = time.monotonic()
    result = run_stage0_rollout_optimized(sampler, model, features, mode='checkpoint', **kwargs)
    synchronize(); graph_seconds = time.monotonic()-phase
    errors = [float((value.detach().cpu()-expected).abs().max()) for value, expected in zip(result['outputs'], reference)]
    if max(errors) > 1e-5:
        raise RuntimeError('Ordinary/checkpointed RK4/50 output parity failed')
    emit('checkpoint_forward_finished', seconds=graph_seconds, parity_max=max(errors))

    start, end = case['score_relative_frames']
    target = torch.as_tensor(bank['gt_normalized'][case['source_index'], start:end], device=device).unsqueeze(0)
    extra = {}
    if case['mode'] == 'self_history':
        extra = {'prediction_history': result['prefix_history'][0]['gt'][:, :20].detach(),
                 'target_history': torch.as_tensor(bank['gt_normalized'][case['source_index'], 10:30], device=device).unsqueeze(0)}
    objectives = compute_rollout_objectives(result['committed'], target, unit_kind=case['mode'], dt=1/15,
        mean_axis_angle=bank['aa_mean'], std_axis_angle=bank['aa_std'], face_mean=bank['face_mean'],
        face_std=bank['face_std'], amplitude_block_frames=10, **extra)
    emit('objectives_finished')

    backward_started = time.monotonic()
    before_calls = guard.calls
    phase = time.monotonic()
    local_checks = verify_direct_commit_ownership(result)
    synchronize(); ownership_seconds = time.monotonic()-phase
    if guard.calls != before_calls:
        raise RuntimeError('Direct ownership check unexpectedly recomputed the model')
    emit('ownership_finished', seconds=ownership_seconds, additional_field_calls=0)
    phase = time.monotonic()
    last_probe = result['outputs'][-1][:, 20:30].square().mean()
    history = torch.autograd.grad(last_probe, result['outputs'][:-1], retain_graph=True, allow_unused=True)
    history_l1 = [float(value[:, 10:30].abs().sum()) if value is not None else 0. for value in history]
    if any(not torch.isfinite(value).all() for value in history if value is not None) or min(history_l1) <= 0:
        raise RuntimeError('Later output lacks finite, nonzero earlier generated-history gradients')
    synchronize(); history_seconds = time.monotonic()-phase
    emit('history_probe_finished', seconds=history_seconds, history_l1=history_l1)
    component_seconds = {}
    for name, loss in objectives['losses'].items():
        guard.check(); synchronize(); phase = time.monotonic()
        gradients.add(name, loss, retain_graph=True)
        synchronize(); component_seconds[name] = time.monotonic()-phase
        emit('gradient.'+name, seconds=component_seconds[name], loss=gradients.summaries[name]['loss'],
             l2=gradients.summaries[name]['l2'], cpu_gradient_storage_bytes=gradients.bytes)
    backward_seconds = time.monotonic()-backward_started
    phase = time.monotonic()
    gradient_report = gradients.report(before_pair=guard.check)
    pairwise_seconds = time.monotonic()-phase
    emit('pairwise_finished', seconds=pairwise_seconds, pair_count=len(gradient_report['pairwise']))
    report = {'case': deepcopy(case), 'parity_max_abs_by_window': errors, 'local_gradient_ownership': local_checks,
              'later_to_earlier_history_gradient_l1': history_l1, 'cfm_loss_log': cfm_log,
              'gradients': gradient_report, 'objective_definition': objectives['definition'],
              'supports': objectives['support'], 'metrics': json_scalars(objectives['metrics']),
              'sampler_counts': result['counts'], 'implementation': 'optimized_diagnostics_candidate_v1',
              'timing_seconds': {'cfm_forward_and_two_gradients': cfm_seconds, 'ordinary_rollout': ordinary_seconds,
                  'checkpointed_rollout_forward': graph_seconds, 'gradient_probes_and_components': backward_seconds,
                  'component_gradients': component_seconds, 'ownership': ownership_seconds, 'history_probe': history_seconds,
                  'pairwise_report': pairwise_seconds, 'whole_case': time.monotonic()-started},
              'quality_admission': 'NOT_EVALUATED', 'optimizer_updates': 0, 'training_authorized': False}
    entry = extra.get('prediction_history')
    emit('diagnostics_finished', state_verified=False)
    return report, result['committed'].detach().cpu().numpy(), None if entry is None else entry.cpu().numpy()


def evaluate_verified_case(model, optimizer, sampler, opt, bank, case, budget, guard, *, epoch, journal,
                           expected_adam_step):
    """Require complete Adam and unchanged model/optimizer/execution state."""
    parameters = list(model.parameters())
    grouped = [parameter for group in optimizer.param_groups for parameter in group['params']]
    if not isinstance(optimizer, torch.optim.Adam) or len(grouped) != len(parameters) or set(grouped) != set(parameters):
        raise ValueError('Adam parameter groups must exactly cover the model')
    if type(expected_adam_step) is not int or expected_adam_step < 0 or set(optimizer.state) != set(parameters):
        raise ValueError('Complete Adam state is required')
    if any(p.grad is not None for p in parameters):
        raise ValueError('Existing parameter gradients are not allowed')
    for parameter in parameters:
        state = optimizer.state[parameter]
        step = float(state['step'])
        if (not math.isfinite(step) or step != expected_adam_step or state['exp_avg'].shape != parameter.shape
                or state['exp_avg_sq'].shape != parameter.shape):
            raise ValueError('Adam step or moment shape mismatch')
    before = {'model': nested_tensor_hash(model.state_dict()), 'adam': nested_tensor_hash(optimizer.state_dict()),
              'execution': execution_state_hash(model, opt.device)}
    report, generated, entry = evaluate_case_optimized(model, sampler, opt, bank, case, budget, guard, epoch=epoch, journal=journal)
    after = {'model': nested_tensor_hash(model.state_dict()), 'adam': nested_tensor_hash(optimizer.state_dict()),
             'execution': execution_state_hash(model, opt.device)}
    if after != before or any(p.grad is not None for p in parameters):
        raise RuntimeError('Zero-update state identity failed')
    guard.check()
    arrays = {'committed': nested_tensor_hash(generated), 'entry_history': nested_tensor_hash(entry)}
    report.update(state_unchanged=True, state_identities=before, execution_state_sha256=before['execution'],
                  array_value_sha256=arrays)
    journal.record(case['case_id'], 'state_verified', field_calls=guard.calls,
                   details={'state_identities': before, 'array_value_sha256': arrays})
    report.update(protocol_sha256=journal.protocol_sha256, phase_journal_head_sha256=journal.head_sha256)
    return report, generated, entry


def save_verified_case(output, case, report, generated, entry_history, *, protocol_sha256):
    """Write actual commits/history first, then an exclusive hash-bound report.

    A partial array or truncated report is never a complete case: consumers must
    parse the final JSON and verify every listed hash before accepting it.
    """
    relative = PurePosixPath(case['case_id'])
    if relative.is_absolute() or '..' in relative.parts or '\\' in case['case_id'] or ':' in case['case_id']:
        raise ValueError('Case path must stay inside the output directory')
    base = Path(output).resolve()
    report_path = base / (case['case_id']+'.json')
    if base not in report_path.resolve().parents:
        raise ValueError('Case path must stay inside the output directory')
    if (report.get('state_unchanged') is not True or report.get('optimizer_updates') != 0 or report['case'] != case
            or report.get('training_authorized') is not False or report.get('protocol_sha256') != protocol_sha256):
        raise ValueError('A verified zero-update report is required')
    digests = (protocol_sha256, report.get('phase_journal_head_sha256'))
    if any(not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest)
           for digest in digests):
        raise ValueError('A bound protocol digest is required')
    cold = case['mode'] == 'cold_start'
    if case['mode'] not in ('cold_start', 'self_history'):
        raise ValueError('Unknown case mode')
    if generated.shape != (1, 60 if cold else 40, 192) or generated.dtype != np.float32 or not np.isfinite(generated).all():
        raise ValueError('Invalid committed motion')
    if (cold and entry_history is not None) or (not cold and (entry_history is None or entry_history.shape != (1, 20, 192)
            or entry_history.dtype != np.float32 or not np.isfinite(entry_history).all())):
        raise ValueError('Actual generated entry history is required only for self-history')
    if report.get('array_value_sha256') != {'committed': nested_tensor_hash(generated),
                                         'entry_history': nested_tensor_hash(entry_history)}:
        raise ValueError('Saved arrays differ from the verified generated arrays')
    paths = [report_path, report_path.with_suffix('.npy')]
    history_path = report_path.with_suffix('.history.npy')
    if not cold:
        paths.append(history_path)
    if any(path.exists() for path in paths):
        raise FileExistsError('Existing case artifacts cannot be replaced')
    json.dumps(report, allow_nan=False)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for path, array in ((report_path.with_suffix('.npy'), generated), (history_path, entry_history)):
        if array is None:
            continue
        with path.open('xb') as stream:
            np.save(stream, array, allow_pickle=False)
        artifacts[path.relative_to(base).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    saved = dict(report, protocol_sha256=protocol_sha256, artifacts_sha256=artifacts,
                 saved_entry_history=not cold, full_eight_case_run_completed=False)
    with report_path.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(saved, indent=2, allow_nan=False)+'\n')
    return report_path
