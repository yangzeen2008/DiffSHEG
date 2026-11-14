"""E154: validate by default; --execute runs a bounded CUDA zero-update worker.

No optimizer step or candidate checkpoint writer exists in this executor.
Completed diagnostics require scientific review and do not authorize training.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def write_json(path, value):
    path = Path(path)
    text = json.dumps(value, indent=2, allow_nan=False) + '\n'
    with path.open('x', encoding='utf-8') as stream:
        stream.write(text)


def save_case(output, case, report, generated):
    import numpy as np
    base = Path(output).resolve()
    path = base / (case['case_id'] + '.json')
    if base not in path.resolve().parents:
        raise ValueError('Case output must remain within the new run directory')
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, report)
    with path.with_suffix('.npy').open('xb') as stream:
        np.save(stream, generated, allow_pickle=False)


def cfm_diagnostic_losses(model, sampler, opt, bank, case, *, epoch, device):
    """Original trainer forward/backward_G, four actual windows; never update()."""
    import torch
    from trainers.ddpm_beat_trainer import DDPMTrainer_beat

    source, indices = case['source_index'], case['window_indices']
    tensor = lambda key: torch.as_tensor(bank[key][source, indices], device=device)
    target, mel, hubert = tensor('target'), tensor('mel'), tensor('hubert')
    speaker = torch.nn.functional.one_hot(tensor('speaker').long().reshape(-1),
                                         num_classes=opt.speaker_dim).float()
    trainer = DDPMTrainer_beat.__new__(DDPMTrainer_beat)
    trainer.opt, trainer.device, trainer.epoch = opt, device, epoch
    trainer.encoder, trainer.diffusion = model, sampler
    trainer.mse_criterion = torch.nn.MSELoss(reduction='none')
    trainer.axis_angle_mean = torch.as_tensor(bank['aa_mean'], device=device)
    trainer.axis_angle_std = torch.as_tensor(bank['aa_std'], device=device)
    trainer.face_std = bank['face_std']
    if opt.sem_rep is not None:
        if 'sem' not in bank:
            raise ValueError('Original semantic-weighted CFM requires bound window semantics')
        trainer.in_sem = tensor('sem').float()
    trainer.forward((mel, target, speaker), add_cond={'pretrain_aud_feat': hubert})
    log = trainer.backward_G()
    return {'cfm_main': trainer.loss_model_pred, 'original_total': trainer.final_loss}, log


def case_features(bank, case, opt, device):
    import torch
    source = case['source_index']
    indices = case['warmup_window_indices'] + case['window_indices']
    result = []
    for index in indices:
        speaker = torch.as_tensor(bank['speaker'][source, index], device=device).long().reshape(-1)
        result.append({
            'audio_emb': torch.as_tensor(bank['mel'][source, index], device=device).unsqueeze(0),
            'person_id': torch.nn.functional.one_hot(speaker, num_classes=opt.speaker_dim).float(),
            'length': torch.tensor([34], device=device), 'pe_type': opt.PE,
            'add_cond': {'pretrain_aud_feat': torch.as_tensor(bank['hubert'][source, index], device=device).unsqueeze(0)},
        })
    return result


def evaluate_case(model, sampler, opt, bank, case, budget, guard, *, epoch):
    import torch
    from utils.rollout_stage0 import run_stage0_rollout
    from utils.rollout_objectives import compute_rollout_objectives
    from utils.rollout_stage0_runtime import GradientBank, isolated_model_state, json_scalars

    device = opt.device
    started = time.monotonic()
    synchronize = lambda: torch.cuda.synchronize(device) if device.type == 'cuda' else None
    gradients = GradientBank(model.named_parameters(), budget['cpu_gradient_storage_bytes'])
    guard.check()
    cfm_started = time.monotonic()
    with isolated_model_state(model, seed=case['seed'] + 1000000, training=True, device=device):
        cfm_losses, cfm_log = cfm_diagnostic_losses(model, sampler, opt, bank, case, epoch=epoch, device=device)
        for name, loss in cfm_losses.items():
            guard.check(); gradients.add(name, loss)
    synchronize()
    cfm_seconds = time.monotonic() - cfm_started
    # Keep the original graph and complete Adam resident during the rollout;
    # do not extrapolate this four-window diagnostic into a 256-sample update.
    features = case_features(bank, case, opt, device)
    kwargs = dict(shape=(1, 34, 192), branch=case['mode'], seed=case['seed'],
                  device=device, before_forward=guard.before_forward)
    synchronize(); ordinary_started = time.monotonic()
    ordinary = run_stage0_rollout(sampler, model, features, mode='normal', **kwargs)
    synchronize(); ordinary_seconds = time.monotonic() - ordinary_started
    reference = [value.detach().cpu() for value in ordinary['outputs']]
    del ordinary
    synchronize(); graph_started = time.monotonic()
    result = run_stage0_rollout(sampler, model, features, mode='checkpoint', **kwargs)
    synchronize(); graph_seconds = time.monotonic() - graph_started
    errors = [float((value.detach().cpu() - expected).abs().max())
              for value, expected in zip(result['outputs'], reference)]
    if max(errors) > 1e-5:
        raise RuntimeError('Ordinary/checkpointed RK4/50 output parity failed')

    start, end = case['score_relative_frames']
    target = torch.as_tensor(bank['gt_normalized'][case['source_index'], start:end], device=device).unsqueeze(0)
    extra = {}
    if case['mode'] == 'self_history':
        extra = {'prediction_history': result['prefix_history'][0]['gt'][:, :20].detach(),
                 'target_history': torch.as_tensor(bank['gt_normalized'][case['source_index'], 10:30], device=device).unsqueeze(0)}
    objectives = compute_rollout_objectives(
        result['committed'], target, unit_kind=case['mode'], dt=1/15,
        mean_axis_angle=bank['aa_mean'], std_axis_angle=bank['aa_std'],
        face_mean=bank['face_mean'], face_std=bank['face_std'], amplitude_block_frames=10, **extra,
    )
    backward_started = time.monotonic()
    # Each local probe isolates one committed chunk. Later history gradients
    # cannot masquerade as a direct contribution from an omitted local chunk.
    local_checks = []
    committed_offset = 0
    for output, (begin, finish) in zip(result['outputs'], result['commit_slices']):
        width = finish - begin
        local_probe = result['committed'][:, committed_offset:committed_offset+width].sum()
        value = torch.autograd.grad(local_probe, output, retain_graph=True)[0]
        expected = torch.zeros_like(value); expected[:, begin:finish] = 1
        if not torch.equal(value, expected):
            raise RuntimeError('Direct committed-frame gradient ownership failed')
        local_checks.append({'local_gradient_l1': float(value.abs().sum()),
                             'lookahead_output_gradient_max': float(value[:, 30:].abs().max())})
        committed_offset += width
    last_probe = result['outputs'][-1][:, 20:30].square().mean()
    history = torch.autograd.grad(last_probe, result['outputs'][:-1], retain_graph=True, allow_unused=True)
    history_l1 = [float(value[:, 10:30].abs().sum()) if value is not None else 0. for value in history]
    if any(not torch.isfinite(value).all() for value in history if value is not None) or min(history_l1) <= 0:
        raise RuntimeError('Later output lacks finite, nonzero earlier generated-history gradients')
    component_seconds = {}
    for name, loss in objectives['losses'].items():
        guard.check(); synchronize(); component_started = time.monotonic()
        gradients.add(name, loss, retain_graph=True)
        synchronize(); component_seconds[name] = time.monotonic() - component_started
    synchronize(); backward_seconds = time.monotonic() - backward_started
    guard.check()
    report = {'case': case, 'parity_max_abs_by_window': errors,
              'local_gradient_ownership': local_checks, 'later_to_earlier_history_gradient_l1': history_l1,
              'cfm_loss_log': cfm_log, 'gradients': gradients.report(before_pair=guard.check),
              'objective_definition': objectives['definition'], 'supports': objectives['support'],
              'metrics': json_scalars(objectives['metrics']), 'sampler_counts': result['counts'],
              'timing_seconds': {'cfm_forward_and_two_gradients': cfm_seconds,
                 'ordinary_rollout': ordinary_seconds, 'checkpointed_rollout_forward': graph_seconds,
                 'gradient_probes_and_components': backward_seconds, 'component_gradients': component_seconds,
                 'whole_case': time.monotonic() - started},
              'quality_admission': 'NOT_EVALUATED', 'optimizer_updates': 0}
    output = result['committed'].detach().cpu().numpy()
    return report, output


def worker(protocol_path, root, output):
    # Set deterministic CUDA workspace before importing torch or creating CUDA state.
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    from assets.prepare_v5_rollout_stage0 import validate_protocol
    protocol, inputs_path = validate_protocol(protocol_path, root=root)
    protocol_digest = (protocol_path.parent / 'protocol.sha256').read_text(encoding='ascii').split()[0]
    import gc
    import numpy as np
    import torch
    from models.flow_matching import FlowMatching
    from models.transformer import UniDiffuser
    from utils.rollout_objectives import paired_seed_diagnostics
    from utils.rollout_stage0_runtime import ResourceGuard, nested_tensor_hash, execution_state_hash

    budget = protocol['budget']
    device = torch.device('cuda:0')
    if not torch.cuda.is_available():
        raise RuntimeError('Stage-0 execution requires CUDA; preparation and validation are CPU-only')
    free, total = torch.cuda.mem_get_info(device)
    if free < budget['min_cuda_free_bytes'] or total < budget['cuda_allocated_bytes']:
        raise RuntimeError('Insufficient free CUDA memory for the frozen resource protocol')
    torch.cuda.set_per_process_memory_fraction(budget['cuda_allocated_bytes'] / total, device)
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    guard = ResourceGuard(budget, device)
    source = torch.load(str(root / protocol['checkpoint']['path']), map_location='cpu', weights_only=True, mmap=True)
    if not isinstance(source.get('config'), dict) or not source.get('opt_encoder', {}).get('state'):
        raise RuntimeError('Complete saved config and Adam state are required')
    config = source['config']
    from utils.rotation_contract import validate_training_logic_checkpoint
    validate_training_logic_checkpoint(config)
    local_config = json.loads((protocol_path.parent / protocol['local_config_bundle_path']).read_text(encoding='utf-8'))
    if config != local_config:
        raise RuntimeError('Saved checkpoint config differs from frozen local configuration')
    opt = SimpleNamespace(**config)
    opt.device, opt.mode, opt.is_train, opt.resume = device, 'test', False, False
    opt.mean_pose_path = str(protocol_path.parent / 'statistics') + '/'
    opt.gradient_diagnostics_every = 0
    expected = (34, 10, 20, 4, 'rk4', 50, 'x0', 0, 0, 0)
    actual = (opt.n_poses, opt.stride, opt.fm_prefix_frames, opt.fm_future_lookahead_frames,
              opt.fm_solver, opt.fm_sample_steps, opt.fm_expression_condition,
              opt.fm_transition_blend, opt.fm_rotation_speed_limit_deg, opt.fm_rotation_smoothing_strength)
    if actual != expected or config['axis_angle_stats_id'] != protocol['statistics']['axis_angle_stats_id']:
        raise RuntimeError('Source checkpoint violates the frozen training/sampling contract')
    model = UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
                       aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim,
                       num_frames=opt.n_poses, num_layers=opt.num_layers, latent_dim=opt.latent_dim,
                       no_clip=opt.no_clip, no_eff=opt.no_eff, pe_type=opt.PE)
    model.load_state_dict(source['encoder'], strict=True)
    model.to(device).eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr)
    optimizer.load_state_dict(source['opt_encoder'])
    parameters = list(model.parameters())
    if len(optimizer.state) != len(parameters):
        raise RuntimeError('Adam state does not cover the complete trainable model')
    for parameter in parameters:
        state = optimizer.state[parameter]
        if (int(state['step']) != protocol['checkpoint']['expected_adam_step'] or
                state['exp_avg'].shape != parameter.shape or state['exp_avg_sq'].shape != parameter.shape):
            raise RuntimeError('Saved Adam step or moment shape mismatch')
    epoch = source['ep'] + 1
    del source; gc.collect()
    initial = {'model': nested_tensor_hash(model.state_dict()), 'adam': nested_tensor_hash(optimizer.state_dict())}
    with np.load(inputs_path, allow_pickle=False) as archive:
        bank = {key: archive[key] for key in archive.files}
    sampler = FlowMatching(opt)
    sampler.set_axis_angle_stats(bank['aa_mean'], bank['aa_std'], 141)
    torch.cuda.reset_peak_memory_stats(device)
    reports, outputs = [], {}
    for case in protocol['cases']:
        guard.check()
        print('case', case['case_id'], flush=True)
        execution_before = execution_state_hash(model, device)
        report, generated = evaluate_case(model, sampler, opt, bank, case, budget, guard, epoch=epoch)
        current = {'model': nested_tensor_hash(model.state_dict()), 'adam': nested_tensor_hash(optimizer.state_dict())}
        if current != initial or any(p.grad is not None for p in parameters):
            raise RuntimeError('Zero-update model/buffer/Adam/.grad identity failed')
        execution_after = execution_state_hash(model, device)
        if execution_before != execution_after:
            raise RuntimeError('Modes/options/RNG restoration failed')
        report['state_unchanged'] = True
        report['execution_state_sha256'] = execution_before
        report['protocol_sha256'] = protocol_digest
        report['window_seeds'] = [case['seed'] + index for index in
                                  case['warmup_window_indices'] + case['window_indices']]
        save_case(output, case, report, generated)
        reports.append(report); outputs[case['case_id']] = generated
        gc.collect(); torch.cuda.empty_cache()
    pairs = []
    for index in range(2):
        for mode in ('cold_start', 'self_history'):
            selected = [case for case in protocol['cases'] if case['source_index'] == index and case['mode'] == mode]
            distances = paired_seed_diagnostics(
                torch.from_numpy(outputs[selected[0]['case_id']]), torch.from_numpy(outputs[selected[1]['case_id']]),
                mean_axis_angle=bank['aa_mean'], std_axis_angle=bank['aa_std'],
                face_mean=bank['face_mean'], face_std=bank['face_std'])
            pairs.append({'cases': [case['case_id'] for case in selected], 'distances': distances})
    elapsed = guard.check()
    write_json(output / 'result.json', {'status': 'STAGE0_COMPLETE_REQUIRES_REVIEW',
               'protocol_sha256': protocol_digest,
               'case_count': len(reports), 'expected_cases': 8, 'all_cases_completed': len(reports) == 8,
               'paired_seed_diagnostics': pairs, 'state_identities': initial,
               'elapsed_worker_seconds': elapsed, 'peak_host_rss_bytes': guard.peak_rss,
               'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(device),
               'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(device),
               'rollout_field_calls_including_recompute': guard.calls, 'optimizer_updates': 0,
               'quality_admission': 'NOT_EVALUATED', 'training_authorized': False,
               'runtime_environment': {'torch': torch.__version__, 'cuda': torch.version.cuda,
                                       'numpy': np.__version__, 'python': sys.version,
                                       'device': torch.cuda.get_device_name(device)}})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--_worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.protocol, args.root = args.protocol.resolve(), args.root.resolve()
    if args._worker:
        if args.out is None:
            parser.error('Internal worker requires the new output directory')
        try:
            worker(args.protocol, args.root, args.out)
            return 0
        except Exception as exc:
            write_json(args.out / 'stopped.json', {'status': 'STAGE0_STOPPED_INCOMPLETE',
                'error_type': type(exc).__name__, 'reason': str(exc), 'optimizer_updates': 0,
                'quality_admission': 'NOT_EVALUATED', 'training_authorized': False})
            return 1
    from assets.prepare_v5_rollout_stage0 import validate_protocol
    protocol, _ = validate_protocol(args.protocol, root=args.root)
    if not args.execute:
        print(json.dumps({'status': 'VALIDATED_NOT_EXECUTED', 'case_count': len(protocol['cases']),
                          'budget': protocol['budget'], 'training_authorized': False}))
        return 0
    output = (args.out or args.protocol.parent / 'run').resolve()
    output.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, str(Path(__file__).resolve()), '--protocol', str(args.protocol),
               '--root', str(args.root), '--out', str(output), '--_worker']
    flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0) if os.name == 'nt' else 0
    with (output / 'worker.log').open('x', encoding='utf-8') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
        try:
            return process.wait(timeout=protocol['budget']['wall_time_seconds'])
        except subprocess.TimeoutExpired:
            process.kill(); process.wait()
            write_json(output / 'watchdog_stop.json', {'status': 'STAGE0_WALL_CAP_STOPPED_INCOMPLETE',
                       'seconds': protocol['budget']['wall_time_seconds'],
                       'quality_admission': 'NOT_EVALUATED', 'training_authorized': False})
            return 2


if __name__ == '__main__':
    raise SystemExit(main())
