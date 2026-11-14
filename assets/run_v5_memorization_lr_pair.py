"""E-092: fixed, sequential LR intervention with exact paired Adam restoration."""
from __future__ import annotations

import argparse
import copy
import gc
import json
from pathlib import Path
import shutil
import time
import zipfile

import continue_v5_memorization_benchmark as c

b, torch, np = c.b, c.torch, c.np
PARENT = c.OUT
OUT = b.BASE / 'memorization_lr_pair_v1'
START, COUNT = 5616, 512
END = START + COUNT
BRANCHES = {'control': .0002, 'low_lr': .00002}
BRANCH_SECONDS, TRAIN_SECONDS = 1200, 300
TOTAL_SECONDS = 2400


def write_json(directory, name, value):
    (directory/name).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def sources():
    paths = [Path(__file__), b.ROOT/'tests/regression/memorization_lr_pair_checks.py']
    return {**c.sources(), **{p.relative_to(b.ROOT).as_posix(): b.digest(p) for p in paths}}


def set_lr_only(optimizer, lr):
    before = copy.deepcopy(optimizer.state_dict())
    for group in optimizer.param_groups:
        group['lr'] = lr
    after = copy.deepcopy(optimizer.state_dict())
    for old, new in zip(before['param_groups'], after['param_groups']):
        new['lr'] = old['lr']
    assert c.nested_hash(before) == c.nested_hash(after)
    return c.nested_hash(before['state'])


def prepare():
    previous = json.loads((PARENT/'protocol.json').read_text(encoding='utf-8'))
    report = json.loads((PARENT/'report.json').read_text(encoding='utf-8'))
    assert report['updates'] == START and report['source_unchanged']
    assert c.sources() == previous['source_hashes']
    assert b.digest(PARENT/'final_benchmark.tar') == report['checkpoint_sha256']
    assert b.digest(PARENT/'data.npz') == previous['data_sha256']
    protocol = {key: copy.deepcopy(previous[key]) for key in (
        'selection', 'data_sha256', 'cache_id', 'stats_id', 'sampling_seeds', 'solver',
        'postprocessing', 'condition', 'rolling', 'quality_gate_per_chain_seed')}
    protocol.update({
        'status': 'FROZEN_BEFORE_MODEL_OR_UPDATES', 'experiment': 'E-092 paired LR continuation',
        'user_authorized': True,
        'question': 'Does a single 10x LR reduction improve pure-output jitter against matched original-LR continuation?',
        'initialization': 'Both branches reload identical step5616 model, buffers and complete Adam state; no reset of moments or step counters',
        'parent_checkpoint_sha256': report['checkpoint_sha256'],
        'parent_final_state_sha256': report['final_state_sha256'],
        'parent_protocol_sha256': b.digest(PARENT/'protocol.json'),
        'source_hashes': sources(), 'start_update': START, 'end_update': END,
        'additional_updates_per_branch': COUNT, 'branches_in_order': BRANCHES,
        'training': 'Unchanged full v5 model, FP32, formal losses, clip0.5, batch8, grad accumulation1; only optimizer LR and its config record differ',
        'training_rng': 'Same global updates5617..6128, seed1100000+step, original per-two-step permutation formula',
        'max_total_seconds': TOTAL_SECONDS, 'max_branch_seconds': BRANCH_SECONDS,
        'max_training_seconds_per_branch': TRAIN_SECONDS,
        'evaluation': 'Both branches: all seen cases then all old heldout_train cases at6128; original RK4/50 and frozen gates; no intermediate model selection',
        'save_order': 'Save model and Adam before any endpoint evaluation; save seen assessment before heldout assessment',
        'early_success': False,
        'stop': 'No automatic restart or retuning; nonfinite, state/source mismatch, >8GiB allocated or fixed time limit stops run. Unequal updates invalidate pairing.',
        'relative_comparison': 'Report every matched case and mean change against control and parent; no new binary benefit threshold or significance claim from overlapping windows',
        'extra_metrics': 'Finger jerk and boundary jerk descriptive only; do not change original gate',
        'heldout': 'Previously observed E090/E091 train holdouts; never optimized, descriptive tracking, not independent confirmation',
        'resume_check': 'Exact model/Adam hashes, fixed bridge replay and first-window RK4 replay on both branches; equal first-update losses, gradients and batch ids',
        'limitations': 'One initialization, two seen clips with16 overlapping windows, two sampling seeds and512 new steps. Endpoint comparison only; no full-data, convergence, diversity or architecture impossibility claim.'})
    OUT.mkdir(exist_ok=False)
    write_json(OUT, 'protocol.json', protocol)
    for name in BRANCHES:
        directory = OUT/name
        directory.mkdir()
        for filename in ('data.npz', 'config.json'):
            shutil.copyfile(PARENT/filename, directory/filename)
        write_json(directory, 'protocol.json', protocol)
    with zipfile.ZipFile(OUT/'source_snapshot.zip', 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for relative in protocol['source_hashes']:
            archive.write(b.ROOT/relative, relative)
    write_json(OUT, 'status.json', {'stage': 'PREPARED', 'protocol_sha256': b.digest(OUT/'protocol.json')})
    print(json.dumps({'prepared': str(OUT), 'sources': len(protocol['source_hashes'])}), flush=True)


def run_branch(name, lr, protocol, overall_started):
    started = time.perf_counter()
    directory = OUT/name
    def status(stage, **extra):
        row = {'stage': stage, 'branch': name, 'lr': lr,
               'branch_seconds': time.perf_counter()-started,
               'total_seconds': time.perf_counter()-overall_started, **extra}
        write_json(directory, 'status.json', row)
        write_json(OUT, 'status.json', row)
        print(json.dumps(row), flush=True)
    def save(name, value):
        write_json(directory, name, value)
    status('RESTORING')
    free, _ = torch.cuda.mem_get_info()
    if free < 8*2**30:
        raise RuntimeError('Need8GiB free CUDA memory; do not compete with other work')
    checkpoint = torch.load(str(PARENT/'final_benchmark.tar'), map_location='cpu')
    assert checkpoint['step'] == START
    assert checkpoint['scope'] == 'MEMORIZATION_CONTINUATION_NOT_PRODUCTION'
    assert checkpoint['protocol_sha256'] == protocol['parent_protocol_sha256']
    opt = b.types.SimpleNamespace(**checkpoint['config'])
    opt.device = torch.device(opt.device)
    assert (opt.lr, opt.batch_size, opt.grad_accum_steps) == (.0002, 8, 1)
    assert (opt.fm_prefix_unconditional_prob, opt.fm_prefix_context_noise_std) == (0., 0.)
    assert (opt.fm_solver, opt.fm_sample_steps) == ('rk4', 50)
    assert (opt.fm_transition_blend, opt.fm_rotation_speed_limit_deg, opt.fm_rotation_smoothing_strength) == (0, 0., 0.)
    b.validate_auxiliary_options(opt)
    torch.manual_seed(602925)
    model = b.UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
        aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim, num_frames=opt.n_poses,
        num_layers=opt.num_layers, latent_dim=opt.latent_dim, no_clip=opt.no_clip,
        no_eff=opt.no_eff, pe_type=opt.PE).to(opt.device)
    model.load_state_dict(checkpoint['encoder'], strict=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=.0002)
    expected_adam = c.nested_hash(checkpoint['opt_encoder'])
    optimizer.load_state_dict(checkpoint['opt_encoder'])
    initial = b.state_hash(model)
    assert initial == protocol['parent_final_state_sha256']
    assert c.nested_hash(optimizer.state_dict()) == expected_adam
    assert {int(state['step']) for state in optimizer.state.values()} == {START}
    # The only intervention. This checks moments, steps and every other group option.
    moments = set_lr_only(optimizer, lr)
    opt.lr = lr
    config = {k: (str(v) if isinstance(v, torch.device) else v) for k, v in vars(opt).items()}
    save('effective_config.json', config)
    del checkpoint
    bank = dict(np.load(directory/'data.npz', allow_pickle=False))
    trainer = b.trainer_class()()
    trainer.opt, trainer.device, trainer.epoch = opt, opt.device, 0
    trainer.encoder, trainer.diffusion = model, b.FlowMatching(opt)
    trainer.axis_angle_mean = torch.from_numpy(bank['aa_mean']).float()
    trainer.axis_angle_std = torch.from_numpy(bank['aa_std']).float().clamp_min(.01)
    trainer.face_std = bank['face_std']
    trainer.mse_criterion = torch.nn.MSELoss(reduction='none')
    torch.cuda.reset_peak_memory_stats()
    helpers = c.bound_helpers({'started': started, 'status': status, 'opt': opt,
        'model': model, 'optimizer': optimizer, 'bank': bank, 'trainer': trainer})
    # All inherited helper functions share this namespace; numerical bodies are unchanged.
    namespace = helpers['update'].__globals__
    def check_budget():
        if torch.cuda.max_memory_allocated() > 8*2**30:
            raise RuntimeError('8GiB allocated-memory cap exceeded')
        if time.perf_counter()-started > BRANCH_SECONDS or time.perf_counter()-overall_started > TOTAL_SECONDS:
            raise TimeoutError('Frozen branch or total wall-clock cap reached')
    namespace.update(OUT=directory, save_json=save, check_budget=check_budget)
    baseline = helpers['fixed_probe']()
    parent = json.loads((PARENT/f'seen_step{START}_report.json').read_text())
    expected = parent['fixed_bridge_losses']
    np.testing.assert_allclose(list(baseline.values()), [expected[k] for k in baseline], rtol=0, atol=0)
    with torch.no_grad():
        data, cond, _ = helpers['batch']('seen', [0, b.WINDOWS])
        prefix = b.condition(data[1])
        torch.manual_seed(b.SEEDS[0])
        model.eval()
        kwargs = {'audio_emb': data[0], 'person_id': data[2],
            'length': torch.full((2,), 34, device=opt.device, dtype=torch.long),
            'add_cond': cond, 'pe_type': opt.PE, 'y': prefix}
        replay = trainer.diffusion.sample_with_inpaint(model, data[1].shape, kwargs, prefix,
            progress=False, device=opt.device).detach().cpu().numpy()
    with np.load(PARENT/f'seen_step{START}_outputs.npz', allow_pickle=False) as old:
        np.testing.assert_array_equal(replay, old[f'teacher_{b.SEEDS[0]}'][0])
    save('resume_check.json', {'passed': True, 'model_sha256': initial, 'adam_sha256_before_lr': expected_adam,
        'adam_moments_and_steps_sha256': moments, 'only_lr_changed': True,
        'fixed_probe_exact': True, 'paired_first_window_exact': True})
    del replay, data, cond, prefix, kwargs
    status('RESUME_CHECK_PASSED', step=START)
    training_started = time.perf_counter()
    first_update = None
    for step in range(START+1, END+1):
        if time.perf_counter()-training_started > TRAIN_SECONDS:
            raise TimeoutError('Frozen training-stage cap reached; unequal steps cannot be paired')
        row = helpers['update'](step)
        with (directory/'training.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row)+'\n')
        if first_update is None:
            first_update = row
            if name != 'control':
                control_first = json.loads((OUT/'control/training.jsonl').read_text().splitlines()[0])
                assert row == control_first, 'Paired first losses, gradients or data differ'
        if step == START+1 or (step-START)%64 == 0:
            status('TRAINING', step=step, total=END, loss=row['losses']['final_loss'])
    training_seconds = time.perf_counter()-training_started
    model.eval()
    assert {int(state['step']) for state in optimizer.state.values()} == {END}
    final_state = b.state_hash(model)
    final_adam = c.nested_hash(optimizer.state_dict())
    torch.save({'encoder': model.state_dict(), 'opt_encoder': optimizer.state_dict(), 'config': config,
        'step': END, 'scope': 'MEMORIZATION_LR_PAIR_NOT_PRODUCTION', 'branch': name,
        'protocol_sha256': b.digest(OUT/'protocol.json'), 'source_hashes': protocol['source_hashes']},
        directory/'final_benchmark.tar')
    report = {'status': 'MODEL_SAVED_BEFORE_EVALUATION', 'branch': name, 'lr': lr,
        'updates': END, 'additional_updates': COUNT, 'training_seconds': training_seconds,
        'initial_state_sha256': initial, 'final_state_sha256': final_state,
        'final_adam_sha256': final_adam, 'checkpoint_sha256': b.digest(directory/'final_benchmark.tar'),
        'seen': None, 'heldout': None, 'first_update': first_update}
    save('report.json', report)
    status('MODEL_SAVED', step=END)
    report['seen'] = helpers['evaluate'](END)
    report['status'] = 'MODEL_AND_SEEN_SAVED'
    save('report.json', report)
    report['heldout'] = helpers['evaluate'](END, 'heldout_train')
    assert b.state_hash(model) == final_state
    assert c.nested_hash(optimizer.state_dict()) == final_adam
    assert sources() == protocol['source_hashes']
    check_budget()
    report.update(status='PAIRED_BRANCH_COMPLETE_NOT_PRODUCTION', seconds=time.perf_counter()-started,
        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20, source_unchanged=True,
        evaluation_state_unchanged=True)
    save('report.json', report)
    status('BRANCH_COMPLETE', step=END, seen_all_pass=report['seen']['all_pass'], heldout_all_pass=report['heldout']['all_pass'])
    # Break the namespace/function cycle so the next branch restores with empty CUDA memory.
    namespace.clear()
    return report


def main():
    started = time.perf_counter()
    protocol = json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
    assert sources() == protocol['source_hashes']
    assert b.digest(PARENT/'final_benchmark.tar') == protocol['parent_checkpoint_sha256']
    for name in BRANCHES:
        assert b.digest(OUT/name/'data.npz') == protocol['data_sha256']
    with (OUT/'run_started.json').open('x', encoding='utf-8') as stream:
        json.dump({'local': time.strftime('%Y-%m-%d %H:%M:%S')}, stream)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()
    reports = {}
    try:
        for name, lr in BRANCHES.items():
            reports[name] = run_branch(name, lr, protocol, started)
            gc.collect()
            torch.cuda.empty_cache()
        logs = {name: [json.loads(line) for line in (OUT/name/'training.jsonl').read_text().splitlines()] for name in BRANCHES}
        for rows in logs.values():
            assert [r['step'] for r in rows] == list(range(START+1, END+1))
        assert [r['indices_in_bank'] for r in logs['control']] == [r['indices_in_bank'] for r in logs['low_lr']]
        assert logs['control'][0] == logs['low_lr'][0]
        write_json(OUT, 'report.json', {'status': 'PAIRED_LR_COMPLETE_NOT_PRODUCTION', 'branches': reports,
            'same_updates_batches_and_first_gradient': True, 'seconds': time.perf_counter()-started,
            'source_unchanged': sources() == protocol['source_hashes'], 'limitations': protocol['limitations']})
        write_json(OUT, 'status.json', {'stage': 'COMPLETE', 'seconds': time.perf_counter()-started})
        print('PAIRED_LR_COMPLETE_NOT_PRODUCTION', flush=True)
    except Exception as error:
        write_json(OUT, 'stop.json', {'error': repr(error), 'seconds': time.perf_counter()-started})
        write_json(OUT, 'status.json', {'stage': 'STOP', 'error': repr(error), 'seconds': time.perf_counter()-started})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('prepare', 'run'))
    args = parser.parse_args()
    prepare() if args.stage == 'prepare' else main()
