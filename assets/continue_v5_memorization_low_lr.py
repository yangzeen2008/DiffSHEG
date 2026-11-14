"""E093: one frozen second endpoint after E092 low-LR memorization success."""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import shutil
import time
import types
import zipfile
import run_v5_memorization_lr_pair as p

b, c, torch, np = p.b, p.c, p.torch, p.np
PARENT = p.OUT/'low_lr'
OUT = b.BASE/'memorization_low_lr_stability_v1'
START, COUNT, END = 6128, 512, 6640
MAX_SECONDS, TRAIN_SECONDS = 1200, 300


def read(directory, name):
    return json.loads((directory/name).read_text(encoding='utf-8'))


def save(name, value):
    p.write_json(OUT, name, value)


def sources():
    return {**p.sources(), Path(__file__).relative_to(b.ROOT).as_posix(): b.digest(__file__)}


def prepare():
    parent = read(PARENT, 'report.json')
    old = read(PARENT, 'protocol.json')
    assert parent['updates'] == START and parent['seen']['all_pass']
    assert read(p.OUT, 'verification.json')['passed']
    assert p.sources() == old['source_hashes']
    assert b.digest(PARENT/'final_benchmark.tar') == parent['checkpoint_sha256']
    assert b.digest(PARENT/'data.npz') == old['data_sha256']
    protocol = {key: copy.deepcopy(old[key]) for key in (
        'selection', 'data_sha256', 'cache_id', 'stats_id', 'sampling_seeds', 'solver',
        'postprocessing', 'condition', 'rolling', 'quality_gate_per_chain_seed')}
    protocol.update({
        'status': 'FROZEN_BEFORE_MODEL_OR_UPDATES', 'experiment': 'E-093 low-LR second endpoint',
        'user_authorized': True, 'question': 'Do all eight original seen cases still pass after512 more updates at the same low LR?',
        'initialization': 'Exact E092 low_lr step6128 weights, buffers, Adam moments and steps; LR unchanged at2e-5',
        'parent_checkpoint_sha256': parent['checkpoint_sha256'],
        'parent_final_state_sha256': parent['final_state_sha256'],
        'parent_final_adam_sha256': parent['final_adam_sha256'],
        'parent_protocol_sha256': b.digest(PARENT/'protocol.json'),
        'start_update': START, 'end_update': END, 'additional_updates': COUNT,
        'lr': .00002, 'max_total_seconds': MAX_SECONDS, 'max_training_seconds': TRAIN_SECONDS,
        'training': 'Same full v5 FP32, formal loss, sixteen windows, batch8, clip0.5 and exact GT20 prefix; no LR or loss changes',
        'training_rng': 'Continue original global-step permutations and seed1100000+step at6129..6640',
        'evaluation': 'At6640: all original seen cases, then all old heldout_train cases; RK4/50, same two seeds, teacher and rolling, no postprocessing',
        'success': 'Parent6128 and new6640 both pass every original seen gate in both modes: two consecutive scheduled endpoints only, not convergence',
        'heldout': 'Old E090/091/092 train holdouts, never optimized; descriptive tracking, not independent confirmation or promotion gate',
        'extra_metrics': 'Finger and boundary jerk descriptive; no new gates or threshold adjustment',
        'stop': '512updates, time limits, nonfinite state or loss, >8GiB CUDA allocation, source/state mismatch; no adaptive retry or automatic expansion',
        'save_order': 'Save model and full Adam before endpoint sampling, then persist seen before heldout',
        'limitations': 'One initialization, two short seen clips, overlapping windows and previously observed seeds. No intermediate quality checks, independent replication, full-data, diversity or production claim.',
        'source_hashes': sources()})
    OUT.mkdir(exist_ok=False)
    shutil.copyfile(PARENT/'data.npz', OUT/'data.npz')
    shutil.copyfile(PARENT/'effective_config.json', OUT/'config.json')
    save('protocol.json', protocol)
    with zipfile.ZipFile(OUT/'source_snapshot.zip', 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for relative in protocol['source_hashes']:
            archive.write(b.ROOT/relative, relative)
    save('status.json', {'stage': 'PREPARED', 'start': START, 'end': END})
    print(json.dumps({'prepared': str(OUT), 'source_count': len(protocol['source_hashes'])}), flush=True)


def run():
    started = time.perf_counter()
    protocol = read(OUT, 'protocol.json')
    parent = read(PARENT, 'report.json')
    assert sources() == protocol['source_hashes']
    assert b.digest(OUT/'data.npz') == protocol['data_sha256']
    assert b.digest(PARENT/'final_benchmark.tar') == protocol['parent_checkpoint_sha256']
    with (OUT/'run_started.json').open('x', encoding='utf-8') as stream:
        json.dump({'local': time.strftime('%Y-%m-%d %H:%M:%S')}, stream)
    def status(stage, **extra):
        row = {'stage': stage, 'seconds': time.perf_counter()-started, **extra}
        save('status.json', row)
        print(json.dumps(row), flush=True)
    try:
        status('RESTORING')
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        assert torch.cuda.is_available()
        free, _ = torch.cuda.mem_get_info()
        if free < 8*2**30:
            raise RuntimeError('Need8GiB free CUDA memory; do not compete with other work')
        checkpoint = torch.load(str(PARENT/'final_benchmark.tar'), map_location='cpu')
        assert checkpoint['step'] == START and checkpoint['branch'] == 'low_lr'
        assert checkpoint['scope'] == 'MEMORIZATION_LR_PAIR_NOT_PRODUCTION'
        assert checkpoint['protocol_sha256'] == protocol['parent_protocol_sha256']
        opt = types.SimpleNamespace(**checkpoint['config'])
        opt.device = torch.device(opt.device)
        assert (opt.lr, opt.batch_size, opt.grad_accum_steps) == (.00002, 8, 1)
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
        optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr)
        optimizer.load_state_dict(checkpoint['opt_encoder'])
        assert b.state_hash(model) == protocol['parent_final_state_sha256']
        assert c.nested_hash(optimizer.state_dict()) == protocol['parent_final_adam_sha256']
        assert {int(s['step']) for s in optimizer.state.values()} == {START}
        assert {g['lr'] for g in optimizer.param_groups} == {opt.lr}
        config = {k: (str(v) if isinstance(v, torch.device) else v) for k, v in vars(opt).items()}
        assert config == checkpoint['config'] == read(OUT, 'config.json')
        save('effective_config.json', config)
        del checkpoint
        bank = dict(np.load(OUT/'data.npz', allow_pickle=False))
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
        helpers['update'].__globals__.update(OUT=OUT, MAX_SECONDS=MAX_SECONDS, save_json=save)
        baseline = helpers['fixed_probe']()
        expected = parent['seen']['fixed_bridge_losses']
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
        save('resume_check.json', {'passed': True, 'model_exact': True, 'adam_exact': True,
            'runtime_config_exact': True, 'fixed_probe_exact': True, 'first_window_RK4_exact': True,
            'start_step': START})
        del data, cond, prefix, kwargs, replay
        status('RESUME_CHECK_PASSED', step=START)
        training_started = time.perf_counter()
        for step in range(START+1, END+1):
            if time.perf_counter()-training_started > TRAIN_SECONDS:
                raise TimeoutError('Frozen300second training cap exceeded')
            row = helpers['update'](step)
            with (OUT/'training.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(row)+'\n')
            if step == START+1:
                assert {int(s['step']) for s in optimizer.state.values()} == {step}
                assert b.state_hash(model) != protocol['parent_final_state_sha256']
                save('first_update_check.json', {'passed': True, 'retained_as_first_of512': True, 'step': step})
            if step == START+1 or (step-START)%64 == 0:
                status('TRAINING', step=step, loss=row['losses']['final_loss'])
        training_seconds = time.perf_counter()-training_started
        assert {int(s['step']) for s in optimizer.state.values()} == {END}
        model.eval()
        final_state = b.state_hash(model)
        final_adam = c.nested_hash(optimizer.state_dict())
        torch.save({'encoder': model.state_dict(), 'opt_encoder': optimizer.state_dict(),
            'config': config, 'step': END, 'scope': 'MEMORIZATION_STABILITY_NOT_PRODUCTION',
            'protocol_sha256': b.digest(OUT/'protocol.json'), 'source_hashes': protocol['source_hashes']},
            OUT/'final_benchmark.tar')
        report = {'status': 'MODEL_SAVED_BEFORE_EVALUATION', 'updates': END, 'additional_updates': COUNT,
            'lr': opt.lr, 'training_seconds': training_seconds, 'final_state_sha256': final_state,
            'final_adam_sha256': final_adam, 'checkpoint_sha256': b.digest(OUT/'final_benchmark.tar'),
            'seen': None, 'heldout': None, 'parent_seen_all_pass': parent['seen']['all_pass']}
        save('report.json', report)
        status('MODEL_SAVED', step=END)
        report['seen'] = helpers['evaluate'](END)
        report['status'] = 'MODEL_AND_SEEN_SAVED'
        save('report.json', report)
        report['heldout'] = helpers['evaluate'](END, 'heldout_train')
        assert b.state_hash(model) == final_state
        assert c.nested_hash(optimizer.state_dict()) == final_adam
        assert sources() == protocol['source_hashes']
        helpers['check_budget']()
        report.update(status='LOW_LR_SECOND_ENDPOINT_COMPLETE_NOT_PRODUCTION',
            two_consecutive_seen_passes=bool(parent['seen']['all_pass'] and report['seen']['all_pass']),
            seconds=time.perf_counter()-started, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
            source_unchanged=True, evaluation_state_unchanged=True, limitations=protocol['limitations'])
        save('report.json', report)
        status('COMPLETE', step=END, two_consecutive_seen_passes=report['two_consecutive_seen_passes'],
            heldout_all_pass=report['heldout']['all_pass'])
    except Exception as error:
        save('stop.json', {'error': repr(error), 'seconds': time.perf_counter()-started})
        status('STOP', error=repr(error))
        raise


def verify():
    report, protocol = read(OUT, 'report.json'), read(OUT, 'protocol.json')
    parent = read(PARENT, 'report.json')
    assert report['status'] == 'LOW_LR_SECOND_ENDPOINT_COMPLETE_NOT_PRODUCTION'
    assert sources() == protocol['source_hashes']
    assert report['seconds'] <= MAX_SECONDS and report['training_seconds'] <= TRAIN_SECONDS
    assert b.digest(PARENT/'final_benchmark.tar') == protocol['parent_checkpoint_sha256']
    assert b.digest(OUT/'final_benchmark.tar') == report['checkpoint_sha256']
    checkpoint = torch.load(str(OUT/'final_benchmark.tar'), map_location='cpu', mmap=True)
    assert checkpoint['step'] == END and checkpoint['scope'] == 'MEMORIZATION_STABILITY_NOT_PRODUCTION'
    assert checkpoint['protocol_sha256'] == b.digest(OUT/'protocol.json')
    assert checkpoint['source_hashes'] == protocol['source_hashes']
    assert b.state_hash(types.SimpleNamespace(state_dict=lambda: checkpoint['encoder'])) == report['final_state_sha256']
    assert c.nested_hash(checkpoint['opt_encoder']) == report['final_adam_sha256']
    assert {int(s['step']) for s in checkpoint['opt_encoder']['state'].values()} == {END}
    assert {g['lr'] for g in checkpoint['opt_encoder']['param_groups']} == {.00002}
    assert checkpoint['config'] == read(PARENT, 'effective_config.json') == read(OUT, 'effective_config.json')
    del checkpoint
    logs = [json.loads(line) for line in (OUT/'training.jsonl').read_text().splitlines()]
    assert [r['step'] for r in logs] == list(range(START+1, END+1))
    for row in logs:
        step = row['step']
        permutation = np.random.default_rng(602925+(step-1)//2).permutation(16)
        assert row['indices_in_bank'] == permutation[((step-1)%2)*8:((step-1)%2+1)*8].tolist()
    assert b.digest(OUT/'data.npz') == protocol['data_sha256']
    bank = dict(np.load(OUT/'data.npz', allow_pickle=False))
    count = 0
    for split, key in [('seen', 'seen'), ('heldout_train', 'heldout')]:
        with np.load(OUT/f'{split}_step{END}_outputs.npz', allow_pickle=False) as output, \
             np.load(PARENT/f'{split}_step{START}_outputs.npz', allow_pickle=False) as previous:
            np.testing.assert_array_equal(output['target'], previous['target'])
            for case in report[key]['cases']:
                metrics = b.score(output[f"{case['mode']}_{case['seed']}"][:, case['chain']],
                                  output['target'][:, case['chain']], bank)
                assert metrics['pass'] == case['metrics']['pass']
                keys = [k for k in metrics if k != 'pass']
                np.testing.assert_allclose([metrics[k] for k in keys], [case['metrics'][k] for k in keys], rtol=1e-12, atol=1e-12)
                count += 1
    assert report['two_consecutive_seen_passes'] == bool(parent['seen']['all_pass'] and report['seen']['all_pass'])
    result = {'passed': True, 'cpu_only': True, 'extra_updates_or_sampling': 0,
        'verified_updates': len(logs), 'metrics_recomputed': count, 'model_and_adam_hashes_match': True,
        'runtime_config_unchanged': True, 'source_unchanged': True, 'within_budgets': True}
    save('verification.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('prepare', 'run', 'verify'))
    args = parser.parse_args()
    {'prepare': prepare, 'run': run, 'verify': verify}[args.stage]()
