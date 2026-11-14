# -*- coding: utf-8 -*-
"""E108: isolate five-dimensional brow history in E107's fixed second window."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import torch

import run_v5_late_lr_pair as r

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA'
E107 = BASE/'brow_initial_seed_transfer_v1'
CAPTURE = BASE/'brow_train_target_feasibility_v1'
OUT = BASE/'brow_history_seed_isolation_v1'
SELF = Path(__file__).resolve()
SEEDS = (100925, 107001, 107002, 107003, 107004)
SECOND_SEED = 100926
BROW = slice(141, 146)
MAX_SECONDS = 180
MAX_MIB = 2048


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def write(name, value):
    (OUT/name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def validate(protocol):
    for rel, expected in {**protocol['source_hashes'], **protocol['input_hashes']}.items():
        assert digest(ROOT/rel) == expected, rel
    assert digest(protocol['checkpoint']['path']) == protocol['checkpoint']['sha256']


def contexts_for(pred):
    assert pred.shape == (5, 4, 2, 34, 192)
    base = pred[0, :, 0, 10:30, :]
    contexts = np.broadcast_to(base[None], (5, 4, 20, 192)).copy()
    contexts[:, :, :, BROW] = pred[:, :, 0, 10:30, BROW]
    assert contexts.dtype == np.float32
    np.testing.assert_array_equal(contexts[0], base)
    keep = np.r_[0:141, 146:192]
    np.testing.assert_array_equal(contexts[:, :, :, keep], np.broadcast_to(base[None, :, :, keep], (5, 4, 20, 187)))
    np.testing.assert_array_equal(contexts[:, :, :, BROW], pred[:, :, 0, 10:30, BROW])
    return contexts


def prepare():
    assert not OUT.exists(), 'Preserve evidence; do not overwrite'
    prior = read(E107/'protocol.json')
    for rel, expected in {**prior['source_hashes'], **prior['input_hashes']}.items():
        assert digest(ROOT/rel) == expected, rel
    assert read(E107/'completion.json')['status'] == 'COMPLETE_VERIFIED_DESCRIPTIVE'
    assert read(E107/'independent_verification.json')['status'] == 'PASS'
    assert read(E107/'published.json')['status'] == 'PUBLISHED_VERIFIED_DESCRIPTIVE'
    assert tuple(prior['seeds']) == SEEDS and prior['second_window_seed'] == SECOND_SEED
    assert digest(prior['checkpoint']['path']) == prior['checkpoint']['sha256']
    pred = np.load(E107/'predictions.npy', allow_pickle=False)
    contexts_for(pred)
    assert digest(E107/'predictions.npy') == read(E107/'run.json')['predictions_sha256']
    sources = {**prior['source_hashes'], SELF.relative_to(ROOT).as_posix(): digest(SELF)}
    files = [E107/name for name in ('protocol.json', 'predictions.npy', 'summary.json', 'completion.json',
             'independent_verification.json', 'published.json')]
    files += [CAPTURE/'train_data.npz', BASE/'late_lr_pair_v1/config.json']
    OUT.mkdir()
    write('protocol.json', {
        'experiment': 'E108', 'kind': 'paired brow-only second-window history intervention on fixed E14 model',
        'checkpoint': prior['checkpoint'], 'source_hashes': sources,
        'input_hashes': {f.relative_to(ROOT).as_posix(): digest(f) for f in files},
        'seeds': SEEDS, 'second_window_seed': SECOND_SEED, 'reference_seed': SEEDS[0],
        'reference_context': 'E107 seed100925 first output frames10:30 all192D',
        'intervention': 'For each of five fixed E107 first-window seeds, replace only physical brow coefficient columns141:146 of the reference 20-frame normalized history. The other187 dimensions, mask, current audio, speaker, GT and second-window RNG remain fixed. Do not feed intervention output forward.',
        'sampling': 'Original production RK4/50, FP32 deterministic, batch4. Five second-window calls: one exact replay control then four new interventions. No smoothing, postprocessing, optimizer or parameter updates.',
        'replay_gate': 'Seed100925 second-window output must match archived E107 reference all192D within 1e-5 before other seeds run.',
        'metrics': 'Physical brow5 committed20:30: mean bias, RMSE, within-window amplitude/GT, interior jerk/GT. Compare paired brow-only response to archived full-history response, both at same reference, on mean bias and entire committed frames; normalized nonbrow output sensitivity also recorded. No one metric authorizes a repair.',
        'stop': '180sec total, 2048MiB CUDA allocated, at least4GiB free; partial receipts preserved; no retries or changed batches.',
        'limits': 'Five fixed seeds, four previously inspected training clips, one conditioned window. Brow-only local effect at a fixed nonbrow history, not additive causal percentage, long-chain stability or naturalness. Reserved confirmation untouched.'})
    with zipfile.ZipFile(OUT/'analysis_source.zip', 'x') as z:
        z.write(SELF, SELF.relative_to(ROOT).as_posix())
    write('status.json', {'stage': 'PREPARED', 'calls': 0})
    print(json.dumps({'stage': 'PREPARED', 'source_count': len(sources), 'calls': 5}), flush=True)


def sample(trainer, opt, bank, context):
    mask = torch.zeros_like(context, dtype=torch.bool)
    mask[:, :20] = True
    condition = {'gt': context, 'outpainting_mask': mask}
    return trainer.diffusion.sample_with_inpaint(trainer.encoder, (4, 34, 192),
        model_kwargs={'audio_emb': torch.from_numpy(bank['aud_feat'][:, 1]).to(opt.device),
            'length': torch.full((4,), 34, dtype=torch.long, device=opt.device),
            'person_id': trainer.one_hot(torch.from_numpy(bank['id'][:, 1]), opt.speaker_dim).to(opt.device),
            'add_cond': {'pretrain_aud_feat': torch.from_numpy(bank['pretrain_aud_feat'][:, 1]).to(opt.device)},
            'y': condition, 'pe_type': opt.PE}, inpaint_dict=condition, progress=False, device=opt.device)


def run():
    started = time.perf_counter()
    protocol = read(OUT/'protocol.json'); validate(protocol)
    assert not (OUT/'outputs.npy').exists()
    calls = 0
    def status(stage, **more):
        row = {'stage': stage, 'seconds': time.perf_counter()-started, 'calls': calls, **more}
        write('status.json', row); print(json.dumps(row), flush=True)
    def cap():
        if time.perf_counter()-started > MAX_SECONDS: raise TimeoutError('E108 time cap')
        if torch.cuda.max_memory_allocated()/2**20 > MAX_MIB: raise RuntimeError('E108 allocated VRAM cap')
    try:
        torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 4*2**30
        torch.cuda.reset_peak_memory_stats()
        pred = np.load(E107/'predictions.npy', allow_pickle=False)
        contexts = contexts_for(pred)
        np.save(OUT/'contexts.npy', contexts)
        bank = dict(np.load(CAPTURE/'train_data.npz', allow_pickle=False))
        opt = r.make_options(read(BASE/'late_lr_pair_v1/config.json'), 'low_lr', r.BRANCHES['low_lr'])
        opt.mode = 'test'; status('RESTORING')
        trainer = r.p.construct(opt)
        assert not hasattr(trainer, 'opt_encoder')
        state = torch.load(protocol['checkpoint']['path'], map_location='cpu', mmap=True)
        trainer.encoder.load_state_dict(state['encoder'], strict=True); del state
        assert r.nested_hash(trainer.encoder.state_dict()) == protocol['checkpoint']['model_sha256']
        trainer.eval_mode(); status('RESTORED')
        outputs = []
        with torch.no_grad():
            for index, seed in enumerate(SEEDS):
                cap(); r.seed(SECOND_SEED)
                context = torch.zeros((4, 34, 192), device=opt.device)
                context[:, :20] = torch.from_numpy(contexts[index]).to(opt.device)
                current = sample(trainer, opt, bank, context)
                calls += 1
                assert current.shape == (4, 34, 192) and torch.isfinite(current).all()
                assert torch.equal(current[:, :20], context[:, :20])
                value = current.cpu().numpy()
                if index == 0:
                    np.testing.assert_allclose(value, pred[0, :, 1], atol=1e-5, rtol=0)
                    write('baseline_replay.json', {'status': 'PASS_EXACT', 'max_abs_normalized_diff': float(np.max(np.abs(value-pred[0, :, 1]))), 'before_interventions': True})
                outputs.append(value)
                status('REPLAYED' if index == 0 else 'INTERVENED', seed=seed)
        assert calls == 5
        assert r.nested_hash(trainer.encoder.state_dict()) == protocol['checkpoint']['model_sha256']
        assert digest(protocol['checkpoint']['path']) == protocol['checkpoint']['sha256']
        validate(protocol); cap()
        np.save(OUT/'outputs.npy', np.stack(outputs))
        write('run.json', {'status': 'COMPLETE_PENDING_ANALYSIS', 'calls': calls, 'new_model_calls': 4,
            'replay_model_calls': 1, 'parameter_updates': 0, 'model_unchanged': True,
            'outputs_sha256': digest(OUT/'outputs.npy'), 'contexts_sha256': digest(OUT/'contexts.npy'),
            'wall_seconds': time.perf_counter()-started,
            'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20})
        status('COMPLETE_PENDING_ANALYSIS')
    except Exception as error:
        status('STOPPED', error=repr(error))
        write('failure.json', {'error': repr(error), 'calls': calls})
        raise


def rms(value):
    return float(np.sqrt(np.mean(np.asarray(value, dtype=np.float64)**2)))


def projection(left, right):
    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    denominator = float(np.dot(b, b))
    return float(np.dot(a, b)/denominator) if denominator > 1e-20 else None


def cosine(left, right):
    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    denominator = float(np.linalg.norm(a)*np.linalg.norm(b))
    return float(np.dot(a, b)/denominator) if denominator > 1e-20 else None


def analyze():
    protocol = read(OUT/'protocol.json'); validate(protocol)
    report = read(OUT/'run.json'); assert report['status'] == 'COMPLETE_PENDING_ANALYSIS'
    assert digest(OUT/'outputs.npy') == report['outputs_sha256']
    assert digest(OUT/'contexts.npy') == report['contexts_sha256']
    output = np.load(OUT/'outputs.npy', allow_pickle=False)
    pred = np.load(E107/'predictions.npy', allow_pickle=False)
    contexts = np.load(OUT/'contexts.npy', allow_pickle=False)
    np.testing.assert_array_equal(contexts, contexts_for(pred))
    np.testing.assert_array_equal(output[0], pred[0, :, 1])
    np.testing.assert_array_equal(output[:, :, :20], contexts)
    assert output.shape == (5, 4, 34, 192)
    bank = np.load(CAPTURE/'train_data.npz', allow_pickle=False)
    std = bank['face_std'][:5]; mean = bank['face_mean'][:5]
    brow_only = output[..., BROW].astype(np.float64)*std + mean
    full = pred[:, :, 1, :, BROW].astype(np.float64)*std + mean
    truth = bank['target'][:, 1, :, BROW].astype(np.float64)*std + mean
    assert truth.shape == (4, 34, 5)
    starts = [int(row['start']) for row in read(CAPTURE/'protocol.json')['chains']]
    rows = []
    for seed_index, seed in enumerate(SEEDS):
        for chain in range(4):
            item = {'seed': seed, 'chain_start': starts[chain]}
            for label, array in (('brow_only', brow_only), ('full_history', full)):
                x = array[seed_index, chain]
                g = truth[chain]
                commit = x[20:30]; target = g[20:30]
                err = commit-target
                item[label] = {
                    'mean_bias_rms': rms(err.mean(axis=0)),
                    'commit_rmse': rms(err),
                    'centered_error_rms': rms(err-err.mean(axis=0)),
                    'within_window_amplitude_ratio': rms(commit-commit.mean(axis=0))/rms(target-target.mean(axis=0)),
                    'interior_jerk_ratio': rms(np.diff(x, n=3, axis=0)[20:27])/rms(np.diff(g, n=3, axis=0)[20:27])}
            rows.append(item)
    direct = brow_only[1:, :, 20:30]-brow_only[0, :, 20:30][None]
    whole = full[1:, :, 20:30]-full[0, :, 20:30][None]
    direct_bias = direct.mean(axis=2)
    whole_bias = whole.mean(axis=2)
    keep = np.r_[0:141, 146:192]
    nonbrow = output[1:, :, 20:30, :][..., keep].astype(np.float64)-output[0, :, 20:30, :][None, ..., keep].astype(np.float64)
    paired = []
    for seed_index, seed in enumerate(SEEDS[1:], 1):
        for chain in range(4):
            a, b = direct[seed_index-1, chain], whole[seed_index-1, chain]
            paired.append({'seed': seed, 'chain_start': starts[chain],
                'first_history_brow_shift_rms': rms((contexts[seed_index, chain, :, BROW]-contexts[0, chain, :, BROW])*std),
                'brow_only_output_shift_rms': rms(a), 'full_history_output_shift_rms': rms(b),
                'brow_only_nonbrow_normalized_shift_rms': rms(nonbrow[seed_index-1, chain]),
                'brow_only_mean_bias_shift_rms': rms(direct_bias[seed_index-1, chain]),
                'full_history_mean_bias_shift_rms': rms(whole_bias[seed_index-1, chain]),
                'bias_shift_projection_on_full': projection(direct_bias[seed_index-1, chain], whole_bias[seed_index-1, chain]),
                'bias_shift_cosine_with_full': cosine(direct_bias[seed_index-1, chain], whole_bias[seed_index-1, chain])})
    pooled = {'brow_only_output_shift_rms': rms(direct), 'full_history_output_shift_rms': rms(whole),
        'brow_only_mean_bias_shift_rms': rms(direct_bias), 'full_history_mean_bias_shift_rms': rms(whole_bias),
        'bias_shift_projection_on_full': projection(direct_bias, whole_bias),
        'bias_shift_cosine_with_full': cosine(direct_bias, whole_bias),
        'brow_only_nonbrow_normalized_shift_rms': rms(nonbrow)}
    for label, array in (('brow_only', brow_only), ('full_history', full)):
        err = array[:, :, 20:30]-truth[None, :, 20:30]
        pooled[label+'_commit_rmse'] = rms(err)
        pooled[label+'_seed_bias_dispersion_rms'] = rms(err.mean(axis=2)-err.mean(axis=2).mean(axis=0))
    assert np.isfinite(direct).all() and np.isfinite(whole).all() and np.isfinite(nonbrow).all()
    summary = {'status': 'ANALYZED_VERIFIED', 'seeds': SEEDS, 'reference_seed': SEEDS[0],
        'sample_rows': rows, 'paired_interventions': paired, 'pooled': pooled,
        'new_model_calls': 4, 'replay_model_calls': 1, 'parameter_updates': 0,
        'limits': 'Local brow-only direct effect at a fixed nonbrow reference history. Projection is descriptive alignment with archived full-history effect, not a causal contribution percentage. No long chain, fresh data, training or visual naturalness assessment.'}
    validate(protocol)
    np.savez_compressed(OUT/'effect_arrays.npz', direct=direct, full=whole, direct_bias=direct_bias,
                        full_bias=whole_bias, truth=truth, seeds=np.asarray(SEEDS))
    write('summary.json', summary)
    write('completion.json', {'status': 'COMPLETE_VERIFIED_DESCRIPTIVE',
        'source_count': len(protocol['source_hashes']), 'new_model_calls': 4, 'replay_model_calls': 1,
        'parameter_updates': 0, 'summary_sha256': digest(OUT/'summary.json'),
        'effect_arrays_sha256': digest(OUT/'effect_arrays.npz')})
    write('status.json', {'stage': 'COMPLETE_VERIFIED_DESCRIPTIVE'})
    print(json.dumps({'status': 'PASS', 'pooled': pooled, 'paired': paired}, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=('prepare', 'run', 'analyze'))
    actions = {'prepare': prepare, 'run': run, 'analyze': analyze}
    actions[parser.parse_args().action]()
