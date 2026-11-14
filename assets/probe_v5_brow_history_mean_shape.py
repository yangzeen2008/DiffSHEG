# -*- coding: utf-8 -*-
"""E109: split E108's brow-history perturbation into mean and centered shape."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import torch

import probe_v5_brow_history_seed_isolation as h

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA'
E107 = BASE/'brow_initial_seed_transfer_v1'
E108 = BASE/'brow_history_seed_isolation_v1'
CAPTURE = BASE/'brow_train_target_feasibility_v1'
OUT = BASE/'brow_history_mean_shape_v1'
SELF = Path(__file__).resolve()
SEEDS = (100925, 107001, 107002, 107003, 107004)
LABELS = ('mean_only', 'shape_only')
MAX_SECONDS = 180
MAX_MIB = 2048


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as file:
        for chunk in iter(lambda: file.read(1024*1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def write(name, value):
    (OUT/name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def validate(protocol):
    for relative, expected in {**protocol['source_hashes'], **protocol['input_hashes']}.items():
        assert digest(ROOT/relative) == expected, relative
    assert digest(protocol['checkpoint']['path']) == protocol['checkpoint']['sha256']


def history_variants(pred):
    assert pred.shape == (5, 4, 2, 34, 192)
    reference = pred[0, :, 0, 10:30].copy()
    original = pred[1:, :, 0, 10:30, 141:146]
    delta = original-reference[None, :, :, 141:146]
    mean = delta.mean(axis=2, keepdims=True)
    shape = delta-mean
    histories = np.broadcast_to(reference[None, None], (2, 4, 4, 20, 192)).copy()
    histories[0, :, :, :, 141:146] = reference[None, :, :, 141:146]+mean
    histories[1, :, :, :, 141:146] = reference[None, :, :, 141:146]+shape
    assert histories.dtype == np.float32
    for start, stop in ((0, 141), (146, 192)):
        np.testing.assert_array_equal(histories[:, :, :, :, start:stop],
            np.broadcast_to(reference[None, None, :, :, start:stop], (2, 4, 4, 20, stop-start)))
    np.testing.assert_allclose((histories[0, :, :, :, 141:146]-reference[None, :, :, 141:146])+
                               (histories[1, :, :, :, 141:146]-reference[None, :, :, 141:146]),
                               delta, atol=5e-7, rtol=0)
    np.testing.assert_allclose((histories[1, :, :, :, 141:146]-reference[None, :, :, 141:146]).mean(axis=2),
                               0, atol=1e-6, rtol=0)
    np.testing.assert_allclose(shape.mean(axis=2), 0, atol=1e-6, rtol=0)
    return reference, histories


def prepare():
    assert not OUT.exists(), 'Preserve evidence; no overwrite or retry'
    previous = read(E108/'protocol.json')
    for relative, expected in {**previous['source_hashes'], **previous['input_hashes']}.items():
        assert digest(ROOT/relative) == expected, relative
    assert read(E108/'completion.json')['status'] == 'COMPLETE_VERIFIED_DESCRIPTIVE'
    assert read(E108/'independent_verification.json')['status'] == 'PASS'
    assert read(E108/'published.json')['status'] == 'PUBLISHED_VERIFIED_DESCRIPTIVE'
    assert tuple(previous['seeds']) == SEEDS
    assert digest(previous['checkpoint']['path']) == previous['checkpoint']['sha256']
    history_variants(np.load(E107/'predictions.npy', allow_pickle=False))
    sources = {**previous['source_hashes'], SELF.relative_to(ROOT).as_posix(): digest(SELF)}
    inputs = [E108/name for name in ('protocol.json', 'contexts.npy', 'outputs.npy', 'summary.json',
              'completion.json', 'independent_verification.json', 'published.json')]
    inputs += [E107/'predictions.npy', CAPTURE/'train_data.npz', BASE/'late_lr_pair_v1/config.json']
    OUT.mkdir()
    write('protocol.json', {
        'experiment': 'E109', 'kind': 'fixed-model mean/centered-shape brow history decomposition',
        'checkpoint': previous['checkpoint'], 'source_hashes': sources,
        'input_hashes': {path.relative_to(ROOT).as_posix(): digest(path) for path in inputs},
        'seeds': SEEDS, 'reference_seed': SEEDS[0], 'second_seed': previous['second_window_seed'],
        'conditions': LABELS,
        'history': 'For each E107 alternative first seed, delta=first output frames10:30 brow5 minus seed100925 reference. mean_only adds the 20-frame time mean delta to each reference brow frame. shape_only adds delta minus its time mean. Other187 history channels stay exactly at seed100925 reference.',
        'sampling': 'Original production RK4/50 FP32 deterministic batch4, second seed100926 reset for every call. One exact baseline replay then 4 mean_only plus 4 shape_only calls; E108 full_brow and baseline outputs reused as archived controls. No closed-loop continuation, optimizer, smoothing or postprocessing.',
        'replay_gate': 'Before eight interventions, baseline output must equal E108 archived seed100925 second-window all192D within 1e-5.',
        'metrics': 'Physical brow5 newly committed frames20:30: mean shift, centered shift, RMSE, amplitude/GT and interior jerk/GT. Compare mean_only and shape_only responses to E108 full_brow response; inspect nonlinear interaction and normalized other-channel response. No acceptance based on bias alone.',
        'stop': '180sec wall time, 2048MiB allocated CUDA, at least4GiB free; preserve partial receipts, no retries or altered batch.',
        'limits': 'Four previously inspected training clips, four fixed alternative seeds, one conditioned window. Local response at one reference history; not causal attribution percentage, long-chain or naturalness proof. Reserved confirmation untouched.'})
    with zipfile.ZipFile(OUT/'analysis_source.zip', 'x') as archive:
        archive.write(SELF, SELF.relative_to(ROOT).as_posix())
    write('status.json', {'stage': 'PREPARED', 'calls': 0})
    print(json.dumps({'stage': 'PREPARED', 'source_count': len(sources), 'calls': 9}), flush=True)


def run():
    started = time.perf_counter()
    protocol = read(OUT/'protocol.json'); validate(protocol)
    assert not (OUT/'outputs.npy').exists()
    calls = 0
    def status(stage, **extra):
        row = {'stage': stage, 'seconds': time.perf_counter()-started, 'calls': calls, **extra}
        write('status.json', row); print(json.dumps(row), flush=True)
    def cap():
        if time.perf_counter()-started > MAX_SECONDS: raise TimeoutError('E109 time cap')
        if torch.cuda.max_memory_allocated()/2**20 > MAX_MIB: raise RuntimeError('E109 allocated VRAM cap')
    try:
        torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 4*2**30
        torch.cuda.reset_peak_memory_stats(); status('RESTORING')
        pred = np.load(E107/'predictions.npy', allow_pickle=False)
        reference, histories = history_variants(pred)
        np.save(OUT/'histories.npy', histories)
        bank = dict(np.load(CAPTURE/'train_data.npz', allow_pickle=False))
        opt = h.r.make_options(read(BASE/'late_lr_pair_v1/config.json'), 'low_lr', h.r.BRANCHES['low_lr'])
        opt.mode = 'test'; trainer = h.r.p.construct(opt)
        assert not hasattr(trainer, 'opt_encoder')
        checkpoint = torch.load(protocol['checkpoint']['path'], map_location='cpu', mmap=True)
        trainer.encoder.load_state_dict(checkpoint['encoder'], strict=True); del checkpoint
        assert h.r.nested_hash(trainer.encoder.state_dict()) == protocol['checkpoint']['model_sha256']
        trainer.eval_mode(); status('RESTORED')
        def sample(history):
            nonlocal calls
            cap(); h.r.seed(protocol['second_seed'])
            context = torch.zeros((4, 34, 192), device=opt.device)
            context[:, :20] = torch.from_numpy(history).to(opt.device)
            with torch.no_grad(): result = h.sample(trainer, opt, bank, context)
            calls += 1
            assert result.shape == (4, 34, 192) and torch.isfinite(result).all()
            assert torch.equal(result[:, :20], context[:, :20])
            return result.cpu().numpy()
        baseline = sample(reference)
        archived = np.load(E108/'outputs.npy', allow_pickle=False)
        np.testing.assert_allclose(baseline, archived[0], atol=1e-5, rtol=0)
        write('baseline_replay.json', {'status': 'PASS_EXACT', 'before_interventions': True,
            'max_abs_normalized_diff': float(np.max(np.abs(baseline-archived[0])))})
        np.save(OUT/'baseline.npy', baseline)
        status('BASELINE_REPLAYED')
        outputs = []
        for condition_index, label in enumerate(LABELS):
            condition = []
            for index, seed in enumerate(SEEDS[1:]):
                condition.append(sample(histories[condition_index, index]))
                status('INTERVENED', condition=label, seed=seed)
            outputs.append(np.stack(condition))
        assert calls == 9
        assert h.r.nested_hash(trainer.encoder.state_dict()) == protocol['checkpoint']['model_sha256']
        assert digest(protocol['checkpoint']['path']) == protocol['checkpoint']['sha256']
        validate(protocol); cap()
        np.save(OUT/'outputs.npy', np.stack(outputs))
        write('run.json', {'status': 'COMPLETE_PENDING_ANALYSIS', 'calls': calls,
            'new_model_calls': 8, 'replay_model_calls': 1, 'parameter_updates': 0,
            'model_unchanged': True, 'histories_sha256': digest(OUT/'histories.npy'),
            'baseline_sha256': digest(OUT/'baseline.npy'), 'outputs_sha256': digest(OUT/'outputs.npy'),
            'wall_seconds': time.perf_counter()-started,
            'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20})
        status('COMPLETE_PENDING_ANALYSIS')
    except Exception as error:
        status('STOPPED', error=repr(error))
        write('failure.json', {'error': repr(error), 'calls': calls})
        raise


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64)**2)))


def projection(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    denom = float(np.dot(b, b))
    return float(np.dot(a, b)/denom) if denom > 1e-20 else None


def cosine(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    denom = float(np.linalg.norm(a)*np.linalg.norm(b))
    return float(np.dot(a, b)/denom) if denom > 1e-20 else None


def analyze():
    protocol = read(OUT/'protocol.json'); validate(protocol)
    run_report = read(OUT/'run.json')
    assert run_report['status'] == 'COMPLETE_PENDING_ANALYSIS'
    for name in ('histories', 'baseline', 'outputs'):
        assert digest(OUT/(name+'.npy')) == run_report[name+'_sha256']
    pred = np.load(E107/'predictions.npy', allow_pickle=False)
    reference, expected_histories = history_variants(pred)
    histories = np.load(OUT/'histories.npy', allow_pickle=False)
    np.testing.assert_array_equal(histories, expected_histories)
    output = np.load(OUT/'outputs.npy', allow_pickle=False)
    baseline = np.load(OUT/'baseline.npy', allow_pickle=False)
    full = np.load(E108/'outputs.npy', allow_pickle=False)[1:]
    assert output.shape == (2, 4, 4, 34, 192) and full.shape == (4, 4, 34, 192)
    np.testing.assert_array_equal(baseline, np.load(E108/'outputs.npy', allow_pickle=False)[0])
    np.testing.assert_array_equal(output[:, :, :, :20], histories)
    bank = np.load(CAPTURE/'train_data.npz', allow_pickle=False)
    std = bank['face_std'][:5]; mean = bank['face_mean'][:5]
    gt = bank['target'][:, 1, :, 141:146].astype(np.float64)*std+mean
    physical_base = baseline[..., 141:146].astype(np.float64)*std+mean
    physical = {
        'mean_only': output[0, ..., 141:146].astype(np.float64)*std+mean,
        'shape_only': output[1, ..., 141:146].astype(np.float64)*std+mean,
        'full_brow': full[..., 141:146].astype(np.float64)*std+mean}
    effects = {label: x[:, :, 20:30]-physical_base[None, :, 20:30] for label, x in physical.items()}
    effect_means = {label: x.mean(axis=2) for label, x in effects.items()}
    residual = effects['full_brow']-effects['mean_only']-effects['shape_only']
    other = np.r_[0:141, 146:192]
    normalized = {'mean_only': output[0], 'shape_only': output[1], 'full_brow': full}
    starts = [int(item['start']) for item in read(CAPTURE/'protocol.json')['chains']]
    pooled = {}
    for label, x in physical.items():
        shift = effects[label]; shift_mean = effect_means[label]
        centered = shift-shift_mean[:, :, None]
        err = x[:, :, 20:30]-gt[None, :, 20:30]
        other_shift = normalized[label][:, :, 20:30, :][..., other]-baseline[None, :, 20:30, :][..., other]
        pooled[label] = {'output_shift_rms': rms(shift), 'mean_shift_rms': rms(shift_mean),
            'centered_shift_rms': rms(centered),
            'mean_shift_squared_fraction': float(np.mean(shift_mean**2)/np.mean(shift**2)),
            'mean_shift_projection_on_full': projection(shift_mean, effect_means['full_brow']),
            'mean_shift_cosine_with_full': cosine(shift_mean, effect_means['full_brow']),
            'commit_rmse': rms(err), 'other187_normalized_output_shift_rms': rms(other_shift)}
    pooled['nonlinear_remainder'] = {'output_shift_rms': rms(residual),
        'mean_shift_rms': rms(residual.mean(axis=2)),
        'centered_shift_rms': rms(residual-residual.mean(axis=2)[:, :, None]),
        'relative_to_full_output_shift': rms(residual)/rms(effects['full_brow'])}
    rows = []
    for si, seed in enumerate(SEEDS[1:]):
        for ch, start in enumerate(starts):
            item = {'seed': seed, 'chain_start': start,
                'input_mean_delta_rms': rms((histories[0, si, ch, :, 141:146]-reference[ch, :, 141:146])*std),
                'input_shape_delta_rms': rms((histories[1, si, ch, :, 141:146]-reference[ch, :, 141:146])*std)}
            for label, values in physical.items():
                x, g = values[si, ch], gt[ch]
                err = x[20:30]-g[20:30]
                item[label] = {'output_shift_rms': rms(effects[label][si, ch]),
                    'mean_shift_rms': rms(effect_means[label][si, ch]),
                    'commit_rmse': rms(err), 'mean_bias_rms': rms(err.mean(axis=0)),
                    'amplitude_ratio_to_gt': rms(x[20:30]-x[20:30].mean(axis=0))/rms(g[20:30]-g[20:30].mean(axis=0)),
                    'interior_jerk_ratio_to_gt': rms(np.diff(x, n=3, axis=0)[20:27])/rms(np.diff(g, n=3, axis=0)[20:27])}
            rows.append(item)
    assert len(rows) == 16 and all(np.isfinite(x).all() for x in effects.values())
    np.savez_compressed(OUT/'effect_arrays.npz', mean_only=effects['mean_only'],
        shape_only=effects['shape_only'], full_brow=effects['full_brow'],
        nonlinear_remainder=residual, gt=gt)
    write('summary.json', {'status': 'ANALYZED_VERIFIED', 'seeds': SEEDS,
        'conditions': LABELS, 'pooled': pooled, 'paired_rows': rows,
        'new_model_calls': 8, 'replay_model_calls': 1, 'parameter_updates': 0,
        'limits': 'One fixed reference and second noise on four known training clips. Mean and centered-shape input components are algebraically defined; model responses can be nonlinear and cross-coupled. Projection is not a causal percentage or repair claim.'})
    write('completion.json', {'status': 'COMPLETE_VERIFIED_DESCRIPTIVE',
        'source_count': len(protocol['source_hashes']), 'new_model_calls': 8,
        'replay_model_calls': 1, 'parameter_updates': 0,
        'summary_sha256': digest(OUT/'summary.json'),
        'effects_sha256': digest(OUT/'effect_arrays.npz')})
    write('status.json', {'stage': 'COMPLETE_VERIFIED_DESCRIPTIVE'})
    print(json.dumps({'status': 'PASS', 'pooled': pooled}, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=('prepare', 'run', 'analyze'))
    actions = {'prepare': prepare, 'run': run, 'analyze': analyze}
    actions[parser.parse_args().action]()
