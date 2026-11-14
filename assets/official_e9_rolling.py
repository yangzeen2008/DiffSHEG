"""Prepare and run a two-model, source-paired BEAT validation comparison."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

from assets import development_sampling_quality_v1 as quality

CACHE = ROOT / 'data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4'
MOTION = CACHE / 'val/bvh_rot_cache_len34_stride10'
HUBERT = CACHE / 'val/aud_feat_cache/hubert_large_ls960_ft'
SOURCE_MAP = ROOT / 'paper-workbench/records/2026-09-25-val-source-index-map.json'
ARCHIVE = ROOT / 'bvh_output/official_diffsheg'
BASELINE = ARCHIVE / 'baseline_v1'
E149 = ARCHIVE / 'shared_speaker_replication_v1'
UPSTREAM = ROOT / 'archives/downloads/official_diffsheg'
OFFICIAL = UPSTREAM / 'fgd_best.tar'
E9 = ROOT / 'checkpoints/beat/beat_FM_aa_principal_v5_full_lr_control_v1/model/ckpt_e009.tar'
CONFIG = ROOT / 'bvh_output/root_motion_validation/principal_v5_temporalA/hand_field_preservation_remote_v1/config.json'
OUT = ARCHIVE / 'official_e9_rolling_val_v2'
SEEDS = (144123, 244123)
FRAMES = 180
SOURCE_START = 100
WINDOWS = 16
SPEAKERS = (1, 3)
RESERVED = (250, 1267, 2260, 3250)
PREVIOUS = tuple(range(0, 4600, 500))
WALL_SECONDS = {'official': 240, 'e9': 900, 'score': 90}
GPU_MIB = 4096


def require(condition, description):
    if not condition:
        raise ValueError(description)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def bindings(paths):
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}


def check_bindings(expected):
    for name, digest in expected.items():
        require(sha(ROOT / name) == digest, f'Changed input: {name}')


def select_sources(sidecar):
    shared = [row for row in sidecar['clips'] if row['speaker_id'] in SPEAKERS]
    chosen, exclusions = [], {}
    for row in shared:
        blocked = [i for i in (*RESERVED, *PREVIOUS)
                   if i < row['end_index_exclusive'] and i + 20 > row['first_index']]
        if blocked:
            exclusions[row['clip']] = blocked
    for speaker in SPEAKERS:
        eligible = [row for row in shared if row['speaker_id'] == speaker
                    and row['clip'] not in exclusions and row['window_count'] >= 26]
        eligible.sort(key=lambda row: hashlib.sha256(
            f"official-e9-rolling-v1|{row['clip']}".encode()).digest())
        require(len(eligible) >= 2, 'Need two eligible recordings per shared identity')
        for row in eligible[:2]:
            first = row['first_index'] + SOURCE_START // 10
            chosen.append({**row, 'evaluation_frames': [SOURCE_START, SOURCE_START + FRAMES],
                           'cache_rows': list(range(first, first + WINDOWS))})
    return chosen, exclusions


def load_stats(directory, floor=None):
    fields = (('aa_mean', 'axis_angle_mean.npy', 141), ('aa_std', 'axis_angle_std.npy', 141),
              ('face_mean', 'facial52/json_mean.npy', 51), ('face_std', 'facial52/json_std.npy', 51))
    stats, files = {}, []
    for key, name, size in fields:
        path = directory / name
        value = np.load(path, allow_pickle=False)
        require(value.shape == (size,) and np.isfinite(value).all(), f'Invalid stats: {name}')
        stats[key] = value
        files.append(path)
    if floor is not None:
        stats['aa_std'] = np.maximum(stats['aa_std'], floor)
    require(all(np.all(stats[key] > 0) for key in ('aa_std', 'face_std')), 'Non-positive scale')
    return stats, files


def raw_reference(row, source, channels):
    import soundfile as sf
    from scipy.spatial.transform import Rotation
    from assets.sync_v1_bvh_export import read_full_bvh

    bvh = ROOT / source['motion_path']
    face_file, wav = bvh.with_suffix('.json'), bvh.with_suffix('.wav')
    _, pose, fps = read_full_bvh(bvh)
    frames = SOURCE_START + np.arange(FRAMES + 4)
    angles = pose[np.rint(frames * fps / 15).astype(int)][:, channels]
    rotations = Rotation.from_euler('XYZ', angles.reshape(-1, 3), degrees=True)
    face = read(face_file)
    require(tuple(face['names']) == quality.FACE_NAMES, f"Face order: {row['clip']}")
    timestamps = np.asarray([f['time'] for f in face['frames']])
    weights = np.asarray([f['weights'] for f in face['frames']])
    require(np.all(np.diff(timestamps) > 0) and frames[-1] / 15 <= timestamps[-1], 'Invalid face timeline')
    coefficients = np.stack([np.interp(frames / 15, timestamps, x) for x in weights.T], axis=-1)
    wave, rate = sf.read(wav, dtype='float32')
    require(rate == 16000 and wave.ndim == 1, 'Expected 16 kHz mono source audio')
    return rotations, coefficients, wave, [bvh, face_file, wav]


def prepare(directory):
    import pickle
    import lmdb
    from scipy.spatial.transform import Rotation
    from datasets.beat_bvh_layout import CANONICAL_SPINE_NECK_141_CHANNELS, CANONICAL_SPINE_NECK_141_JOINTS
    from utils.audio_conditioning import resize_hubert_tokens
    from utils.rotation_contract import validate_axis_angle_stats

    sidecar = read(SOURCE_MAP)
    motion = read(MOTION / 'motion_manifest.json')
    temporal_path = CACHE / 'val/temporal_alignment_manifest.json'
    temporal = read(temporal_path)
    hubert = read(HUBERT / 'manifest.json')
    require(motion['cache_id'] == sidecar['cache_id'] == hubert['source_motion_cache_id'], 'Cache identity')
    require(sha(MOTION / 'motion_manifest.json') == sidecar['input_sha256']['motion_manifest']
            and sha(temporal_path) == sidecar['input_sha256']['temporal_manifest'], 'Source-map manifest drift')
    require((motion['sample_count'], motion['pose_length'], motion['stride'], motion['target_pose_fps'],
             hubert['sample_count']) == (4609, 34, 10, 15, 4609), 'Cache dimensions')
    audit_path = ARCHIVE / 'paired_diagnostic_v1/speaker_audit.json'
    audit = read(audit_path)
    old = read(E149 / 'protocol.json')
    official_release = read(BASELINE / 'preparation_manifest.json')
    official_sources = {UPSTREAM / 'source' / p: digest for p, digest in official_release['source_files'].items()}
    official_stats = {UPSTREAM / 'stats' / p: digest for p, digest in official_release['stats_files'].items()}
    for path, digest in {**official_sources, **official_stats}.items():
        require(sha(path) == digest, f'Official release identity: {path.name}')
    require(audit['status'] == 'PASS' and audit['shared_ids'] == [2, 4]
            and sha(OFFICIAL) == audit['evidence']['official']['checkpoint_sha256'] == old['official_checkpoint_sha256']
            and sha(E9) == audit['evidence']['e9']['checkpoint_sha256'] == old['checkpoint_sha256']['e9']
            and sha(CONFIG) == old['config_sha256'], 'Checkpoint/config and speaker coverage')
    cfg = read(CONFIG)
    require(validate_axis_angle_stats(CACHE / 'train') == cfg['axis_angle_stats_id'] == motion['axis_angle_stats_id'], 'E9 stats identity')
    require((cfg['fm_solver'], cfg['fm_sample_steps'], cfg['fm_prefix_frames'], cfg['fm_future_lookahead_frames'],
             cfg['fm_transition_blend'], cfg['fm_rotation_speed_limit_deg'], cfg['fm_rotation_smoothing_strength'])
            == ('rk4', 50, 20, 4, 0, 0, 0), 'E9 sampler contract')
    tree = ast.parse((UPSTREAM / 'source/datasets/data_tools.py').read_text(encoding='utf-8'))
    layout = ast.literal_eval(next(node.value for node in tree.body if isinstance(node, ast.Assign)
                                  and any(isinstance(t, ast.Name) and t.id == 'joints_list' for t in node.targets)))
    channels = [i for name, width in layout['spine_neck_141'].items()
                for i in range(layout['beat_joints'][name][1] - width, layout['beat_joints'][name][1])]
    require(channels == list(CANONICAL_SPINE_NECK_141_CHANNELS)
            and list(layout['spine_neck_141']) == list(CANONICAL_SPINE_NECK_141_JOINTS)
            and read(ARCHIVE / 'paired_diagnostic_v1/channel_identity.json')['face_names'] == list(quality.FACE_NAMES), 'Joint/face channel order')
    e9_stats, stats_files = load_stats(CACHE / 'train', floor=.01)
    release_stats, release_files = load_stats(UPSTREAM / 'stats/data/BEAT/beat_cache/beat_4english_15_141/train')
    clips, excluded = select_sources(sidecar)
    temporal_rows = {row['clip']: row for row in temporal['clips']}
    inputs = {'mel': [], 'hubert': [], 'speaker': []}
    targets = {'aa': [], 'face': [], **{f'{m}_{k}': v for m, s in (('official', release_stats), ('e9', e9_stats)) for k, v in s.items()}}
    sources, condition_files = [], []
    env = lmdb.open(str(MOTION), readonly=True, lock=False, readahead=False)
    try:
        with env.begin(write=False) as txn:
            require(txn.stat()['entries'] == 4609, 'LMDB sample count')
            for row in clips:
                rotations, face, wave, paths = raw_reference(row, temporal_rows[row['clip']]['source'], channels)
                mel_bank, hubert_bank, row_hashes = [], [], []
                max_pose, max_face = 0., 0.
                for wi, index in enumerate(row['cache_rows']):
                    payload = txn.get(f'{index:05d}'.encode('ascii'))
                    _, aa, audio, mel, facial, _, _, _, speaker = pickle.loads(payload)
                    row_hashes.append(hashlib.sha256(payload).hexdigest())
                    require(int(np.asarray(speaker).item()) == row['speaker_id'] and mel.shape == (34, 128), f'Condition row {index}')
                    start = wi * 10
                    offset = (SOURCE_START + start) * 16000 // 15
                    np.testing.assert_allclose(audio, wave[offset:offset + 36266], rtol=0, atol=1e-7)
                    aa = aa * e9_stats['aa_std'] + e9_stats['aa_mean']
                    physical = Rotation.from_rotvec(aa.reshape(-1, 3))
                    max_pose = max(max_pose, float(np.rad2deg((rotations[start * 47:(start + 34) * 47].inv() * physical).magnitude().max())))
                    max_face = max(max_face, float(np.max(np.abs(facial * e9_stats['face_std'] + e9_stats['face_mean'] - face[start:start + 34]))))
                    feature = HUBERT / f'{index:05d}.npy'
                    condition_files.append(feature)
                    mel_bank.append(mel)
                    hubert_bank.append(resize_hubert_tokens(np.load(feature, allow_pickle=False), 34).numpy())
                require(max_pose < .001 and max_face < 1e-6, f"Source frame verification: {row['clip']}")
                inputs['mel'].append(mel_bank)
                inputs['hubert'].append(hubert_bank)
                inputs['speaker'].append(row['speaker_id'])
                targets['aa'].append(rotations.as_rotvec().reshape(FRAMES + 4, 141)[:FRAMES])
                targets['face'].append(face[:FRAMES])
                sources.append({**row, 'source_files': bindings(paths), 'lmdb_row_sha256': row_hashes,
                                'max_rotation_error_deg': max_pose, 'max_face_error': max_face,
                                'raw_audio_all_windows_match': True})
    finally:
        env.close()
    arrays = {key: np.asarray(value, dtype=np.int64 if key == 'speaker' else np.float32) for key, value in inputs.items()}
    require(arrays['mel'].shape == (4, WINDOWS, 34, 128) and arrays['hubert'].shape == (4, WINDOWS, 34, 1024)
            and all(np.isfinite(value).all() for value in arrays.values()), 'Condition shapes and finiteness')
    source_paths = [ROOT / name for name in old['production_source_hashes']]
    source_paths.extend(ROOT / 'assets' / name for name in ('run_official_diffsheg_baseline.py',
                        'run_e9_solver_comparison.py', 'development_sampling_quality_v1.py', 'sync_v1_bvh_export.py'))
    source_paths.extend((Path(__file__).resolve(), ROOT / 'utils/audio_conditioning.py'))
    local_sources = bindings(source_paths)
    directory.mkdir(exist_ok=False)
    np.savez_compressed(directory / 'conditions.npz', **arrays)
    np.savez_compressed(directory / 'score_reference.npz', **targets)
    protocol = {
        'status': 'PREPARED_NO_MODEL_EXECUTION', 'cache': motion['cache_id'], 'sources': sources,
        'selection': {'salt': 'official-e9-rolling-v1', 'speaker_ids_zero_based': SPEAKERS,
                      'per_speaker': 2, 'excluded_sources_with_window_starts': excluded,
                      'reserved_starts': RESERVED, 'previous_screen_starts': PREVIOUS},
        'seeds': SEEDS, 'frame_rate': 15, 'scored_frames_per_clip': FRAMES,
        'samplers': {'official': 'FOPPAS DDIM25, jump3, n_sample2, native blending, 30-frame step',
                     'e9': 'RK4/50, 20 own history + 10 committed + 4 lookahead'},
        'metric_support': {'full': [0, 180], 'cold': [0, 30], 'continuation': [30, 180],
                           'common_seams': list(range(30, 180, 10)), 'amplitude_block_frames': 30},
        'window_seed': 'seed base + zero-based 10-frame grid index within chain',
        'per_seed_windows': {'official': 6, 'e9': 16}, 'batch_size': 4,
        'wall_seconds': WALL_SECONDS, 'allocated_cuda_limit_mib': GPU_MIB,
        'official_options_sha256': sha(BASELINE / 'protocol.json'), 'official_release_manifest_sha256': sha(BASELINE / 'preparation_manifest.json'),
        'official_checkpoint_sha256': old['official_checkpoint_sha256'], 'e9_checkpoint_sha256': old['checkpoint_sha256']['e9'],
        'e9_encoder_sha256': old['model_sha256']['e9'], 'e9_config_sha256': old['config_sha256'],
        'source_hashes': local_sources,
        'e149_source_drift': [p for p, digest in old['production_source_hashes'].items() if local_sources[p] != digest],
        'metadata_and_stats_sha256': bindings([SOURCE_MAP, audit_path, E149 / 'protocol.json',
            ARCHIVE / 'paired_diagnostic_v1/channel_identity.json', MOTION / 'motion_manifest.json',
            temporal_path, HUBERT / 'manifest.json', CACHE / 'train/axis_angle_stats_manifest.json',
            *stats_files, *release_files]),
        'selected_hubert_sha256': bindings(condition_files),
        'conditions_sha256': sha(directory / 'conditions.npz'), 'reference_sha256': sha(directory / 'score_reference.npz'),
        'scope': 'Fixed descriptive released-model comparison on the selected validation recordings; official training clip membership unknown.',
        'training_updates': 0, 'model_calls_during_prepare': 0,
    }
    write(directory / 'protocol.json', protocol)
    print(json.dumps({'status': protocol['status'], 'sources': [s['clip'] for s in sources],
                      'protocol_sha256': sha(directory / 'protocol.json')}, ensure_ascii=False))


def join_windows(windows, arm):
    count, width = (6, 34) if arm == 'official' else (16, 34)
    require(windows.shape[-3:] == (count, width, 192), 'Sampler window shape')
    if arm == 'official':
        return windows[..., :30, :].reshape(*windows.shape[:-3], FRAMES, 192)
    np.testing.assert_array_equal(windows[..., 1:, :20, :], windows[..., :-1, 10:30, :])
    later = windows[..., 1:, 20:30, :].reshape(*windows.shape[:-3], 150, 192)
    return np.concatenate((windows[..., 0, :30, :], later), axis=-2)


def official_sampler(torch, device, protocol):
    from assets import run_official_diffsheg_baseline as official

    release_path = BASELINE / 'preparation_manifest.json'
    require(sha(release_path) == protocol['official_release_manifest_sha256']
            and sha(BASELINE / 'protocol.json') == protocol['official_options_sha256']
            and sha(OFFICIAL) == protocol['official_checkpoint_sha256'], 'Official runtime identity')
    for name, digest in read(release_path)['source_files'].items():
        require(sha(UPSTREAM / 'source' / name) == digest, f'Official runtime source: {name}')
    opt = SimpleNamespace(**read(BASELINE / 'protocol.json')['options'])
    opt.device = device
    require((opt.n_poses, opt.overlap_len, opt.timestep_respacing, opt.jump_length, opt.jump_n_sample,
             opt.fix_very_first, opt.same_overlap_noisy) == (34, 4, 'ddim25', 3, 2, False, False), 'Official sampler options')
    model = official.UniDiffuser(opt=opt, input_feats=192, audio_dim=128, aud_latent_dim=opt.audio_latent_dim,
        style_dim=30, num_frames=34, num_layers=opt.num_layers, latent_dim=opt.latent_dim,
        no_clip=opt.no_clip, no_eff=opt.no_eff, pe_type=opt.PE)
    state = torch.load(str(OFFICIAL), map_location='cpu', weights_only=True, mmap=True)['encoder']
    unused = {f'encoder_aud.feat_proj.{i}.{key}' for i in (0, 1, 3) for key in ('weight', 'bias')}
    require(set(state) - set(model.state_dict()) == unused, 'Official encoder release keys')
    model.load_state_dict({k: v for k, v in state.items() if k not in unused}, strict=True)
    model.to(device).eval().requires_grad_(False)
    diffusion = official.SpacedDiffusion(use_timesteps=official.space_timesteps(1000, 'ddim25'), opt=opt,
        betas=official.get_named_beta_schedule('linear', 1000), model_mean_type=official.ModelMeanType.EPSILON,
        model_var_type=official.ModelVarType.FIXED_SMALL, loss_type=official.LossType.MSE, rescale_timesteps=False)
    runner = SimpleNamespace(opt=opt, device=device, encoder=model, diffusion_ddim_val=diffusion)
    generate = official.upstream_functions()['generate_batch']
    def sample(mel, hubert, person, condition):
        return generate(runner, mel, person, 192, {'pretrain_aud_feat': hubert}, condition)
    return model, sample


def e9_sampler(torch, device, protocol):
    from assets.run_e9_solver_comparison import nested_tensor_hash
    from models.flow_matching import FlowMatching
    from models.transformer import UniDiffuser

    require(sha(E9) == protocol['e9_checkpoint_sha256'] and sha(CONFIG) == protocol['e9_config_sha256'], 'E9 runtime identity')
    opt = SimpleNamespace(**read(CONFIG))
    opt.device, opt.mode, opt.is_train = device, 'test', False
    opt.mean_pose_path = str(CACHE / 'train')
    model = UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
        aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim, num_frames=opt.n_poses,
        num_layers=opt.num_layers, latent_dim=opt.latent_dim, no_clip=opt.no_clip, no_eff=opt.no_eff, pe_type=opt.PE)
    state = torch.load(str(E9), map_location='cpu', weights_only=True, mmap=True)
    model.load_state_dict(state['encoder'], strict=True)
    require(nested_tensor_hash(model.state_dict(), torch) == protocol['e9_encoder_sha256'], 'E9 encoder hash')
    del state
    model.to(device).eval().requires_grad_(False)
    diffusion = FlowMatching(opt)
    def sample(mel, hubert, person, condition):
        return diffusion.sample_with_inpaint(model, (len(mel), 34, 192), model_kwargs={
            'audio_emb': mel, 'length': torch.full((len(mel),), 34, dtype=torch.long, device=device),
            'person_id': person, 'add_cond': {'pretrain_aud_feat': hubert}, 'y': condition, 'pe_type': opt.PE},
            inpaint_dict=condition, progress=False, device=device)
    return model, sample


def worker(directory, arm, expected_protocol):
    import torch
    from assets.run_e9_solver_comparison import nested_tensor_hash

    path = directory / 'protocol.json'
    require(sha(path) == expected_protocol, 'Protocol changed')
    protocol = read(path)
    check_bindings(protocol['source_hashes'])
    check_bindings(protocol['metadata_and_stats_sha256'])
    require(sha(directory / 'conditions.npz') == protocol['conditions_sha256'], 'Condition bank changed')
    with np.load(directory / 'conditions.npz', allow_pickle=False) as bank:
        mel, hubert, speakers = [torch.from_numpy(bank[key]) for key in ('mel', 'hubert', 'speaker')]
    device = torch.device('cuda:0')
    require(torch.cuda.mem_get_info()[0] >= 6 * 2**30, 'Need 6 GiB of free CUDA memory')
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(GPU_MIB * 2**20 / torch.cuda.get_device_properties(device).total_memory)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_grad_enabled(False)
    torch.cuda.reset_peak_memory_stats()
    model, sampler = (official_sampler if arm == 'official' else e9_sampler)(torch, device, protocol)
    state_hash = nested_tensor_hash(model.state_dict(), torch)
    person = torch.nn.functional.one_hot(speakers.to(device), 30).float()
    mel, hubert = mel.to(device), hubert.to(device)
    observed, times = [], []
    chain_windows = range(0, WINDOWS, 3 if arm == 'official' else 1)
    nfe = 0
    def count_forward(_model, _args):
        nonlocal nfe
        nfe += 1
    def sample(wi, seed, previous):
        torch.manual_seed(seed + wi)
        torch.cuda.manual_seed_all(seed + wi)
        known = torch.zeros(len(mel), 34, 192, device=device)
        mask = torch.zeros_like(known, dtype=torch.bool)
        if previous is not None:
            history = previous[:, -4:] if arm == 'official' else previous[:, 10:30]
            known[:, :history.shape[1]] = history
            mask[:, :history.shape[1]] = True
        before = nfe
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.no_grad():
            pred = sampler(mel[:, wi], hubert[:, wi], person, {'gt': known, 'outpainting_mask': mask})
        torch.cuda.synchronize()
        times.append(time.perf_counter() - started)
        require(pred.shape == known.shape and pred.dtype == torch.float32 and torch.isfinite(pred).all().item(), 'Invalid prediction')
        calls = 200 if arm == 'e9' else (25 if wi == 0 else 27)
        require(nfe - before == calls, f'Unexpected {arm} NFE at start {wi * 10}')
        require(torch.cuda.max_memory_allocated() <= GPU_MIB * 2**20, 'CUDA allocation cap')
        return pred

    handle = model.register_forward_pre_hook(count_forward)
    try:
        for seed in SEEDS:
            chain, previous = [], None
            for wi in chain_windows:
                previous = sample(wi, seed, previous)
                chain.append(previous.cpu().numpy())
            observed.append(np.stack(chain, axis=1))
        replay = sample(0, SEEDS[0], None).cpu().numpy()
        np.testing.assert_array_equal(replay, observed[0][:, 0])
    finally:
        handle.remove()
    windows = np.stack(observed)
    join_windows(windows, arm)
    require(nested_tensor_hash(model.state_dict(), torch) == state_hash, 'Encoder state changed')
    np.save(directory / f'{arm}_windows.npy', windows, allow_pickle=False)
    require(sha(OFFICIAL if arm == 'official' else E9) == protocol[f'{arm}_checkpoint_sha256'], 'Checkpoint changed')
    write(directory / f'{arm}_report.json', {'protocol_sha256': expected_protocol, 'root_calls_including_replay': nfe,
        'same_device_cold_replay_equal': True, 'output_sha256': sha(directory / f'{arm}_windows.npy'),
        'cuda_device': torch.cuda.get_device_name(device), 'torch': str(torch.__version__), 'cuda': torch.version.cuda,
        'seed_major_batch_window_seconds': times[:-1], 'cold_replay_seconds': times[-1],
        'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20, 'encoder_sha256': state_hash,
        'training_updates': 0})


def score(directory, expected_protocol):
    require(sha(directory / 'protocol.json') == expected_protocol, 'Scoring protocol changed')
    protocol = read(directory / 'protocol.json')
    check_bindings(protocol['source_hashes'])
    require(sha(directory / 'score_reference.npz') == protocol['reference_sha256'], 'Scoring reference changed')
    arms, receipt = {}, {}
    with np.load(directory / 'score_reference.npz', allow_pickle=False) as target:
        gt = target['aa'].reshape(4, FRAMES, 47, 3)
        face_gt = target['face']
        for arm in ('official', 'e9'):
            path = directory / f'{arm}_windows.npy'
            receipt[arm] = read(directory / f'{arm}_report.json')
            require(receipt[arm]['protocol_sha256'] == expected_protocol
                    and receipt[arm]['output_sha256'] == sha(path), f'Output identity: {arm}')
            joined = join_windows(np.load(path, allow_pickle=False), arm).astype(np.float64)
            aa = joined[..., :141] * target[f'{arm}_aa_std'] + target[f'{arm}_aa_mean']
            face = joined[..., 141:] * target[f'{arm}_face_std'] + target[f'{arm}_face_mean']
            arms[arm] = score_physical(aa.reshape(2, 4, FRAMES, 47, 3), face, gt, face_gt, protocol['sources'])
    paired = []
    for official, e9 in zip(arms['official']['per_source'], arms['e9']['per_source']):
        require(official['clip'] == e9['clip'], 'Source pairing')
        paired.append({'clip': e9['clip'], 'speaker_id': e9['speaker_id'],
                       'official_minus_e9_full': paired_differences(official['pooled_seeds']['full'], e9['pooled_seeds']['full'])})
    write(directory / 'metrics.json', {'status': 'COMPARISON_COMPLETE', 'protocol_sha256': expected_protocol,
        'models': arms, 'receipts': receipt, 'paired_sources': paired, 'scope': protocol['scope']})


def paired_differences(official, e9):
    paths = {
        'rotation_pck': ('statistics', 'pose', 'all', 'pck_strict'),
        'arm_pose_rms_deg': ('statistics', 'pose', 'arm', 'pose_rms_deg'),
        'arm_interior_jerk_matched_error_deg_s3': ('dynamics', 'pose', 'arm', 'interior_jerk', 'matched_error_rms'),
        'arm_seam_jerk_matched_error_deg_s3': ('dynamics', 'pose', 'arm', 'seam_jerk', 'matched_error_rms'),
        'arm_amplitude_rms_deviation_deg': ('dynamics', 'pose', 'arm', 'amplitude', 'absolute_rms_deviation_from_gt'),
        'mouth_jaw_rmse': ('statistics', 'face', 'mouth_jaw', 'rmse'),
    }
    result = {}
    for name, path in paths.items():
        a, b = official, e9
        for key in path:
            a, b = a[key], b[key]
        result[name] = a - b
    return result


def score_physical(aa, face, gt, face_gt, sources):
    from scipy.spatial.transform import Rotation

    per_source = []
    pooled = {stage: [] for stage in quality.STAGES}
    for ci, source in enumerate(sources):
        rows = {stage: [] for stage in quality.STAGES}
        cases = []
        for si, seed in enumerate(SEEDS):
            stages = {}
            for stage, (start, end) in quality.STAGES.items():
                samples = quality.sequence_samples(aa[si, ci], face[si, ci], gt[ci], face_gt[ci], start, end)
                reference = Rotation.from_rotvec(gt[ci, start:end].reshape(-1, 3))
                prediction = Rotation.from_rotvec(aa[si, ci, start:end].reshape(-1, 3))
                np.testing.assert_allclose(samples['angles'].reshape(-1), (reference.inv() * prediction).magnitude(), atol=1e-9)
                rows[stage].append(samples)
                pooled[stage].append(samples)
                stats, dynamics = quality.summarize_samples([samples])
                stages[stage] = {'statistics': stats, 'dynamics': dynamics}
            cases.append({'seed': seed, 'stages': stages})
        per_source.append({'clip': source['clip'], 'speaker_id': source['speaker_id'], 'per_seed': cases,
                           'pooled_seeds': summarize(rows), 'two_seed_distance': quality._response(aa[:, ci], face[:, ci], 0, FRAMES)})
    return {'per_source': per_source, 'pooled_equal_frame_support': summarize(pooled)}


def summarize(rows):
    result = {}
    for stage, values in rows.items():
        stats, dynamics = quality.summarize_samples(values)
        result[stage] = {'statistics': stats, 'dynamics': dynamics}
    return result


def execute(directory, run):
    protocol_hash = sha(directory / 'protocol.json')
    run.mkdir(exist_ok=False)
    # A separate run directory keeps the preparation artifacts immutable.
    import shutil
    for name in ('protocol.json', 'conditions.npz', 'score_reference.npz'):
        shutil.copyfile(directory / name, run / name)
    start = time.monotonic()
    for phase in ('official', 'e9', 'score'):
        mode = 'score' if phase == 'score' else 'worker'
        args = [sys.executable, str(Path(__file__).resolve()), mode, '--directory', str(run), '--protocol-sha', protocol_hash]
        if mode == 'worker':
            args.extend(('--arm', phase))
        with (run / f'{phase}.log').open('x', encoding='utf-8') as log:
            subprocess.run(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=WALL_SECONDS[phase], check=True)
    write(run / 'completion.json', {'status': 'COMPLETE', 'wall_seconds': time.monotonic() - start,
                                    'protocol_sha256': protocol_hash, 'metrics_sha256': sha(run / 'metrics.json')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'run', 'worker', 'score'))
    parser.add_argument('--directory', type=Path, default=OUT)
    parser.add_argument('--run-directory', type=Path)
    parser.add_argument('--arm', choices=('official', 'e9'))
    parser.add_argument('--protocol-sha')
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.phase == 'prepare':
        prepare(directory)
    elif args.phase == 'run':
        if args.run_directory is None:
            parser.error('run requires a fresh --run-directory')
        execute(directory, args.run_directory.resolve())
    elif args.protocol_sha is None or (args.phase == 'worker' and args.arm is None):
        parser.error('child phase requires the protocol hash and, for inference, an arm')
    elif args.phase == 'worker':
        worker(directory, args.arm, args.protocol_sha)
    else:
        score(directory, args.protocol_sha)


if __name__ == '__main__':
    main()
