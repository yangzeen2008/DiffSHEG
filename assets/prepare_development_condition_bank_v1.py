"""E175: bounded CPU preparation of four fixed training-source condition banks.

Default validates frozen metadata only. --worker is only for an owned supervisor.
No checkpoint, learned encoder, motion model, inference, or optimizer is loaded.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT_REL = 'bvh_output/root_motion_validation/development_condition_bank_cpu_v1'
LOG_REL = 'logs/e175_development_condition_bank_20261011'
TRAIN = 'data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train'
OFFICIAL = 'archives/downloads/official_diffsheg/stats/data/BEAT/beat_cache/beat_4english_15_141/train'
REGISTRY = 'bvh_output/root_motion_validation/development_source_registry_cpu_v1/development_source_registry.json'
PLAN = 'logs/e174_development_source_registry_20261011/prospective_sampling_study_v3.json'
FIXED = [('1_wayne_0_114_114', 0, 1191, 81), ('2_scott_0_104_104', 1, 9304, 87),
         ('3_solomon_0_81_81', 2, 27221, 99), ('4_lawrence_0_87_87', 3, 38333, 135)]
CONFIG = 'bvh_output/root_motion_validation/principal_v5_temporalA/hand_field_preservation_remote_v1/config.json'
REQUIRED_SOURCES = [
    'assets/prepare_development_condition_bank_v1.py', 'assets/development_condition_bank_v1.py',
    'assets/development_condition_bank_supervisor_v1.py',
    'tests/regression/development_condition_bank_v1_checks.py',
    'tests/regression/development_condition_bank_supervisor_v1_checks.py',
    'datasets/beat.py', 'datasets/beat_bvh_layout.py', 'utils/audio_conditioning.py',
    'utils/deployment_contract.py', 'utils/rollout_process_supervisor.py', 'preprocess_beat.py',
]
WALL, RSS, EXPORT = 60, 1 << 30, 32 << 20


def require(value, message):
    if not value:
        raise ValueError(message)


def local(relative):
    require(isinstance(relative, str) and relative and not Path(relative).is_absolute(), 'relative path required')
    path = (ROOT / relative).resolve()
    require(ROOT == path or ROOT in path.parents, 'path escapes workspace')
    return path


def read(path, cap=8 << 20):
    require(path.stat().st_size <= cap, 'JSON size budget: ' + str(path))
    return json.loads(path.read_text(encoding='utf-8'))


def binding(path, check=lambda: None):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
            check()
    return dict(path=path.relative_to(ROOT).as_posix(), bytes=path.stat().st_size, sha256=digest.hexdigest())


def verify(item, check=lambda: None):
    require(type(item) is dict and set(item) == {'path', 'bytes', 'sha256'} and
            type(item['path']) is str and type(item['bytes']) is int and item['bytes'] > 0 and
            type(item['sha256']) is str and len(item['sha256']) == 64 and
            all(c in '0123456789abcdef' for c in item['sha256']), 'exact positive file binding triple')
    require(binding(local(item['path']), check) == item, 'frozen input drift: ' + item['path'])


def metadata(protocol_path, check=lambda: None):
    p = read(protocol_path)
    require(p['schema'] == 'e175_development_condition_bank_v1' and p['experiment'] == 'E-175', 'protocol schema')
    require(p['model_calls'] == p['cuda_calls'] == p['optimizer_updates'] == 0, 'CPU-only scope')
    require(all(type(p[k]) is int for k in ['model_calls', 'cuda_calls', 'optimizer_updates', 'automatic_retries']),
            'integer CPU-only counters')
    require(p['training_authorized'] is False and p['sealed_holdout_read'] is False and
            p['gpu_execution_ready'] is False and p['automatic_retries'] == 0, 'scope not admitted')
    require(p['caps'] == dict(wall_seconds=WALL, rss_bytes=RSS, encoded_export_bytes=EXPORT), 'fixed caps')
    require(all(type(v) is int for v in p['caps'].values()), 'integer resource caps')
    require(p['output'] == OUT_REL, 'fixed output')
    required_inputs = {REGISTRY, PLAN, CONFIG,
        'logs/e174_development_source_registry_20261011/development_registry_final_receipt_v1.json',
        TRAIN + '/temporal_alignment_manifest.json', TRAIN + '/axis_angle_stats_manifest.json',
        TRAIN + '/bvh_rot_cache_len34_stride10/motion_manifest.json',
        TRAIN + '/aud_feat_cache/hubert_large_ls960_ft/manifest.json'}
    for base in (TRAIN, OFFICIAL):
        required_inputs.update(base + '/' + name for name in
            ('axis_angle_mean.npy', 'axis_angle_std.npy', 'facial52/json_mean.npy', 'facial52/json_std.npy'))
    raw_sources = {}
    for clip, _, start, _ in FIXED:
        raw_base = 'data/BEAT/raw/beat_english_v0.2.1/beat_english_v0.2.1/' + clip.split('_')[0] + '/' + clip
        raw_sources[clip] = {key: raw_base + extension for key, extension in
                            [('bvh', '.bvh'), ('face', '.json'), ('wave', '.wav')]}
        required_inputs.update(raw_sources[clip].values())
        required_inputs.update(TRAIN + f'/aud_feat_cache/hubert_large_ls960_ft/{index:05d}.npy'
                               for index in range(start + 10, start + 26))
    require(set(p['input_bindings']) == required_inputs and p['raw_sources'] == raw_sources,
            'exact admitted train input paths')
    require(all(key == item['path'] for key, item in p['input_bindings'].items()), 'input key/path identity')
    require(len(p['source_bindings']) == len(REQUIRED_SOURCES) and
            {r['path'] for r in p['source_bindings']} == set(REQUIRED_SOURCES), 'exact source-bound reader set')
    require(p['config'] == p['input_bindings'][CONFIG], 'config binding join')
    for item in list(p['input_bindings'].values()) + p['source_bindings']:
        verify(item, check)
    require(p['registry'] == p['input_bindings'][REGISTRY] and p['plan'] == p['input_bindings'][PLAN], 'registry joins')
    registry, plan = read(local(REGISTRY)), read(local(PLAN))
    rows = registry['revised_metadata_nomination']['nominated']
    require(len(rows) == 4 and plan['metadata_nominated_clips'] == [c[0] for c in FIXED], 'nominations changed')
    require(p['clips'] == [{**r, 'source_start_frame15': 100, 'common_frames': 180} for r in rows], 'nomination exact join')
    for row, (clip, speaker, start, count) in zip(rows, FIXED):
        require((row['clip'], row['speaker'], row['start'], row['count']) == (clip, speaker, start, count), 'fixed source')
        require(row['window_indices'] == list(range(start + 10, start + 26)), 'fixed indices')
        require(row['support']['visible_frame_intervals15'] == [[100, 284]] and
                row['support']['committed_frame_intervals15'] == [[100, 280]], 'fixed frame support')
    cfg = read(local(p['config']['path']))
    for key, value in dict(axis_angle=True, rot_6d=False, audio_norm=False, facial_norm=True,
                           n_poses=34, stride=10, dim_pose=141, net_dim_pose=192).items():
        actual = cfg.get(key, False if key == 'rot_6d' else None)
        require(type(actual) is type(value) and actual == value, 'configuration ' + key)
    require(cfg['axis_angle_stats_id'] == p['axis_angle_stats_id'] and
            cfg['motion_cache_ids']['train'] == p['motion_cache_id'], 'config cache identities')
    require(not cfg.get('usePredExpr', False) and cfg.get('addHubert') is True and
            cfg.get('expAddHubert') is False, 'train GT face and cached HuBERT path')
    require('torch' not in sys.modules and 'numpy' not in sys.modules and 'lmdb' not in sys.modules,
            'metadata validation decoded arrays/imported framework')
    return p


class RestrictedCacheUnpickler(pickle.Unpickler):
    """Only NumPy array constructors required by the local nine-array cache."""
    def find_class(self, module, name):
        allowed = {('numpy', 'ndarray'), ('numpy', 'dtype'),
                   ('numpy.core.multiarray', '_reconstruct'), ('numpy.core.numeric', '_frombuffer'),
                   ('numpy._core.multiarray', '_reconstruct'), ('numpy._core.numeric', '_frombuffer')}
        require((module, name) in allowed, 'unsupported cache pickle constructor: ' + module + '.' + name)
        return super().find_class(module, name)


def cache_row(payload, speaker, np):
    require(isinstance(payload, bytes) and 0 < len(payload) <= 2 << 20, 'selected entry byte budget')
    stream = io.BytesIO(payload)
    row = RestrictedCacheUnpickler(stream).load()
    require(stream.tell() == len(payload), 'no trailing cache pickle bytes')
    require(isinstance(row, (list, tuple)) and len(row) == 9, 'nine-array cache schema')
    for i, array in enumerate(row):
        require(isinstance(array, np.ndarray) and array.dtype.kind in 'fiu' and
                array.size <= 400000 and np.isfinite(array).all(), 'numeric finite cache field ' + str(i))
    for i, shape in {0: (34, 141), 1: (34, 141), 2: (36266,), 3: (34, 128), 4: (34, 51)}.items():
        require(row[i].shape == shape and row[i].dtype in (np.dtype('float32'), np.dtype('float64')),
                'cache field shape/dtype ' + str(i))
    require(row[8].shape == (1,) and row[8].dtype in (np.dtype('int32'), np.dtype('int64')) and
            int(row[8][0]) == speaker, 'source speaker')
    return row


def raw_bvh_gt(path, np, Rotation, channels, expected, check):
    """Read complete source text, parse only selected original motion rows."""
    indices = None
    selected = []
    count, declared, fps = 0, None, None
    in_motion = False
    with path.open(encoding='utf-8') as stream:
        for raw in stream:
            line = raw.strip()
            if line == 'MOTION':
                in_motion = True
                continue
            if not in_motion or not line:
                continue
            if line.startswith('Frames:'):
                declared = int(line.split(':', 1)[1]); continue
            if line.startswith('Frame Time:'):
                fps = 1 / float(line.split(':', 1)[1])
                rounded = round(fps)
                if rounded > 0 and abs(fps - rounded) / rounded < 1e-3:
                    fps = float(rounded)
                require(fps == expected['motion_fps'], 'raw BVH source rate')
                indices = np.rint(np.arange(100, 284, dtype=np.float64) / 15 * fps).astype(np.int64)
                require(len(set(indices.tolist())) == 184, 'unique source motion indices')
                continue
            require(indices is not None, 'BVH missing sampling header')
            if count in indices:
                values = np.fromstring(line, dtype=np.float64, sep=' ')
                require(values.shape == (228,) and np.isfinite(values).all(), 'raw canonical228 BVH row')
                selected.append(values[list(channels)])
            count += 1
            if count % 256 == 0:
                check()
    require(count == declared == expected['motion_frames'] and len(selected) == 184, 'raw BVH complete/support')
    values = np.asarray(selected, dtype=np.float64)
    rotation = Rotation.from_euler('XYZ', values.reshape(-1, 3), degrees=True).as_rotvec().reshape(184, 141)
    return rotation, dict(source_fps=fps, source_frames=count, selected_source_indices=indices.tolist(),
                          selection_rule='rint((100..283)/15 * snapped_source_fps)', canonical_channels=list(channels))


def raw_face_gt(path, np, names, check):
    payload = read(path)
    require(tuple(payload['names']) == tuple(names), 'raw facial channel order')
    frames = payload['frames']
    times = np.asarray([r['time'] for r in frames], dtype=np.float64)
    weights = np.asarray([r['weights'] for r in frames], dtype=np.float64)
    require(weights.shape == (len(times), 51) and np.isfinite(weights).all() and
            np.isfinite(times).all() and (np.diff(times) > 0).all(), 'raw facial values/timeline')
    target = np.arange(100, 284, dtype=np.float64) / 15
    require(target[0] >= times[0] and target[-1] <= times[-1], 'facial source covers all184 frames')
    gt = np.stack([np.interp(target, times, weights[:, k]) for k in range(51)], axis=-1)
    check()
    return gt, dict(source_frames=len(times), first_time=float(times[0]), last_time=float(times[-1]),
                    method='np.interp true source timestamps at aligned source frames100..283 /15')


def publish(path, payload, check):
    check()
    require(not path.exists() and not path.with_name(path.name + '.pending').exists(), 'exclusive output')
    pending = path.with_name(path.name + '.pending')
    with pending.open('xb') as stream:
        stream.write(payload); stream.flush(); os.fsync(stream.fileno())
    check()
    os.link(pending, path)
    pending.unlink()
    check()
    return binding(path, check)


def encode_json(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf-8')


def worker(protocol_path, output):
    require(output.resolve() == local(OUT_REL) and output.is_dir(), 'supervisor-owned output required')
    started = float(os.environ['DIFFSHEG_CPU_STARTED_MONOTONIC'])
    require(0 <= time.monotonic() - started < WALL, 'parent inclusive start required')
    import psutil
    me = psutil.Process()
    peaks = dict(rss_bytes=0)
    def check():
        require(time.monotonic() - started < WALL, 'inclusive CPU wall budget')
        rss = me.memory_info().rss
        peaks['rss_bytes'] = max(peaks['rss_bytes'], rss)
        require(rss <= RSS, 'cooperative CPU RSS budget')
    protocol_before = binding(protocol_path, check)
    protocol = metadata(protocol_path, check)
    verify(protocol_before, check)
    input_before = protocol['input_bindings']
    mdb = local(TRAIN + '/bvh_rot_cache_len34_stride10/data.mdb')
    mdb_before = dict(bytes=mdb.stat().st_size, mtime_ns=mdb.stat().st_mtime_ns)
    require(mdb_before == protocol['lmdb_file_stat'], 'LMDB file stat changed before selection')
    import numpy as np
    import lmdb
    import torch
    import soundfile as sf
    from scipy.spatial.transform import Rotation
    from utils.audio_conditioning import resize_hubert_tokens
    from datasets.beat_bvh_layout import CANONICAL_SPINE_NECK_141_CHANNELS
    from utils.deployment_contract import FACIAL_CHANNELS
    from assets.development_condition_bank_v1 import validate_bank
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    check()
    mm = read(local(TRAIN + '/bvh_rot_cache_len34_stride10/motion_manifest.json'))
    hm = read(local(TRAIN + '/aud_feat_cache/hubert_large_ls960_ft/manifest.json'))
    aa_manifest = read(local(TRAIN + '/axis_angle_stats_manifest.json'))
    require(mm['cache_id'] == hm['source_motion_cache_id'] == protocol['motion_cache_id'] and
            mm['temporal_manifest_id'] == protocol['temporal_manifest_id'] and mm['sample_count'] == 38468 and
            hm['sample_count'] == 38468 and mm['cache_version'] == 4 and hm['cache_version'] == 3,
            'motion/HuBERT cache identity')
    expected_aa = dict(axis_angle_convention='principal_quaternion_w_nonnegative_v1',
                       files={name: input_before[TRAIN + '/' + name]['sha256']
                              for name in ('axis_angle_mean.npy', 'axis_angle_std.npy')})
    require(aa_manifest == expected_aa and
            hashlib.sha256(json.dumps(expected_aa, sort_keys=True).encode()).hexdigest() == protocol['axis_angle_stats_id'],
            'rotation statistics identity')
    bank = {}
    for key, name in dict(aa_mean='axis_angle_mean.npy', aa_std='axis_angle_std.npy',
                          face_mean='facial52/json_mean.npy', face_std='facial52/json_std.npy').items():
        array = np.load(local(TRAIN + '/' + name), allow_pickle=False)
        require(array.dtype == np.float32, 'principal statistics dtype ' + key)
        bank[key] = np.maximum(array, np.float32(.01)) if key == 'aa_std' else array
        official = np.load(local(OFFICIAL + '/' + name), allow_pickle=False)
        require(official.dtype == np.float64, 'official statistics dtype ' + key)
        bank['official_' + key] = official
    prepared = {key: [] for key in ('audio', 'mel', 'hubert', 'speaker', 'target')}
    entries = []
    environment = lmdb.open(str(mdb.parent), readonly=True, lock=False, create=False, readahead=False, max_readers=1)
    try:
        with environment.begin(write=False) as transaction:
            require(transaction.stat()['entries'] == 38468, 'train cache entry count')
            txn_id = transaction.id()
            for ci, clip in enumerate(protocol['clips']):
                windows = {key: [] for key in prepared}
                for wi, index in enumerate(clip['window_indices']):
                    check()
                    payload = transaction.get(f'{index:05d}'.encode('ascii'))
                    row = cache_row(payload, clip['speaker'], np)
                    target = np.concatenate((row[1], row[4]), axis=-1).astype(np.float32)
                    feature_path = local(TRAIN + f'/aud_feat_cache/hubert_large_ls960_ft/{index:05d}.npy')
                    feature = np.load(feature_path, allow_pickle=False)
                    require(feature.dtype == np.float32 and feature.shape == (113, 1024) and np.isfinite(feature).all(),
                            'raw HuBERT113tokens shape/dtype/finite')
                    resized = resize_hubert_tokens(torch.from_numpy(feature), 34).numpy().copy()
                    for key, array in dict(audio=row[2].astype(np.float32), mel=row[3].astype(np.float32),
                                           hubert=resized, speaker=row[8].astype(np.int32), target=target).items():
                        windows[key].append(array)
                    entries.append(dict(clip=clip['clip'], source_index=ci, window_index=wi, cache_index=index,
                        aligned_source_frame15=100 + 10 * wi, row_bytes=len(payload),
                        row_sha256=hashlib.sha256(payload).hexdigest(),
                        row_fields=[dict(dtype=str(a.dtype), shape=list(a.shape)) for a in row],
                        raw_hubert=input_before[feature_path.relative_to(ROOT).as_posix()],
                        resized_hubert_float32_sha256=hashlib.sha256(resized.tobytes()).hexdigest()))
                for key in prepared:
                    prepared[key].append(np.stack(windows[key]))
    finally:
        environment.close()
    bank.update({key: np.stack(value) for key, value in prepared.items()})
    bank['target_joined'] = np.concatenate([bank['target'][:, 0]] +
                                            [bank['target'][:, wi, 24:34] for wi in range(1, 16)], axis=1)
    aa_gt, face_gt, sources = [], [], []
    for ci, clip in enumerate(protocol['clips']):
        paths = protocol['raw_sources'][clip['clip']]
        aa, motion_info = raw_bvh_gt(local(paths['bvh']), np, Rotation,
                                    CANONICAL_SPINE_NECK_141_CHANNELS, clip['source_metadata'], check)
        face, face_info = raw_face_gt(local(paths['face']), np, FACIAL_CHANNELS, check)
        wave, rate = sf.read(local(paths['wave']), dtype='float32')
        require(rate == 16000 and wave.ndim == 1 and np.isfinite(wave).all() and
                wave.size == clip['source_metadata']['audio_samples'], 'raw mono16k source waveform')
        errors = []
        for wi in range(16):
            start = (100 + 10 * wi) * 16000 // 15
            crop = wave[start:start + 36266]
            require(crop.shape == (36266,), 'complete raw waveform crop')
            error = float(np.max(np.abs(crop.astype(np.float64) - bank['audio'][ci, wi].astype(np.float64))))
            require(error <= 1e-7, 'cached waveform versus raw source')
            errors.append(error)
        aa_gt.append(aa); face_gt.append(face)
        sources.append(dict(clip=clip['clip'], paths=paths, motion_alignment=motion_info,
                            facial_alignment=face_info, waveform_max_abs_errors=errors,
                            raw_audio_decoded=True, raw_motion_selected_rows=184, raw_face_decoded=True))
        check()
    bank['raw_gt_axis_angle'] = np.stack(aa_gt)
    bank['raw_gt_face'] = np.stack(face_gt)
    audit = validate_bank(bank, protocol['clips'])
    check()
    for item in list(input_before.values()) + protocol['source_bindings']:
        verify(item, check)
    require(mdb_before == dict(bytes=mdb.stat().st_size, mtime_ns=mdb.stat().st_mtime_ns), 'LMDB stat changed')
    bank_dir = output / 'bank'
    bank_dir.mkdir(exist_ok=False)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **bank)
    encoded = buffer.getvalue()
    require(len(encoded) < EXPORT - (1 << 20), 'bank encoded export reserve')
    bank_binding = publish(bank_dir / 'inputs.npz', encoded, check)
    card = dict(schema='e175_development_condition_bank_v1', experiment='E-175',
        status='CPU_INPUT_BANK_PREPARED_REQUIRES_INDEPENDENT_REVIEW',
        protocol=protocol_before, bank=bank_binding, clips=protocol['clips'],
        input_bindings=input_before, source_bindings=protocol['source_bindings'],
        lmdb=dict(path=mdb.relative_to(ROOT).as_posix(), transaction_id=txn_id, selected_entry_count=64,
                  file_stat_before=mdb_before, file_stat_after=mdb_before, full_database_sha256_verified=False,
                  identity_scope='frozen manifests + stable file stat + exact64 selected entry byte hashes + raw-source alignment'),
        entries=entries, raw_source_alignment=sources, array_audit=audit,
        hubert_resize=dict(method='utils.audio_conditioning.resize_hubert_tokens', device='cpu',
                           input_tokens=113, output_frames=34, mode='linear', align_corners=True,
                           reencoded=False, learned_encoder_calls=0, raw_feature_content_bindings=64),
        facial_statistics=dict(current_files_bound=True, historical_cache_manifest_has_saved_facial_stats_id=False,
            compatibility_scope='actual64 entries decode to original51-channel source within declared tolerance; not a global producer-time facial identity proof'),
        model_calls=0, cuda_calls=0, optimizer_updates=0, checkpoint_deserialized=False,
        motion_quality_evaluated=False, gpu_execution_ready=False, reference_chain_created=False,
        training_authorized=False, sealed_holdout_read=False, default_changed=False,
        unexamined_claim=False, never_trained_claim=False, heldout_or_independent_session_claim=False,
        cooperative_peak_rss_bytes=peaks['rss_bytes'], elapsed_seconds_before_publication=time.monotonic()-started,
        automatic_retries=0, raw_media_decoded=True, torch_imported_for_cpu_feature_resize=True)
    card_binding = publish(bank_dir / 'data_card.json', encode_json(card), check)
    verify(protocol_before, check)
    for item in list(input_before.values()) + protocol['source_bindings']:
        verify(item, check)
    require(mdb_before == dict(bytes=mdb.stat().st_size, mtime_ns=mdb.stat().st_mtime_ns),
            'LMDB stat changed during input publication')
    total = sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
    require(total < EXPORT - (64 << 10), 'total encoded export reserve')
    completion = dict(status='COMPLETE_CPU_INPUT_PREPARATION_REQUIRES_INDEPENDENT_REVIEW',
                      schema=card['schema'], protocol=card['protocol'], bank=bank_binding, data_card=card_binding,
                      encoded_artifact_bytes_before_completion=total, input_bindings_unchanged=True,
                      model_calls=0, cuda_calls=0, optimizer_updates=0, gpu_execution_ready=False,
                      raw_media_decoded=True, automatic_retries=0)
    completion_path = bank_dir / 'completion.json'
    try:
        publish(completion_path, encode_json(completion), check)
        require(sum(p.stat().st_size for p in output.rglob('*') if p.is_file()) <= EXPORT - (64 << 10),
                'final total export budget')
        check()
    except BaseException:
        if completion_path.exists():
            completion_path.unlink()
        raise
    print(json.dumps(dict(status=completion['status'], entries=64, clips=4,
                         seconds=time.monotonic()-started, bank=bank_binding), sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.worker:
        require(args.output is not None, 'owned output required')
        worker(args.protocol.resolve(), args.output)
    else:
        p = metadata(args.protocol.resolve())
        print(json.dumps(dict(status='PASS_METADATA_PROTOCOL_ONLY_NO_ARRAY_DECODING', clips=len(p['clips']),
                              inputs=len(p['input_bindings']), output_written=False, model_calls=0,
                              cuda_calls=0, numpy_imported=False, torch_imported=False)))


if __name__ == '__main__':
    main()
