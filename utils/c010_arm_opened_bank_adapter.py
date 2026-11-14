"""Bounded CPU adaptation of already opened E580 banks; no model or training.

Generation packages contain audio/person conditions only. Targets, normalization
and per-source BVH hierarchies are exported separately for later CPU scoring.
The frozen screen remains disabled and no capture is launched by this module.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))
from utils import c010_arm_screen_gate as gate

BASE = 'logs/e580_matched_pilot_bank_and_driver_20261020/'
BANKS = {
    'training': (70249912, 'ce968591c9cf52940101aca4ec0af23aa23e971e3a692205ee7984e33d6e635c'),
    'monitor_generation': (5017430, '4295c7feb604576544b1234662f6c150e8c5ffb95c9a41e4f4b9c140d81f1ece'),
    'monitor_scoring': (396020, '0b1bab1cbc7cff23f7208efd01417805f01c2855cbf17bedacc8364288300d4f'),
}
STATS = {'aa_mean': 141, 'aa_std': 141, 'face_mean': 51, 'face_std': 51}
FEATURE_SHAPES = dict(indices=(4,), audio_emb=(4, 1, 34, 128),
                      pretrain_aud_feat=(4, 1, 34, 1024), person_id=(4, 1, 30), length=(4, 1))
GEN_SCHEMA = 'c010_arm_opened_generation_v1'


def save(path, value):
    with Path(path).open('x', encoding='utf8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def binding(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return dict(bytes=path.stat().st_size, sha256=digest.hexdigest())


def bound(path, expected):
    gate.require(binding(path) == {k: expected[k] for k in ('bytes', 'sha256')}, 'Bound input changed: '+str(path))


def layout():
    path = ROOT/'datasets/beat_bvh_layout.py'
    gate.require(binding(path)['sha256'] == '3c25fdb70704be3246392311ff484688bd512c425d0ef49b74b6a98e8a6afc79',
                 'Frozen canonical layout changed')
    tree = ast.parse(path.read_text('utf8'))
    result = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in ('CANONICAL_SPINE_NECK_141_CHANNELS', 'CANONICAL_SPINE_NECK_141_JOINTS'):
                    result[target.id] = ast.literal_eval(node.value)
    return result['CANONICAL_SPINE_NECK_141_CHANNELS'], result['CANONICAL_SPINE_NECK_141_JOINTS']


def skeleton(path, channels, names):
    """Read only the bounded hierarchy, stopping before frame counts/motion."""
    import numpy as np
    from utils.c010_arm_screen_metrics import _source
    nodes, stack, pending, count, header = [], [], None, 0, bytearray()
    with Path(path).open('rb') as stream:
        while True:
            line = stream.readline(4097)
            gate.require(bool(line) and len(line) <= 4096 and len(header)+len(line) <= 1 << 20,
                         'Bounded complete BVH hierarchy required')
            header.extend(line)
            words = line.decode('utf8').strip().split()
            if words == ['MOTION']:
                break
            if not words:
                continue
            if words[0] in ('ROOT', 'JOINT') or words[:2] == ['End', 'Site']:
                gate.require(len(nodes) < 256, 'Bounded skeleton node count')
                pending = len(nodes)
                nodes.append(dict(name=words[1] if words[0] != 'End' else 'end_'+str(pending),
                                  parent=stack[-1] if stack else -1, offset=None, channels=[]))
            elif words[0] == '{':
                gate.require(pending is not None, 'BVH node before brace required')
                stack.append(pending)
                pending = None
            elif words[0] == '}':
                gate.require(bool(stack), 'Balanced BVH braces required')
                stack.pop()
            elif words[0] == 'OFFSET':
                nodes[stack[-1]]['offset'] = [float(v) for v in words[1:]]
            elif words[0] == 'CHANNELS':
                gate.require(int(words[1]) == len(words[2:]), 'BVH channel count mismatch')
                nodes[stack[-1]]['channels'] = list(zip(words[2:], range(count, count+len(words[2:]))))
                count += len(words[2:])
    gate.require(count == 228 and not stack, 'Original complete228-channel hierarchy required')
    mapped = []
    for start in range(0, 141, 3):
        matches = [i for i, node in enumerate(nodes) if [c[1] for c in node['channels']] == list(channels[start:start+3])]
        gate.require(len(matches) == 1, 'Unique canonical triplet mapping required')
        mapped.append(matches[0])
    source = json.loads(json.dumps(dict(nodes=nodes, joint_nodes=mapped, model_joint_order=list(names),
                                       offset_unit='centimeter', root_policy='fixed_zero_unmodeled_identity')))
    _source(source, names, np)
    return source, dict(path=Path(path).relative_to(ROOT).as_posix(), header_bytes=len(header),
                        header_sha256=hashlib.sha256(header).hexdigest(), motion_rows_read=0)


def archive(path, shapes):
    """Validate headers before decompressing only the named members."""
    import numpy as np
    with zipfile.ZipFile(path) as z:
        gate.require(len(z.namelist()) == len(set(z.namelist()))
                     and set(z.namelist()) == {k+'.npy' for k in shapes}, 'Exact bank member schema required')
        gate.require(sum(i.file_size for i in z.infolist()) < 128 << 20, 'Bounded bank expansion required')
        for key, (shape, dtype) in shapes.items():
            with z.open(key+'.npy') as stream:
                version = np.lib.format.read_magic(stream)
                gate.require(version == (1, 0), 'Known NPY header version required')
                actual_shape, fortran, actual_dtype = np.lib.format.read_array_header_1_0(stream)
                gate.require(actual_shape == shape and not fortran and actual_dtype == np.dtype(dtype),
                             'Bank array schema mismatch: '+key)
    return np.load(path, allow_pickle=False)


def _features(indices, audio, hubert, ids, expected_id):
    import numpy as np
    gate.require(ids.shape == (4, 1) and np.all(ids == expected_id), 'Exact source speaker mapping required')
    result = dict(indices=np.asarray(indices, dtype=np.int64), audio_emb=audio[:, None].copy(),
                  pretrain_aud_feat=hubert[:, None].copy(),
                  person_id=np.eye(30, dtype=np.float32)[ids[:, 0]][:, None],
                  length=np.full((4, 1), 34, dtype=np.int64))
    _validate_features(result)
    return result


def _validate_features(arrays):
    import numpy as np
    gate.require(set(arrays) == set(FEATURE_SHAPES), 'Generation accepts only indices/audio/person/length')
    for key, shape in FEATURE_SHAPES.items():
        dtype = np.int64 if key in ('indices', 'length') else np.float32
        gate.require(arrays[key].shape == shape and arrays[key].dtype == dtype and np.isfinite(arrays[key]).all(),
                     'Generation field shape/dtype/value mismatch: '+key)
    ids = arrays['person_id']
    gate.require(np.all((ids == 0) | (ids == 1)) and np.all(ids.sum(-1) == 1)
                 and np.array_equal(ids, np.broadcast_to(ids[:1], ids.shape)), 'Constant one-hot30 speaker required')
    gate.require(np.all(arrays['length'] == 34), 'Full34-frame windows required')
    gate.require(np.array_equal(arrays['indices'], np.arange(arrays['indices'][0], arrays['indices'][0]+4)),
                 'Consecutive cache indices required')


def load_feature_windows(generation_dir, clip, seed, *, device='cpu'):
    """Read generation manifest and one feature file only; never open labels.

    The caller still supplies the actual parent and PE-compatible model. This
    loader makes no statement about model identity or inference correctness.
    """
    import numpy as np
    import torch
    folder = Path(generation_dir).resolve()
    manifest = json.loads((folder/'manifest_v1.json').read_text('utf8'))
    gate.require(manifest.get('schema') == GEN_SCHEMA and manifest.get('pe_type') == 'pe_sinu', 'Generation manifest required')
    rows = [row for row in manifest['chains'] if row['clip'] == clip and seed in row['noise_seeds']]
    gate.require(len(rows) == 1 and type(seed) is int, 'One frozen source/seed required')
    row = rows[0]
    path = (folder/row['features']['path']).resolve()
    gate.require(path.parent == folder and path.suffix == '.npz', 'Feature file must remain inside generation folder')
    bound(path, row['features'])
    shapes = {k: (s, 'int64' if k in ('indices', 'length') else 'float32') for k, s in FEATURE_SHAPES.items()}
    with archive(path, shapes) as z:
        arrays = {k: z[k] for k in FEATURE_SHAPES}
    _validate_features(arrays)
    gate.require(arrays['indices'].tolist() == row['window_indices']
                 and np.all(arrays['person_id'][:, 0, row['speaker_bank_value']] == 1), 'Feature identity mismatch')
    windows = []
    for i in range(4):
        tensor = lambda key: torch.from_numpy(arrays[key][i].copy()).to(device)
        windows.append(dict(audio_emb=tensor('audio_emb'), person_id=tensor('person_id'), length=tensor('length'),
                            add_cond={'pretrain_aud_feat': tensor('pretrain_aud_feat')}, pe_type=manifest['pe_type']))
    identity = {k: row[k] for k in ('clip', 'source_speaker_id', 'window_indices')}
    identity['seed'] = seed
    return windows, identity


def export(output_dir):
    import numpy as np
    import psutil
    started = time.monotonic()
    peak = 0
    def budget():
        nonlocal peak
        memory = psutil.Process().memory_info()
        peak = max(peak, memory.rss, getattr(memory, 'peak_wset', 0))
        gate.require(time.monotonic()-started < 180 and peak < 2 << 30, 'CPU180s/RSS2GiB adapter budget')
    plan = gate.load_protocol()
    config_path = ROOT/'logs/e579_matched_recipe_pilot_protocol_20261020/pilot_x0_definition_v1.json'
    config_binding = dict(bytes=6404, sha256='c53455e9b6e72a82901d2ce3fa4397d6681dcb27f9da422aeef41af780738a89')
    bound(config_path, config_binding)
    config = json.loads(config_path.read_text('utf8'))['configuration']
    gate.require(config['PE'] == 'pe_sinu' and config['style_dim'] == 30 and config['audio_dim'] == 128
                 and config['n_poses'] == 34, 'Original explicit feature convention required')
    selection_binding = plan['data']['selection_metadata_binding']
    bound(ROOT/selection_binding['path'], selection_binding)
    selection = json.loads((ROOT/selection_binding['path']).read_text('utf8'))
    gate.require(selection['cache_metadata']['motion']['cache_id'] == plan['data']['motion_cache_id'], 'Expected opened cache lineage')
    descriptors = plan['data']['train']+plan['data']['development']
    by_clip = {row['clip']: row for row in selection['source_selection']}
    for row in descriptors:
        old = by_clip[row['clip']]
        gate.require(old['source_speaker_id'] == row['source_speaker_id'] and old['speaker_bank_value'] == row['speaker_bank_value']
                     and old['window_indices'][:4] == row['window_indices'], 'Frozen existing selection mismatch')
        gate.require(old['role'] == ('pilot_training' if row in plan['data']['train'] else 'development_monitor'), 'Source split mismatch')
    original_monitor = [r for r in selection['source_selection'] if r['role'] == 'development_monitor']
    gate.require([r['clip'] for r in original_monitor] == [r['clip'] for r in plan['data']['development']], 'Original monitor order required')
    bank_paths = {}
    inputs = dict(selection=selection_binding, protocol=dict(path=gate.PROTOCOL.relative_to(ROOT).as_posix(), **binding(gate.PROTOCOL)))
    inputs['feature_convention'] = dict(path=config_path.relative_to(ROOT).as_posix(), **config_binding)
    for role, (size, sha) in BANKS.items():
        path = ROOT/(BASE+role+'_bank_v1.npz')
        bound(path, dict(bytes=size, sha256=sha))
        inputs[role] = dict(path=path.relative_to(ROOT).as_posix(), bytes=size, sha256=sha)
        bank_paths[role] = path
        budget()
    channels, names = layout()
    source_rows = []
    for row in descriptors:
        path = ROOT/'data/BEAT/raw/beat_english_v0.2.1/beat_english_v0.2.1'/str(row['source_speaker_id'])/(row['clip']+'.bvh')
        source_rows.append(skeleton(path, channels, names))
        budget()
    stats_shapes = {k: ((n,), 'float32') for k, n in STATS.items()}
    train_shapes = dict(indices=((384,), 'int64'), motion=((384, 34, 192), 'float32'),
                        aud_feat=((384, 34, 128), 'float32'), pretrain_aud_feat=((384, 34, 1024), 'float32'),
                        id=((384, 1), 'int32'), sem=((384, 34), 'float32'), **stats_shapes)
    gen_shapes = dict(indices=((8, 4), 'int64'), aud_feat=((8, 4, 34, 128), 'float32'),
                      pretrain_aud_feat=((8, 4, 34, 1024), 'float32'), id=((8, 4, 1), 'int32'), **stats_shapes)
    score_shapes = dict(gt_normalized=((8, 64, 192), 'float32'), **stats_shapes)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    gen, score = out/'generation', out/'scoring'
    gen.mkdir(); score.mkdir()
    chains, labels, ground_truth = [], [], []
    with archive(bank_paths['training'], train_shapes) as tr, archive(bank_paths['monitor_generation'], gen_shapes) as mg, archive(bank_paths['monitor_scoring'], score_shapes) as ms:
        statistics = {k: ms[k] for k in STATS}
        for key, value in statistics.items():
            gate.require(np.isfinite(value).all() and (not key.endswith('std') or np.all(value > 0)), 'Finite positive normalization required')
            gate.require(np.array_equal(value, tr[key]) and np.array_equal(value, mg[key]), 'Shared normalization mismatch')
        indices = tr['indices']
        gate.require(len(np.unique(indices)) == 384, 'Unique training bank indices required')
        position = {int(value): i for i, value in enumerate(indices)}
        # Compressed NPZ members decompress in full; export only the16 named rows.
        positions = [position[i] for row in plan['data']['train'] for i in row['window_indices']]
        training = {k: tr[k][positions].copy() for k in ('motion', 'aud_feat', 'pretrain_aud_feat', 'id')}
        monitors = {k: mg[k] for k in ('indices', 'aud_feat', 'pretrain_aud_feat', 'id')}
        targets = ms['gt_normalized']
        gate.require(np.isfinite(targets).all(), 'Finite opened monitor targets required')
        for j, row in enumerate(descriptors):
            budget()
            if j < 4:
                block = slice(j*4, j*4+4)
                motion = training['motion'][block]
                gate.require(np.isfinite(motion).all() and all(np.array_equal(motion[i, 10:], motion[i+1, :24]) for i in range(3)), 'Exact own-chain GT overlap required')
                target = np.concatenate([motion[0, :30]]+[m[20:30] for m in motion[1:]])
                audio, hubert, ids = [training[k][block] for k in ('aud_feat', 'pretrain_aud_feat', 'id')]
                seeds = [row['noise_seed']]
            else:
                k = j-4
                gate.require(monitors['indices'][k].tolist() == row['window_indices'], 'Exact development bank order/indices required')
                target = targets[k, :60].copy()
                audio, hubert, ids = [monitors[key][k] for key in ('aud_feat', 'pretrain_aud_feat', 'id')]
                seeds = row['noise_seeds']
            feature = _features(row['window_indices'], audio, hubert, ids, row['speaker_bank_value'])
            feature_path = gen/(row['clip']+'.npz')
            with feature_path.open('xb') as stream:
                np.savez(stream, **feature)
            with np.load(feature_path, allow_pickle=False) as again:
                gate.require(set(again.files) == set(feature) and all(np.array_equal(again[k], v) for k, v in feature.items()), 'Feature export readback mismatch')
            chains.append(dict(clip=row['clip'], role=row['role'], source_speaker_id=row['source_speaker_id'], speaker_bank_value=row['speaker_bank_value'],
                               window_indices=row['window_indices'], noise_seeds=seeds, prior_exposure=row['prior_exposure'],
                               features=dict(path=feature_path.name, **binding(feature_path))))
            source, header_binding = source_rows[j]
            ground_truth.append(dict(clip=row['clip'], bvh_header=header_binding, target_frames=60,
                                     target_stitch='30+10+10+10' if j < 4 else 'existing64[:60]'))
            for seed in seeds:
                identity = {k: row[k] for k in ('clip', 'source_speaker_id', 'window_indices')}
                identity['seed'] = seed
                payload = dict(schema='c010_arm_zero_update_labels_v1', origin='prospective_capture', identity=identity,
                               target=target.tolist(), statistics={k: v.tolist() for k, v in statistics.items()}, source=source)
                path = score/(row['clip']+'_'+str(seed)+'.json')
                save(path, payload)
                gate.require(json.loads(path.read_text('utf8')) == payload, 'Label export readback mismatch')
                labels.append(dict(identity=identity, role=row['role'], path=path.name, **binding(path)))
    manifest = dict(schema=GEN_SCHEMA, pe_type='pe_sinu', pe_provenance='Explicit condition convention from existing E580 feature construction; actual E9 options unverified',
                    motion_cache_lineage=plan['data']['motion_cache_id'], parent_seen_training_cache=True,
                    independent_confirmation=False, generation_has_GT_or_statistics=False, chains=chains)
    save(gen/'manifest_v1.json', manifest)
    save(score/'manifest_v1.json', dict(schema='c010_arm_opened_labels_manifest_v1', cases=labels, sources=ground_truth,
                                      fixed_root_wrist_metrics_only=True, generation_inputs_in_this_folder=False))
    budget()
    gate.require(not any(n.split('.')[0] in ('torch', 'models', 'trainers') for n in sys.modules), 'Framework-free export required')
    result = dict(status='OPENED_DATA_ADAPTER_COMPLETE_NOT_MODEL_VALIDATION', input_bindings=inputs,
                  generation_manifest=dict(path='generation/manifest_v1.json', **binding(gen/'manifest_v1.json')),
                  scoring_manifest=dict(path='scoring/manifest_v1.json', **binding(score/'manifest_v1.json')),
                  training_chains=4, development_chains=8, exported_distinct_window_records=48, exported_generation_files=12,
                  training_label_cases=4, development_label_cases=16, target_frames_per_case=60,
                  compressed_training_members_materialize_all384_rows_before_selection=True,
                  original_LMDB_accessed=False, actual_live_cache_identity_revalidated=False,
                  parent_checkpoint_read=False, real_model_calls=0, synthetic_model_calls=0, GPU_calls=0,
                  backward_calls=0, optimizer_updates=0, new_quality_scores=0, sealed_outputs_read=False,
                  CPU_seconds=time.monotonic()-started, CPU_peak_RSS_bytes=peak,
                  memory_measurement='Windows peak_wset high-water mark where available, otherwise sampled RSS',
                  queued_actions=[], training_execution_enabled=False)
    save(out/'current_handoff_and_result_v1.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    result = export(args.out)
    print(json.dumps({k: result[k] for k in ('status', 'exported_distinct_window_records', 'development_label_cases', 'CPU_seconds', 'CPU_peak_RSS_bytes')}))
