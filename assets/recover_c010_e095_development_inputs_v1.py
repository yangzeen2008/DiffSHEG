"""Recover only the already opened E095 dev100 conditions, CPU/read-only.

No cache rebuild, HuBERT model, encoder, trainer, optimizer or motion generation.
Execute the archived dataset's two original methods, then save separate feature
and loss-label banks without modifying the original evaluation_data.npz.
"""
from pathlib import Path
import ast
import hashlib
import json
import os
import pickle
import sys
import time
import types
import zipfile

os.environ['CUDA_VISIBLE_DEVICES'] = ''
ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1'
OUT = ROOT/'logs/c010_e095_input_recovery_20261024'
START = time.monotonic()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def bind(path):
    path = Path(path)
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return dict(path=path.relative_to(ROOT).as_posix(), bytes=path.stat().st_size, sha256=h.hexdigest())


def read(path):
    return json.loads(Path(path).read_text('utf8'))


def save(name, value):
    with (OUT/name).open('x', encoding='utf8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def identity(path):
    s = Path(path).stat()
    return dict(bytes=s.st_size, mtime_ns=s.st_mtime_ns, inode=s.st_ino)


def main():
    import lmdb
    import numpy as np
    import psutil
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    peak = 0
    def budget():
        nonlocal peak
        info = psutil.Process().memory_info()
        peak = max(peak, info.rss, getattr(info, 'peak_wset', 0))
        require(time.monotonic()-START < 90 and peak < 2 << 30, 'Recovery CPU90s/RSS2GiB budget')
        require(not torch.cuda.is_initialized() and not any(k.split('.')[0] in ('models', 'trainers', 'transformers', 'datasets') for k in sys.modules),
                'No CUDA, models, trainers, pretrained models or dataloader package')
    protocol, report, config = [read(BASE/name) for name in ('protocol.json', 'report.json', 'config.json')]
    indices = protocol['evaluation_indices']
    require(indices == [s+i for s in (0, 1000, 2000, 3000, 4000) for i in range(20)], 'Original opened100 only')
    require(config['addHubert'] and config['sem_rep'] == 'sem' and config['rot_6d'] is False
            and not config['usePredExpr'] and not config['use_aud_feat'], 'Original conditioning contract')
    base = ROOT/'data/BEAT/beat_cache'/config['beat_cache_name']/'val'
    database = base/'bvh_rot_cache_len34_stride10'
    hubert = base/'aud_feat_cache/hubert_large_ls960_ft'
    require(read(database/'motion_manifest.json')['cache_id'] == config['motion_cache_ids']['val'] == '95337d7cf22c4b16b4a7c3906ad40658', 'Original val cache ID')
    require(read(hubert/'manifest.json')['source_motion_cache_id'] == config['motion_cache_ids']['val'], 'HuBERT bound to this motion cache')
    inputs = [bind(BASE/name) for name in ('protocol.json', 'report.json', 'config.json', 'source_snapshot.zip')]
    for relative, expected in protocol['cache_bindings'].items():
        if '/val/' in relative:
            actual = bind(ROOT/relative)
            require(actual['sha256'] == expected, 'Archived val metadata/statistics binding mismatch: '+relative)
            inputs.append(actual)
    old_binding = bind(BASE/'evaluation_data.npz')
    require(old_binding['sha256'] == report['evaluation_data_sha256'], 'Original evaluation package changed')
    inputs.append(old_binding)
    with zipfile.ZipFile(BASE/'source_snapshot.zip') as source_zip:
        source_bytes = source_zip.read('datasets/beat.py')
    require(hashlib.sha256(source_bytes).hexdigest() == protocol['source_hashes']['datasets/beat.py'], 'Original dataset snapshot SHA')
    source = source_bytes.decode('utf8')
    cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == 'BeatDataset')
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ('_get_lmdb_env', '__getitem__')]
    require(len(methods) == 2, 'Original archived dataset methods required')
    unit = ast.fix_missing_locations(ast.Module(body=[ast.ClassDef(name='ArchivedDatasetMethods', bases=[], keywords=[], body=methods, decorator_list=[])], type_ignores=[]))
    namespace = dict(os=os, torch=torch, np=np, F=F, lmdb=lmdb, pickle=pickle)
    exec(compile(unit, 'E095_archived_dataset_methods', 'exec'), namespace)
    require(not OUT.exists(), 'Exclusive new recovery directory required')
    OUT.mkdir()
    save('scope_v1.json', dict(indices=indices, unique_records=100, cache_id=config['motion_cache_ids']['val'],
                              archived_source_sha256=hashlib.sha256(source_bytes).hexdigest(), input_bindings=inputs,
                              original_package_audio='raw waveform, not Mel', model_calls=0, optimizer_updates=0))
    (OUT/'archived_dataset_methods_v1.py').write_text(ast.unparse(unit)+'\n', encoding='utf8')
    # Raw NPY hashes were not recorded per-file in E095. Bind current files
    # before reading; do not represent these as historical byte certificates.
    hubert_bindings = {i: bind(hubert/f'{i:05d}.npy') for i in indices}
    allowed_npy = {(ROOT/b['path']).resolve() for b in hubert_bindings.values()} | {
        base/'axis_angle_mean.npy', base/'axis_angle_std.npy', base/'facial52/json_mean.npy', base/'facial52/json_std.npy'}
    allowed_npz = {(BASE/'evaluation_data.npz').resolve(), (OUT/'generation_features_v1.npz').resolve(), (OUT/'loss_labels_v1.npz').resolve()}
    def audit(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0])).resolve()
            if path.suffix == '.npy':
                require(path in allowed_npy, 'Only selected100 HuBERT/statistics NPYs allowed')
            if path.suffix == '.npz':
                require(path in allowed_npz, 'Only original input package and own new exports allowed')
            require(path.suffix not in ('.tar', '.pth', '.pt'), 'No checkpoint/model reads')
        require(event not in ('subprocess.Popen', 'socket.__new__'), 'No recovery children/network')
    sys.addaudithook(audit)
    with np.load(BASE/'evaluation_data.npz', allow_pickle=False) as z:
        require(set(z.files) == {'target', 'audio', 'aa_mean', 'aa_std', 'face_mean', 'face_std'}, 'Original input package schema')
        old = {key: z[key] for key in z.files}
    require(old['target'].shape == (5, 20, 34, 192) and old['audio'].shape == (5, 20, 36266), 'Original five-chain order')
    target = old['target'].reshape(100, 34, 192)
    waveform = old['audio'].reshape(100, 36266)
    stat_paths = dict(aa_mean=base/'axis_angle_mean.npy', aa_std=base/'axis_angle_std.npy',
                      face_mean=base/'facial52/json_mean.npy', face_std=base/'facial52/json_std.npy')
    for key, path in stat_paths.items():
        values = np.load(path, allow_pickle=False)
        if key == 'aa_std':
            values = np.maximum(values, .01)
        require(np.array_equal(values, old[key]), 'Original effective normalization mismatch: '+key)
    obj = namespace['ArchivedDatasetMethods']()
    obj.opt = types.SimpleNamespace(**config)
    obj.loader_type = 'val'
    obj.aud_feat_path = str(hubert)
    obj._lmdb_path = str(database)
    obj._lmdb_owner_pid = os.getpid()
    db_before = identity(database/'data.mdb')
    environment = lmdb.open(str(database), readonly=True, create=False, lock=False, readahead=False, max_readers=32)
    obj.lmdb_env = environment
    db_txn = environment.info()['last_txnid']
    rows, provenance = [], []
    try:
        for position, index in enumerate(indices):
            budget()
            with environment.begin(write=False) as txn:
                payload = txn.get(f'{index:05d}'.encode('ascii'))
            require(payload is not None, 'Original selected record missing')
            row = obj[index]  # Archived getter, not current dataloader initialization.
            values = {key: row[key].numpy().copy() for key in ('pose_axis_angle', 'facial', 'audio', 'aud_feat', 'pretrain_aud_feat', 'sem', 'id')}
            motion = np.concatenate((values['pose_axis_angle'], values['facial']), -1)
            require(np.array_equal(motion, target[position]) and np.array_equal(values['audio'], waveform[position]),
                    'Source index does not match archived motion/waveform')
            require(values['aud_feat'].shape == (34, 128) and values['pretrain_aud_feat'].shape == (34, 1024)
                    and values['sem'].shape == (34,) and values['id'].shape == (1,)
                    and all(np.isfinite(v).all() for v in values.values()), 'Finite original feature shape contract')
            require(0 <= int(values['id'][0]) < 30, 'Original one-hot30 speaker bank range')
            rows.append(values)
            provenance.append(dict(index=index, chain_axis=position//20, window_axis=position % 20,
                                   original_record_sha256=hashlib.sha256(payload).hexdigest(), record_bytes=len(payload),
                                   current_HuBERT_file=hubert_bindings[index], waveform_and_motion_exact=True))
        require(environment.info()['last_txnid'] == db_txn, 'LMDB transaction changed during read')
    finally:
        environment.close()
        obj.lmdb_env = None
    require(identity(database/'data.mdb') == db_before, 'Original LMDB file identity changed')
    generation = dict(indices=np.asarray(indices, dtype=np.int64), **{key: np.stack([row[key] for row in rows]) for key in ('aud_feat', 'pretrain_aud_feat', 'id')})
    labels = dict(indices=np.asarray(indices, dtype=np.int64), target=target.copy(), sem=np.stack([row['sem'] for row in rows]),
                  **{key: old[key] for key in ('aa_mean', 'aa_std', 'face_mean', 'face_std')})
    exports = {}
    for name, arrays in (('generation_features_v1.npz', generation), ('loss_labels_v1.npz', labels)):
        with (OUT/name).open('xb') as stream:
            np.savez_compressed(stream, **arrays)
        with np.load(OUT/name, allow_pickle=False) as z:
            require(set(z.files) == set(arrays) and all(np.array_equal(z[k], v) and z[k].dtype == v.dtype for k, v in arrays.items()), 'Recovery export exact readback')
        exports[name] = dict(**bind(OUT/name), arrays={key: dict(shape=list(v.shape), dtype=v.dtype.str) for key, v in arrays.items()})
    for index, b in hubert_bindings.items():
        require(bind(ROOT/b['path']) == b, 'HuBERT input file changed during recovery')
    require(bind(BASE/'evaluation_data.npz') == old_binding, 'Original package was modified')
    budget()
    save('current_handoff_and_result_v1.json', dict(status='PASS_OPENED_E095_DEV100_INPUT_RECOVERY', records=provenance,
        recovered_generation_binding=exports['generation_features_v1.npz'], recovered_loss_labels_binding=exports['loss_labels_v1.npz'],
        original_archive_motion_and_waveform_exact_records=100, semantic_source='Archived __getitem__: original 9-field LMDB tuple item7',
        hubert_transform='Archived F.interpolate linear align_corners=True to34 frames; no HuBERT network/extractor',
        historical_per_HuBERT_file_digest_available=False, historical_semantic_payload_digest_available=False,
        historical_full_missing_fields_byte_identity_certified=False,
        limitation='Current cache-derived missing fields, source-bound and consistent with archived motion/waveform; no archived per-file digests to certify unchanged missing-field bytes since E095',
        original_package_audio='raw waveform, not Mel', original_archive_unchanged=True,
        LMDB_readonly=True, LMDB_file_identity_unchanged=True, LMDB_last_txnid_unchanged=True, LMDB_environment_closed=True,
        LMDB_unique_indices_read=100, LMDB_key_get_calls=200, cache_rebuilt=False, raw_audio_reencoded=False,
        models_loaded=False, CUDA_initialized=torch.cuda.is_initialized(), torch_version=torch.__version__,
        new_model_calls=0, optimizer_updates=0, new_scores=0, generated_motion_samples=0, sealed_output_reads=0,
        CPU_seconds=time.monotonic()-START, process_peak_RSS_bytes=peak, input_bindings=inputs,
        script_binding=bind(Path(__file__)), queued_actions=[]))
    print(json.dumps(dict(status='PASS_OPENED_E095_DEV100_INPUT_RECOVERY', records=100, exports=exports,
                         seconds=time.monotonic()-START, model_calls=0), ensure_ascii=False))


if __name__ == '__main__':
    main()
