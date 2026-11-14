"""CPU-only E154 preparation from the two already-open E149 training clips.

Plan validates inputs without writing. Freeze is a separate final action after
all source files are stable. No checkpoint deserialization, torch/model import,
GPU query, candidate output access, training or quality decision occurs here.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
SOURCE = 'bvh_output/official_diffsheg/shared_speaker_replication_v1'
OUT = 'bvh_output/root_motion_validation/principal_v5_temporalA/rollout_stage0_v1'
CHECKPOINT = 'checkpoints/beat/beat_FM_aa_principal_v5_full_lr_control_v1/model/ckpt_e009.tar'
CONFIG = 'checkpoints/beat/beat_FM_aa_principal_v5_full_lr_control_v1/local_config.json'
E9_SHA256 = '7c612e00018656b90f32c64b178fe323d1150b253251a93f4c5748c8399cd9f9'
CLIPS = ('2_scott_0_26_26', '4_lawrence_0_108_108')
SEEDS = (144123, 244123)
GRADIENT_COMPONENTS = ('gesture_pose', 'gesture_velocity', 'gesture_acceleration', 'gesture_jerk',
                       'face_reconstruction', 'face_velocity', 'face_acceleration', 'face_jerk',
                       'cfm_main', 'original_total')
REQUIRED_NEW_SOURCES = ('utils/rollout_stage0.py', 'utils/rollout_objectives.py',
                        'utils/rollout_stage0_runtime.py', 'assets/run_v5_rollout_stage0.py',
                        'assets/prepare_v5_rollout_stage0.py',
                        'tests/regression/rollout_stage0_checks.py',
                        'tests/regression/rollout_objectives_checks.py',
                        'tests/regression/rollout_stage0_runtime_checks.py',
                        'tests/regression/rollout_stage0_protocol_checks.py',
                        'tests/regression/rollout_stage0_executor_checks.py')
BUDGET = {'wall_time_seconds': 3600, 'cuda_allocated_bytes': 32*2**30,
          'min_cuda_free_bytes': 34*2**30, 'cpu_gradient_storage_bytes': 8*2**30,
          'host_rss_bytes': 32*2**30, 'max_cases': 8, 'batch_size': 1,
          'rk4_steps': 50, 'training_updates': 0}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''): digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition: raise ValueError(message)


def portable(value):
    """Convert repository-relative historical Windows metadata to POSIX paths."""
    text = str(value).replace('\\', '/')
    p = PurePosixPath(text)
    require(not p.is_absolute() and ':' not in text and '..' not in p.parts,
            'Expected a portable repository-relative path')
    return p.as_posix()


def selected_cases():
    result = []
    for ci, clip in enumerate(CLIPS):
        for seed in SEEDS:
            for mode in ('cold_start', 'self_history'):
                cold = mode == 'cold_start'
                result.append({'case_id': f'{clip}/{seed}/{mode}', 'source_index': ci,
                    'clip_id': clip, 'speaker_id': (2, 4)[ci], 'seed': seed, 'mode': mode,
                    'warmup_window_indices': [] if cold else [0],
                    'window_indices': list(range(4)) if cold else list(range(1, 5)),
                    'score_relative_frames': [0, 60] if cold else [30, 70],
                    'entry_history_relative_frames': None if cold else [10, 30],
                    'initial_history': 'empty_mask' if cold else 'same_current_model_window0_detached',
                    'within_unit_history_gradient': 'full',
                    'seed_rule': 'seed + source_window_index; reset per window in both paired paths'})
    return result


def validate_source_bank(protocol, bank):
    """Pure input contract; returns only the first five windows and 74 GT frames."""
    require(protocol.get('experiment') == 'E-149', 'Only the already-open E149 source is permitted')
    require(tuple(protocol.get('seed_bases', [])) == SEEDS, 'E149 preselected seeds changed')
    sources = protocol.get('sources', [])
    require([s.get('clip') for s in sources] == list(CLIPS), 'Unexpected source clips')
    for ci, source in enumerate(sources):
        require(source.get('split') == 'fit' and source.get('speaker') == (1, 3)[ci],
                'Only the selected open fit speakers 2/4 are permitted')
        require(source.get('source_start_frame15') == 100, 'Source physical frame origin changed')
        indices = source.get('window_indices', [])
        require(len(indices) == 16 and indices == list(range(indices[0], indices[0]+16)),
                'Expected all sixteen consecutive E149 window indices')
        require((indices[0]-source['start'])*10 == 100, 'Cache/source frame origin mismatch')
    shapes = {'target': (2, 16, 34, 192), 'mel': (2, 16, 34, 128),
              'hubert': (2, 16, 34, 1024), 'speaker': (2, 16, 1),
              'target_joined': (2, 184, 192), 'raw_gt_axis_angle': (2, 184, 141),
              'raw_gt_face': (2, 184, 51), 'aa_mean': (141,), 'aa_std': (141,),
              'face_mean': (51,), 'face_std': (51,)}
    for key, shape in shapes.items():
        require(key in bank, 'Missing input '+key)
        x = bank[key]
        require(x.shape == shape and np.issubdtype(x.dtype, np.number)
                and np.isfinite(x).all(), 'Invalid shape/dtype/nonfinite input '+key)
    require(np.issubdtype(bank['speaker'].dtype, np.integer), 'Speaker IDs must be integer')
    for ci in range(2):
        require(np.all(bank['speaker'][ci] == sources[ci]['speaker']), 'Speaker varies within source')
    for key in ('aa_std', 'face_std'): require(np.all(bank[key] > 0), 'Nonpositive '+key)
    require(np.all(bank['aa_std'] >= np.float32(.01)), 'AA cache standard deviation floor mismatch')
    for index in range(16):
        require(np.array_equal(bank['target'][:, index], bank['target_joined'][:, index*10:index*10+34]),
                'GT overlap/source timeline mismatch at window '+str(index))
    # Do not read historical candidate outputs. The paired bank already exposes
    # raw GT, and whole-bank byte identity is checked before this function.
    target = bank['target'][:, :5].copy()
    joined = np.concatenate([target[:, :4, :10].reshape(2, 40, 192), target[:, 4]], axis=1)
    require(np.array_equal(joined, bank['target_joined'][:, :74]), 'Five-window GT join differs')
    physical_aa = joined[..., :141]*bank['aa_std']+bank['aa_mean']
    predicted = Rotation.from_rotvec(physical_aa.reshape(-1, 3))
    truth = Rotation.from_rotvec(bank['raw_gt_axis_angle'][:, :74].copy().reshape(-1, 3))
    angle = np.rad2deg((truth.inv()*predicted).magnitude())
    require(float(angle.max()) < .001, 'Normalized GT differs from source SO3 target')
    physical_face = joined[..., 141:]*bank['face_std']+bank['face_mean']
    face_error = np.max(np.abs(physical_face-bank['raw_gt_face'][:, :74]))
    require(float(face_error) < 1e-6, 'Normalized GT differs from source facial target')
    packed = {key: bank[key][:, :5].copy() for key in ('target', 'mel', 'hubert', 'speaker')}
    packed.update({key: bank[key].copy() for key in ('aa_mean', 'aa_std', 'face_mean', 'face_std')})
    packed.update(gt_normalized=joined,
                  raw_gt_axis_angle=bank['raw_gt_axis_angle'][:, :74].copy(),
                  raw_gt_face=bank['raw_gt_face'][:, :74].copy())
    return packed, {'status': 'INPUT_INTEGRITY_ONLY', 'all16_gt_overlaps_exact': True,
                    'packed_windows': 5, 'packed_gt_frames': 74,
                    'max_gt_rotation_error_deg': float(angle.max()),
                    'max_gt_face_error': float(face_error)}


def validate_statistics(root, cfg, bank):
    stats = portable(cfg['mean_pose_path'])
    paths = {'aa_mean': stats+'/axis_angle_mean.npy', 'aa_std': stats+'/axis_angle_std.npy',
             'face_mean': stats+'/facial52/json_mean.npy', 'face_std': stats+'/facial52/json_std.npy'}
    for key, rel in paths.items():
        actual = np.load(root/rel, allow_pickle=False)
        expected = np.maximum(actual, .01) if key == 'aa_std' else actual
        require(np.array_equal(expected, bank[key]), 'Current statistics differ from E149 input '+key)
    manifest_path = stats+'/axis_angle_stats_manifest.json'
    manifest = read(root/manifest_path)
    expected_manifest = {'axis_angle_convention': cfg['axis_angle_convention'],
        'files': {name: sha(root/stats/name) for name in ('axis_angle_mean.npy', 'axis_angle_std.npy')}}
    require(manifest == expected_manifest, 'AA statistics manifest differs')
    identity = hashlib.sha256(json.dumps(expected_manifest, sort_keys=True).encode()).hexdigest()
    require(identity == cfg['axis_angle_stats_id'], 'Local config AA statistics identity differs')
    files = {rel: sha(root/rel) for rel in [*paths.values(), manifest_path]}
    return {'axis_angle_stats_id': identity, 'aa_std_floor': .01, 'face_std_floor': None,
            'root_path': stats, 'files': files,
            'bundled_files': {'statistics/'+str(PurePosixPath(rel).relative_to(stats)): digest
                              for rel, digest in files.items()}}


def validate_semantic_row(row, packed, source_index, window_index):
    """Match the selected cache row to already-open E149 targets/conditions."""
    require(isinstance(row, (list, tuple)) and len(row) == 9, 'Semantic cache row schema differs')
    target = np.concatenate((np.asarray(row[1]).reshape(34, 141),
                             np.asarray(row[4]).reshape(34, 51)), axis=-1).astype(np.float32)
    for name, actual in (('target', target), ('mel', np.asarray(row[3], dtype=np.float32)),
                         ('speaker', np.asarray(row[8], dtype=np.int32))):
        require(np.array_equal(actual, packed[name][source_index, window_index]),
                'Semantic cache row differs from open E149 '+name)
    values = np.asarray(row[7])
    require(values.shape == (34,) and np.issubdtype(values.dtype, np.number)
            and np.isfinite(values).all() and np.all((values >= 0) & (values <= 1)),
            'Invalid semantic cache values')
    # Identical conversion to datasets.beat.CustomDataset.__getitem__ float().
    return values.astype(np.float32)


def load_open_semantics(root, cfg, packed, prior):
    """Read exactly ten previously-open train rows, never construct a dataset."""
    import lmdb
    import pickle
    require(cfg.get('sem_rep') == 'sem', 'E9 semantic-weighted reconstruction contract changed')
    relative = portable(cfg['train_data_path'])+'/bvh_rot_cache_len34_stride10'
    manifest_path = relative+'/motion_manifest.json'
    manifest = read(root/manifest_path)
    require(manifest.get('split') == 'train' and manifest.get('sample_count') == 38468
            and manifest.get('pose_length') == 34 and manifest.get('stride') == 10
            and manifest.get('cache_id') == cfg['motion_cache_ids']['train']
            and manifest.get('axis_angle_stats_id') == cfg['axis_angle_stats_id'],
            'Train semantic cache identity differs from E9')
    rows = []
    result = np.empty((2, 5, 34), dtype=np.float32)
    environment = lmdb.open(str(root/relative), readonly=True, lock=False, readahead=False)
    try:
        with environment.begin(write=False) as transaction:
            for ci, source in enumerate(prior['sources']):
                for wi, index in enumerate(source['window_indices'][:5]):
                    raw = transaction.get(f'{index:05d}'.encode('ascii'))
                    require(raw is not None, 'Selected semantic row missing')
                    result[ci, wi] = validate_semantic_row(pickle.loads(raw), packed, ci, wi)
                    rows.append({'source_index': ci, 'window_index': wi, 'cache_index': index,
                                 'row_sha256': hashlib.sha256(raw).hexdigest(),
                                 'sem_float32_sha256': hashlib.sha256(result[ci, wi].tobytes()).hexdigest()})
    finally:
        environment.close()
    for wi in range(4):
        require(np.array_equal(result[:, wi, 10:], result[:, wi+1, :24]),
                'Selected semantic overlap differs')
    return result, {'sem_rep': 'sem', 'cache_path': relative, 'cache_id': manifest['cache_id'],
                    'manifest_path': manifest_path, 'manifest_sha256': sha(root/manifest_path),
                    'read_scope': 'Only E149 first five windows per open train clip; ten rows total',
                    'target_mel_speaker_match_E149': True, 'overlap_exact': True, 'rows': rows}


def build_plan(root=ROOT):
    """Validate open inputs and E9 bytes; never deserialize weights or write."""
    root = Path(root)
    prior = read(root/SOURCE/'protocol.json')
    source_input = root/SOURCE/'inputs.npz'
    require(sha(source_input) == prior['input_sha256'], 'E149 inputs file identity differs')
    require(prior['checkpoint_sha256']['e9'] == E9_SHA256, 'E149 E9 binding differs')
    require(sha(root/CHECKPOINT) == E9_SHA256, 'Research baseline checkpoint identity differs')
    cfg = read(root/CONFIG)
    expected = {'n_poses': 34, 'stride': 10, 'fm_prefix_frames': 20,
                'fm_future_lookahead_frames': 4, 'fm_sample_steps': 50, 'fm_solver': 'rk4',
                'fm_transition_blend': 0, 'fm_rotation_speed_limit_deg': 0,
                'fm_rotation_smoothing_strength': 0, 'net_dim_pose': 192}
    for key, value in expected.items(): require(cfg.get(key) == value, 'E9 config mismatch '+key)
    # Only request allowed keys from npz. In particular, no source waveform,
    # official statistics or earlier model outputs are packed/consumed.
    keys = ('target', 'mel', 'hubert', 'speaker', 'target_joined', 'raw_gt_axis_angle',
            'raw_gt_face', 'aa_mean', 'aa_std', 'face_mean', 'face_std')
    with np.load(source_input, allow_pickle=False) as loaded:
        bank = {key: loaded[key] for key in keys}
    packed, verification = validate_source_bank(prior, bank)
    stats = validate_statistics(root, cfg, bank)
    packed['sem'], semantic_source = load_open_semantics(root, cfg, packed, prior)
    sources = []
    provenance = {SOURCE+'/protocol.json': sha(root/SOURCE/'protocol.json'),
                  SOURCE+'/inputs.npz': prior['input_sha256'],
                  semantic_source['manifest_path']: semantic_source['manifest_sha256']}
    for ci, source in enumerate(prior['sources']):
        hashes = {portable(path): digest for path, digest in source['sha256'].items()}
        for path, digest in hashes.items(): require(sha(root/path) == digest, 'Raw source identity differs '+path)
        provenance.update(hashes)
        sources.append({'clip': source['clip'], 'speaker_id': source['speaker']+1,
                        'speaker_zero_based': source['speaker'], 'split': 'previously_open_train_fit',
                        'source_index': ci, 'source_start_frame15': 100,
                        'cache_window_indices': source['window_indices'][:5],
                        'physical_window_starts_frame15': [100, 110, 120, 130, 140],
                        'raw_source_sha256': hashes})
    plan = {'schema_version': 1, 'experiment': 'E-154', 'decision': 'D-101',
        'status': 'DRY_PLAN_NOT_FROZEN', 'purpose': 'zero_update_rollout_gradient_contract',
        'checkpoint': {'path': CHECKPOINT, 'sha256': E9_SHA256, 'role': 'E9_research_baseline_not_quality_approved',
                       'complete_adam_required': True, 'expected_adam_step': 1510,
                       'preparer_deserialized_checkpoint': False},
        'local_config': {'path': CONFIG, 'sha256': sha(root/CONFIG)},
        'statistics': stats, 'semantic_source': semantic_source, 'sources': sources, 'seed_bases': list(SEEDS),
        'joint_names': prior['joint_names'], 'gradient_components': list(GRADIENT_COMPONENTS),
        'cases': selected_cases(), 'budget': copy.deepcopy(BUDGET), 'input_verification': verification,
        'provenance_sha256': provenance,
        'provenance_verification_scope': 'Verified by CPU preparation; original source assets are not runtime dependencies of the minimal bundle.',
        'input_shapes': {key: list(value.shape) for key, value in packed.items()},
        'input_dtypes': {key: str(value.dtype) for key, value in packed.items()},
        'source_sha256': None, 'inputs_path': 'inputs.npz', 'inputs_sha256': None,
        'local_config_bundle_path': 'local_config.json',
        'frame_contract': {'fps': 15, 'window_frames': 34, 'stride': 10, 'known_frames': 20,
            'lookahead_frames': 4, 'next_history_slice': [10, 30],
            'cold_first_commit': [0, 30], 'continuation_commit': [20, 30],
            'unit_last_window_uses_regular_commit': True, 'amplitude_block_frames': 10,
            'target_relative_frames': [0, 74], 'unknown_future_gt_in_conditions': False},
        'cfm_contract': {'diagnostic_window_batch': 4,
            'meaning': 'Four source-window diagnostic batch; not formal training batch256 throughput',
            'original_loss_unchanged': True, 'sem_rep': 'sem',
            'semantics_usage': 'Original training loss weighting only; never sampler conditions',
            'weight_selection': None},
        'runtime_contract': {'solver': 'rk4', 'sample_steps': 50, 'rollout_model_mode': 'eval',
            'cfm_model_mode': 'train_restore_buffers',
            'postprocessing': 'disabled', 'parameter_updates': 0, 'optimizer_step_calls': 0,
            'full_case_count_required': 8, 'partial_or_limit_status': 'STOP_INCOMPLETE',
            'quality_admission': 'NOT_EVALUATED', 'default_promotion': False,
            'checkpoint_and_complete_adam_before_after_unchanged': True,
            'safety': 'Absolute byte/time caps; parent watchdog and model-evaluation call checks; stop without reducing batch, steps or cases.'},
        'limits': 'Existing open training clips and seeds only. Input integrity and zero-update gradient contracts are not output quality, generalization, batch256 throughput or training admission. No server/model/GPU access by preparer.'}
    return plan, packed


def source_bindings(root, extra_sources=()):
    root = Path(root)
    paths = set()
    for directory in ('models', 'trainers', 'utils', 'datasets', 'options'):
        paths.update(path for path in (root/directory).rglob('*.py') if '__pycache__' not in path.parts)
    for rel in (*REQUIRED_NEW_SOURCES, 'runner.py', *extra_sources):
        path = root/portable(rel)
        require(path.is_file(), 'Required source not yet stable/present: '+str(rel))
        paths.add(path)
    return {path.relative_to(root).as_posix(): sha(path) for path in sorted(paths)}


def freeze(root=ROOT, output=None, extra_sources=()):
    root = Path(root); output = Path(output) if output is not None else root/OUT
    require(not output.exists(), 'Preserve existing protocol/output; never overwrite a frozen preparation')
    plan, packed = build_plan(root)
    plan['source_sha256'] = source_bindings(root, extra_sources)
    # All expensive validation precedes creating an output directory.
    output.mkdir(parents=True)
    np.savez_compressed(output/'inputs.npz', **packed)
    (output/'local_config.json').write_bytes((root/CONFIG).read_bytes())
    for relative in plan['statistics']['files']:
        destination = output/'statistics'/PurePosixPath(relative).relative_to(plan['statistics']['root_path'])
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((root/relative).read_bytes())
    plan['inputs_sha256'] = sha(output/'inputs.npz')
    require(sha(output/'local_config.json') == plan['local_config']['sha256'], 'Bundled config differs')
    plan['status'] = 'FROZEN_BEFORE_ANY_STAGE0_MODEL_EXECUTION'
    (output/'protocol.json').write_text(json.dumps(plan, indent=2, allow_nan=False), encoding='utf-8')
    digest = sha(output/'protocol.json')
    (output/'protocol.sha256').write_text(digest+'  protocol.json\n', encoding='ascii')
    # Do not copy the checkpoint or source audio. Small existing statistics are
    # already inside inputs.npz; their original files remain hash-bound.
    return {'status': 'PREPARED_NOT_RUN', 'directory': str(output), 'cases': len(plan['cases']),
            'protocol_sha256': digest, 'inputs_sha256': plan['inputs_sha256'],
            'source_files': len(plan['source_sha256']), 'quality_admission': 'NOT_EVALUATED'}


def validate_protocol(protocol_path, root=ROOT):
    """Validate frozen recipe and every runtime dependency, without model loads.

    Source BVH/WAV/JSON and the full older E149 bank were hash-checked during
    preparation; their hashes remain provenance, not extra remote dependencies.
    The minimal bundle, current code and E9 checkpoint are rehashed here.
    Returns (protocol_dict, absolute_inputs_path). Does not create output files.
    """
    protocol_path, root = Path(protocol_path).resolve(), Path(root).resolve()
    directory = protocol_path.parent
    expected_sha = (directory/'protocol.sha256').read_text(encoding='ascii').split()
    require(len(expected_sha) == 2 and expected_sha[1] == 'protocol.json'
            and sha(protocol_path) == expected_sha[0], 'Frozen protocol SHA256 mismatch')
    protocol = read(protocol_path)
    require(protocol.get('schema_version') == 1 and protocol.get('experiment') == 'E-154'
            and protocol.get('status') == 'FROZEN_BEFORE_ANY_STAGE0_MODEL_EXECUTION',
            'Only the frozen E154 stage0 recipe is supported')
    require(protocol.get('budget') == BUDGET, 'Stage0 absolute resource limits changed')
    require(protocol.get('cases') == selected_cases(), 'Stage0 case coverage/seed/history recipe changed')
    require(protocol.get('seed_bases') == list(SEEDS), 'Stage0 seed set changed')
    require(protocol.get('gradient_components') == list(GRADIENT_COMPONENTS), 'Stage0 objective component set changed')
    require(protocol.get('runtime_contract', {}).get('parameter_updates') == 0
            and protocol['runtime_contract'].get('optimizer_step_calls') == 0
            and protocol['runtime_contract'].get('rollout_model_mode') == 'eval'
            and protocol['runtime_contract'].get('cfm_model_mode') == 'train_restore_buffers'
            and protocol['runtime_contract'].get('quality_admission') == 'NOT_EVALUATED',
            'Stage0 must remain zero-update and no quality admission')
    require(protocol.get('frame_contract') == {
            'fps': 15, 'window_frames': 34, 'stride': 10, 'known_frames': 20,
            'lookahead_frames': 4, 'next_history_slice': [10, 30],
            'cold_first_commit': [0, 30], 'continuation_commit': [20, 30],
            'unit_last_window_uses_regular_commit': True, 'amplitude_block_frames': 10,
            'target_relative_frames': [0, 74], 'unknown_future_gt_in_conditions': False},
            'Stage0 physical frame/commit contract changed')
    require(protocol.get('checkpoint', {}).get('path') == CHECKPOINT
            and protocol['checkpoint'].get('sha256') == E9_SHA256
            and protocol['checkpoint'].get('complete_adam_required') is True
            and protocol['checkpoint'].get('expected_adam_step') == 1510,
            'Only the complete E9 research baseline is permitted')
    require(sha(root/CHECKPOINT) == E9_SHA256, 'Checkpoint bytes differ from frozen E9')
    sources = protocol.get('sources', [])
    require([s.get('clip') for s in sources] == list(CLIPS), 'Frozen open source clips differ')
    for ci, source in enumerate(sources):
        require(source.get('speaker_id') == (2, 4)[ci]
                and source.get('speaker_zero_based') == (1, 3)[ci]
                and source.get('source_start_frame15') == 100
                and source.get('physical_window_starts_frame15') == [100, 110, 120, 130, 140]
                and source.get('cache_window_indices') == list(range((12155, 28776)[ci], (12155, 28776)[ci]+5)),
                'Frozen source/frame identity changed')
    bindings = protocol.get('source_sha256')
    require(isinstance(bindings, dict) and all(path in bindings for path in REQUIRED_NEW_SOURCES),
            'Required stage0 source hashes missing')
    for rel, digest in bindings.items(): require(sha(root/portable(rel)) == digest, 'Runtime source changed: '+rel)
    require(protocol.get('inputs_path') == 'inputs.npz'
            and protocol.get('local_config_bundle_path') == 'local_config.json', 'Bundle filenames changed')
    inputs_path = directory/'inputs.npz'
    require(sha(inputs_path) == protocol['inputs_sha256'], 'Packed inputs SHA256 mismatch')
    require(sha(directory/'local_config.json') == protocol['local_config']['sha256'], 'Bundled E9 config changed')
    cfg = read(directory/'local_config.json')
    stats = protocol['statistics']; files = stats.get('bundled_files', {})
    expected_files = {'statistics/axis_angle_mean.npy', 'statistics/axis_angle_std.npy',
                      'statistics/facial52/json_mean.npy', 'statistics/facial52/json_std.npy',
                      'statistics/axis_angle_stats_manifest.json'}
    require(set(files) == expected_files, 'Packed statistics coverage changed')
    for relative, digest in files.items(): require(sha(directory/relative) == digest, 'Packed statistics changed: '+relative)
    require(stats.get('aa_std_floor') == .01 and stats.get('face_std_floor') is None,
            'Normalization floors changed')
    shapes = {'target': (2, 5, 34, 192), 'mel': (2, 5, 34, 128), 'hubert': (2, 5, 34, 1024),
              'speaker': (2, 5, 1), 'sem': (2, 5, 34), 'gt_normalized': (2, 74, 192),
              'raw_gt_axis_angle': (2, 74, 141), 'raw_gt_face': (2, 74, 51),
              'aa_mean': (141,), 'aa_std': (141,), 'face_mean': (51,), 'face_std': (51,)}
    with np.load(inputs_path, allow_pickle=False) as archive:
        require(set(archive.files) == set(shapes), 'Packed input fields differ')
        bank = {key: archive[key] for key in archive.files}
    for key, shape in shapes.items():
        x = bank[key]
        require(x.shape == shape and np.isfinite(x).all()
                and list(shape) == protocol['input_shapes'][key]
                and str(x.dtype) == protocol['input_dtypes'][key], 'Invalid packed input '+key)
    for ci in range(2): require(np.all(bank['speaker'][ci] == (1, 3)[ci]), 'Packed speaker mismatch')
    semantic = protocol.get('semantic_source', {})
    require(cfg.get('sem_rep') == semantic.get('sem_rep') == 'sem'
            and semantic.get('cache_id') == cfg.get('motion_cache_ids', {}).get('train')
            and semantic.get('target_mel_speaker_match_E149') is True
            and semantic.get('overlap_exact') is True, 'Packed semantic provenance differs')
    cache_path = portable(cfg['train_data_path'])+'/bvh_rot_cache_len34_stride10'
    manifest_path = cache_path+'/motion_manifest.json'
    require(semantic.get('cache_path') == cache_path and semantic.get('manifest_path') == manifest_path
            and semantic.get('manifest_sha256') == protocol.get('provenance_sha256', {}).get(manifest_path)
            and isinstance(semantic.get('manifest_sha256'), str)
            and len(semantic['manifest_sha256']) == 64, 'Packed semantic cache binding missing')
    rows = semantic.get('rows', [])
    expected_rows = [(ci, wi, base+wi) for ci, base in enumerate((12155, 28776)) for wi in range(5)]
    require([(r.get('source_index'), r.get('window_index'), r.get('cache_index')) for r in rows]
            == expected_rows, 'Packed semantic row coverage differs')
    require(bank['sem'].dtype == np.float32 and np.all((bank['sem'] >= 0) & (bank['sem'] <= 1)),
            'Packed semantic dtype or domain differs')
    for row in rows:
        digest = row.get('row_sha256', '')
        require(isinstance(digest, str) and len(digest) == 64
                and all(c in '0123456789abcdef' for c in digest), 'Semantic source row SHA missing')
        values = bank['sem'][row['source_index'], row['window_index']]
        require(hashlib.sha256(values.tobytes()).hexdigest() == row.get('sem_float32_sha256'),
                'Packed semantic values differ from selected cache row')
    for wi in range(4):
        require(np.array_equal(bank['sem'][:, wi, 10:], bank['sem'][:, wi+1, :24]),
                'Packed semantic overlap differs')
    for index in range(5):
        require(np.array_equal(bank['target'][:, index], bank['gt_normalized'][:, index*10:index*10+34]),
                'Packed GT overlap differs')
    for key, rel in (('aa_mean', 'axis_angle_mean.npy'), ('aa_std', 'axis_angle_std.npy'),
                     ('face_mean', 'facial52/json_mean.npy'), ('face_std', 'facial52/json_std.npy')):
        values = np.load(directory/'statistics'/rel, allow_pickle=False)
        if key == 'aa_std': values = np.maximum(values, .01)
        require(np.array_equal(bank[key], values), 'Packed/cache statistics differ '+key)
    manifest = read(directory/'statistics/axis_angle_stats_manifest.json')
    identity = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    require(identity == cfg['axis_angle_stats_id'] == stats['axis_angle_stats_id'], 'Packed AA manifest identity differs')
    for filename, digest in manifest['files'].items():
        require(sha(directory/'statistics'/portable(filename)) == digest, 'Packed AA manifest bytes differ')
    # Same semantic checks as preparation, without rebuilding the large bank.
    physical_aa = bank['gt_normalized'][..., :141]*bank['aa_std']+bank['aa_mean']
    angle = np.rad2deg((Rotation.from_rotvec(bank['raw_gt_axis_angle'].reshape(-1, 3)).inv()
                       *Rotation.from_rotvec(physical_aa.reshape(-1, 3))).magnitude())
    require(float(angle.max()) < .001, 'Packed normalized/physical GT rotation differs')
    physical_face = bank['gt_normalized'][..., 141:]*bank['face_std']+bank['face_mean']
    require(float(np.max(np.abs(physical_face-bank['raw_gt_face']))) < 1e-6,
            'Packed normalized/physical GT face differs')
    return protocol, inputs_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('plan', 'freeze'))
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--source-file', action='append', default=[],
                        help='Additional runtime asset dependency to bind once stable')
    args = parser.parse_args(argv)
    if args.phase == 'plan':
        plan, packed = build_plan(args.root)
        print(json.dumps({'status': plan['status'], 'sources': plan['sources'], 'cases': plan['cases'],
                          'budget': plan['budget'], 'input_verification': plan['input_verification'],
                          'semantic_cache': {key: value for key, value in plan['semantic_source'].items()
                                             if key != 'rows'},
                          'packed_uncompressed_bytes': sum(x.nbytes for x in packed.values()),
                          'quality_admission': 'NOT_EVALUATED'}, indent=2), flush=True)
    else:
        print(json.dumps(freeze(args.root, args.out, args.source_file), indent=2), flush=True)


if __name__ == '__main__': main()
