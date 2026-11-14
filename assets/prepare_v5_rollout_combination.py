"""CPU-only E161 preparation, binding current code without approving old source hashes."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import stat
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from assets.prepare_v5_rollout_fullcase import (
    require, sha, read, portable, confined, valid_digest, exact_json,
    ORIGINAL_PATH, ORIGINAL_SHA256, INPUTS_SHA256, CHECKPOINT_PATH, CHECKPOINT_SHA256,
)

OUT = 'bvh_output/root_motion_validation/principal_v5_temporalA/rollout_combination_v1'
CONFIG_SHA256 = '7cd435b6c3903920555a1782ee2eb7a920b1fab34c05a5b9460174cf95ef88f3'
COMPONENTS = ('gesture_pose', 'gesture_velocity', 'gesture_acceleration', 'gesture_jerk',
              'face_reconstruction', 'face_velocity', 'face_acceleration', 'face_jerk')
REQUIRED_SOURCES = (
    'assets/prepare_v5_rollout_combination.py', 'assets/run_v5_rollout_combination.py',
    'assets/verify_v5_rollout_combination.py', 'utils/rollout_combination_gpu_runtime.py',
    'assets/run_v5_rollout_cost_probe.py', 'assets/prepare_v5_rollout_fullcase.py',
    'utils/rollout_process_supervisor.py', 'utils/rollout_gradient_combination.py',
    'assets/audit_rollout_gradient_combination_cpu.py',
    'tests/regression/rollout_combination_protocol_checks.py',
    'tests/regression/rollout_combination_verifier_checks.py',
    'tests/regression/rollout_combination_runner_checks.py',
    'tests/regression/rollout_combination_gpu_runtime_checks.py',
    'tests/regression/rollout_process_supervisor_checks.py',
    'tests/regression/rollout_gradient_combination_checks.py',
)
BUDGET = {
    'case_wall_time_seconds': 1800, 'wall_time_seconds': 3600, 'max_cases': 2,
    'workers': 1, 'batch_size': 1, 'rk4_steps': 50, 'training_updates': 0,
    'cuda_allocated_bytes': 32 * 2**30, 'min_cuda_free_bytes': 34 * 2**30,
    'cpu_gradient_storage_bytes': 8 * 2**30, 'host_rss_bytes': 32 * 2**30,
    'max_field_calls': 19800,
    'case_ids': ['2_scott_0_26_26/144123/cold_start', '2_scott_0_26_26/144123/self_history'],
    'startup_grace_seconds': 60, 'heartbeat_timeout_seconds': 90,
    'poll_seconds': .2, 'terminate_grace_seconds': 2, 'kill_wait_seconds': 2,
}
COUNTS = {
    'cold_start': {'ordinary': 800, 'combination': 1600, 'fresh_reference': 7200,
                   'total_field_calls': 9600},
    'self_history': {'ordinary': 1000, 'combination': 1800, 'fresh_reference': 7400,
                     'total_field_calls': 10200},
    'cfm_forward_calls_outside_guard_per_path': 1,
    'cfm_batch_size': 4, 'original_parameter_vjps_per_case': 2,
    'weighted_rollout_parameter_vjps_per_case': 1,
    'fresh_endpoint_parameter_vjps_per_case': 8,
    'paired_paths': 2, 'guard_excludes_cfm': True,
}
COMPARISON = {'raw_gradient_dtype': 'float32', 'rtol': 1e-4, 'atol': 1e-6,
              'parameter_gradients': {'rtol': 1e-4, 'atol': 1e-6},
              'ordinary_checkpoint_output_atol': 1e-5, 'none_shape_dtype': 'exact',
              'post_original_buffers': 'bitwise', 'state_before_after': 'exact_hash',
              'quality_admission': 'NOT_EVALUATED'}
RUNTIME = {'solver': 'rk4', 'sample_steps': 50, 'postprocessing': 'disabled',
           'rollout_model_mode': 'eval', 'original_model_mode': 'train_isolated_restored',
           'optimizer_step_calls': 0, 'parameter_updates': 0, 'complete_adam_required': True,
           'expected_adam_step': 1510, 'cfm_epoch': 10,
           'original_loss': 'trainer.final_loss/original_total',
           'recipe': 'engineering_uniform_eighth_v1',
           'original_coefficient': 1.0, 'endpoint_coefficients': {name: 0.125 for name in COMPONENTS},
           'training_lambda_selected': False, 'training_authorized': False,
           'quality_admission': 'NOT_EVALUATED', 'automatic_retry_or_extension': False,
           'fresh_independent_eight_endpoint_vjps': True,
           'parent_deadline_includes_hashes_loading_saving_verification': True,
           'raw_gradient_format': 'split_float32_npy_index_v1',
           'restore_buffers_modes_rng_only': True,
           'require_model_Adam_grad_hash_unchanged': True,
           'parameter_adam_mutation_fail_closed': True}
SHAPES = {'target': (2, 5, 34, 192), 'mel': (2, 5, 34, 128), 'hubert': (2, 5, 34, 1024),
          'speaker': (2, 5, 1), 'sem': (2, 5, 34), 'gt_normalized': (2, 74, 192),
          'raw_gt_axis_angle': (2, 74, 141), 'raw_gt_face': (2, 74, 51),
          'aa_mean': (141,), 'aa_std': (141,), 'face_mean': (51,), 'face_std': (51,)}
STAT_FILES = {'statistics/axis_angle_mean.npy', 'statistics/axis_angle_std.npy',
              'statistics/facial52/json_mean.npy', 'statistics/facial52/json_std.npy',
              'statistics/axis_angle_stats_manifest.json'}


def selected_cases():
    from assets.prepare_v5_rollout_stage0 import selected_cases as historical_cases
    return [copy.deepcopy(case) for case in historical_cases()[:2]]


def source_bindings(root):
    """Fresh inventory; the historical 68-source receipt is provenance only."""
    from assets.prepare_v5_rollout_stage0 import source_bindings as inventory
    return inventory(Path(root), REQUIRED_SOURCES)


def checkpoint_binding():
    return {'path': CHECKPOINT_PATH, 'sha256': CHECKPOINT_SHA256,
            'role': 'E9_research_baseline_not_quality_approved',
            'complete_adam_required': True, 'expected_adam_step': 1510,
            'preparer_deserialized_checkpoint': False}


def _validate_semantics(p):
    keys = {'schema_version', 'experiment', 'decision', 'status', 'purpose', 'cases', 'budget',
            'counts', 'runtime_contract', 'comparison_contract', 'checkpoint', 'source_bindings',
            'inputs_path', 'inputs_sha256', 'local_config_bundle_path', 'local_config_sha256',
            'statistics', 'provenance', 'joint_names', 'input_shapes', 'input_dtypes',
            'frame_contract', 'cfm_contract', 'optimizer_updates', 'training_authorized'}
    require(isinstance(p, dict) and set(p) == keys, 'Unexpected E161 protocol fields')
    require(type(p['schema_version']) is int and p['schema_version'] == 1
            and p['experiment'] == 'E-161' and p['decision'] == 'D-109'
            and p['status'] == 'FROZEN_BEFORE_ANY_COMBINATION_MODEL_EXECUTION'
            and p['purpose'] == 'zero_update_real_gradient_combination_engineering', 'E161 identity differs')
    for key, expected in [('cases', selected_cases()), ('budget', BUDGET), ('counts', COUNTS),
                          ('runtime_contract', RUNTIME), ('comparison_contract', COMPARISON),
                          ('checkpoint', checkpoint_binding())]:
        require(exact_json(p[key], expected), 'Frozen E161 contract changed: ' + key)
    require(type(p['optimizer_updates']) is int and p['optimizer_updates'] == 0
            and p['training_authorized'] is False, 'Training forbidden')
    require(p['inputs_path'] == 'inputs.npz' and p['inputs_sha256'] == INPUTS_SHA256
            and p['local_config_bundle_path'] == 'local_config.json'
            and p['local_config_sha256'] == CONFIG_SHA256, 'Frozen input/config identity differs')
    provenance = {'path': ORIGINAL_PATH, 'sha256': ORIGINAL_SHA256,
                  'bundled_path': 'source_protocol.json',
                  'scope': 'input_provenance_only_not_current_runtime_approval'}
    require(exact_json(p['provenance'], provenance), 'Historical input provenance changed')
    require(isinstance(p['source_bindings'], dict)
            and set(REQUIRED_SOURCES).issubset(p['source_bindings'])
            and all(portable(k) and valid_digest(v) for k, v in p['source_bindings'].items()),
            'Fresh runtime dependency inventory incomplete')
    require(isinstance(p['statistics'], dict) and set(p['statistics'].get('bundled_files', {})) == STAT_FILES
            and all(valid_digest(v) for v in p['statistics']['bundled_files'].values()), 'Statistics coverage differs')
    require(p['input_shapes'] == {k: list(v) for k, v in SHAPES.items()}, 'Input shape contract differs')
    require(set(p['input_dtypes']) == set(SHAPES), 'Input dtype coverage differs')
    return p


def load_envelope(protocol_path):
    path = Path(protocol_path).resolve()
    require(path.name == 'protocol.json' and stat.S_ISREG(path.stat().st_mode), 'Unexpected protocol envelope')
    with path.open('rb') as stream:
        payload = stream.read(256 * 1024 + 1)
    require(len(payload) <= 256 * 1024, 'Oversized protocol envelope')
    sidecar = path.parent / 'protocol.sha256'
    require(stat.S_ISREG(sidecar.stat().st_mode), 'Protocol digest must be a regular file')
    with sidecar.open('rb') as stream:
        digest_bytes = stream.read(129)
    require(len(digest_bytes) <= 128, 'Oversized protocol digest')
    parts = digest_bytes.decode('ascii').split()
    require(len(parts) == 2 and valid_digest(parts[0]) and parts[1] == 'protocol.json'
            and hashlib.sha256(payload).hexdigest() == parts[0], 'Protocol digest mismatch')
    def unique_keys(items):
        result = {}
        for key, value in items:
            require(key not in result, 'Duplicate protocol JSON key: ' + key)
            result[key] = value
        return result
    def reject_constant(value):
        raise ValueError('Nonfinite protocol JSON constant: ' + value)
    return _validate_semantics(json.loads(payload.decode('utf-8'), object_pairs_hook=unique_keys,
                                          parse_constant=reject_constant))


def validate_materials(directory, p):
    """Validate only the packed open input/config/statistics, never a model."""
    from scipy.spatial.transform import Rotation
    directory = Path(directory)
    old_path = confined(directory, p['provenance']['bundled_path'])
    require(sha(old_path) == ORIGINAL_SHA256, 'Historical input protocol digest differs')
    old = read(old_path)
    for key in ('statistics', 'joint_names', 'input_shapes', 'input_dtypes', 'frame_contract', 'cfm_contract'):
        require(exact_json(p[key], old[key]), 'Historical material metadata differs: ' + key)
    require(old.get('inputs_sha256') == INPUTS_SHA256
            and old['local_config']['sha256'] == CONFIG_SHA256
            and old.get('checkpoint') == checkpoint_binding(), 'Historical E9/input identity differs')
    inputs = confined(directory, p['inputs_path'])
    config = confined(directory, p['local_config_bundle_path'])
    require(sha(inputs) == INPUTS_SHA256 and sha(config) == CONFIG_SHA256, 'Packed input/config digest differs')
    for rel, digest in p['statistics']['bundled_files'].items():
        require(sha(confined(directory, rel)) == digest, 'Packed statistics changed: ' + rel)
    cfg = read(config)
    with np.load(inputs, allow_pickle=False) as archive:
        require(set(archive.files) == set(SHAPES), 'Packed input coverage differs')
        bank = {key: archive[key] for key in SHAPES}
    for key, shape in SHAPES.items():
        value = bank[key]
        require(value.shape == shape and np.issubdtype(value.dtype, np.number)
                and bool(np.isfinite(value).all()) and str(value.dtype) == p['input_dtypes'][key],
                'Invalid packed input: ' + key)
    require(np.issubdtype(bank['speaker'].dtype, np.integer), 'Speaker dtype differs')
    for ci in range(2):
        require(bool(np.all(bank['speaker'][ci] == (1, 3)[ci])), 'Packed speaker identity differs')
    require(bank['sem'].dtype == np.float32 and bool(np.all((bank['sem'] >= 0) & (bank['sem'] <= 1))),
            'Semantic dtype/domain differs')
    rows = old['semantic_source']['rows']
    require([(r['source_index'], r['window_index'], r['cache_index']) for r in rows]
            == [(ci, wi, base + wi) for ci, base in enumerate((12155, 28776)) for wi in range(5)],
            'Semantic row coverage differs')
    for row in rows:
        require(hashlib.sha256(bank['sem'][row['source_index'], row['window_index']].tobytes()).hexdigest()
                == row['sem_float32_sha256'], 'Semantic source values differ')
    for wi in range(5):
        require(np.array_equal(bank['target'][:, wi], bank['gt_normalized'][:, wi * 10:wi * 10 + 34]),
                'GT overlap differs')
        if wi < 4:
            require(np.array_equal(bank['sem'][:, wi, 10:], bank['sem'][:, wi + 1, :24]), 'Semantic overlap differs')
    for key, rel in [('aa_mean', 'axis_angle_mean.npy'), ('aa_std', 'axis_angle_std.npy'),
                     ('face_mean', 'facial52/json_mean.npy'), ('face_std', 'facial52/json_std.npy')]:
        value = np.load(confined(directory, 'statistics/' + rel), allow_pickle=False)
        if key == 'aa_std':
            value = np.maximum(value, .01)
        require(np.array_equal(bank[key], value), 'Packed statistics values differ: ' + key)
    require(bool(np.all(bank['aa_std'] >= .01)) and bool(np.all(bank['face_std'] > 0)), 'Invalid normalization scale')
    manifest = read(confined(directory, 'statistics/axis_angle_stats_manifest.json'))
    identity = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    require(identity == cfg['axis_angle_stats_id'] == p['statistics']['axis_angle_stats_id'], 'Stats identity differs')
    for rel, digest in manifest['files'].items():
        require(sha(confined(directory, 'statistics/' + portable(rel))) == digest, 'Statistics manifest differs')
    physical = bank['gt_normalized'][..., :141] * bank['aa_std'] + bank['aa_mean']
    error = (Rotation.from_rotvec(bank['raw_gt_axis_angle'].reshape(-1, 3)).inv()
             * Rotation.from_rotvec(physical.reshape(-1, 3))).magnitude()
    require(float(np.rad2deg(error).max()) < .001, 'Physical rotation input differs')
    face = bank['gt_normalized'][..., 141:] * bank['face_std'] + bank['face_mean']
    require(float(np.abs(face - bank['raw_gt_face']).max()) < 1e-6, 'Physical face input differs')
    return inputs, config, directory / 'statistics'


def freeze(root=ROOT, out=None):
    root = Path(root).resolve()
    out = Path(out).resolve() if out is not None else root / OUT
    require(root in out.parents, 'Output must remain inside repository root')
    require(not out.exists(), 'Preserve existing frozen output; never overwrite')
    historical_path = confined(root, ORIGINAL_PATH)
    require(sha(historical_path) == ORIGINAL_SHA256, 'Original input provenance digest differs')
    old = read(historical_path)
    require(sha(confined(root, CHECKPOINT_PATH)) == CHECKPOINT_SHA256, 'Checkpoint bytes differ')
    parent = historical_path.parent
    p = {'schema_version': 1, 'experiment': 'E-161', 'decision': 'D-109',
         'status': 'FROZEN_BEFORE_ANY_COMBINATION_MODEL_EXECUTION',
         'purpose': 'zero_update_real_gradient_combination_engineering', 'cases': selected_cases(),
         'budget': copy.deepcopy(BUDGET), 'counts': copy.deepcopy(COUNTS),
         'runtime_contract': copy.deepcopy(RUNTIME), 'comparison_contract': copy.deepcopy(COMPARISON),
         'checkpoint': checkpoint_binding(), 'source_bindings': source_bindings(root),
         'inputs_path': 'inputs.npz', 'inputs_sha256': INPUTS_SHA256,
         'local_config_bundle_path': 'local_config.json', 'local_config_sha256': CONFIG_SHA256,
         'provenance': {'path': ORIGINAL_PATH, 'sha256': ORIGINAL_SHA256, 'bundled_path': 'source_protocol.json',
                        'scope': 'input_provenance_only_not_current_runtime_approval'},
         'optimizer_updates': 0, 'training_authorized': False,
         **{key: copy.deepcopy(old[key]) for key in ('statistics', 'joint_names', 'input_shapes',
                       'input_dtypes', 'frame_contract', 'cfm_contract')}}
    _validate_semantics(p)
    # Validate the existing materials using the old protocol only as input identity.
    material = copy.deepcopy(p)
    material['provenance']['bundled_path'] = 'protocol.json'
    validate_materials(parent, material)
    out.mkdir(parents=True, exist_ok=False)
    for rel in ('inputs.npz', 'local_config.json', *sorted(STAT_FILES)):
        target = confined(out, rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as stream:
            with confined(parent, rel).open('rb') as source:
                shutil.copyfileobj(source, stream, length=8 << 20)
    with (out / 'source_protocol.json').open('xb') as stream:
        stream.write(historical_path.read_bytes())
    with (out / 'protocol.json').open('x', encoding='utf-8') as stream:
        json.dump(p, stream, indent=2, allow_nan=False)
        stream.write('\n')
    digest = sha(out / 'protocol.json')
    (out / 'protocol.sha256').write_text(digest + '  protocol.json\n', encoding='ascii')
    return {'status': 'PREPARED_NOT_RUN', 'directory': str(out), 'protocol_sha256': digest,
            'cases': 2, 'source_files': len(p['source_bindings']), 'optimizer_updates': 0,
            'quality_admission': 'NOT_EVALUATED', 'training_authorized': False}


def validate_protocol(protocol_path, *, root=ROOT):
    path, root = Path(protocol_path).resolve(), Path(root).resolve()
    require(root in path.parents, 'Protocol escaped repository root')
    p = load_envelope(path)
    require(source_bindings(root) == p['source_bindings'], 'Current source dependency inventory changed')
    require(sha(confined(root, CHECKPOINT_PATH)) == CHECKPOINT_SHA256, 'Checkpoint identity changed')
    inputs, config, statistics = validate_materials(path.parent, p)
    return p, inputs, config, statistics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('freeze', 'validate'))
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--protocol', type=Path)
    args = parser.parse_args(argv)
    if args.phase == 'freeze':
        require(args.protocol is None, '--protocol only applies to validate')
        result = freeze(args.root, args.out)
    else:
        require(args.out is None, '--out only applies to freeze')
        path = args.protocol or args.root / OUT / 'protocol.json'
        p, inputs, config, stats = validate_protocol(path, root=args.root)
        result = {'status': 'VALIDATED_NOT_RUN', 'protocol_sha256': sha(path),
                  'inputs_path': str(inputs), 'config_path': str(config), 'statistics_dir': str(stats),
                  'cases': len(p['cases']), 'training_authorized': False}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
