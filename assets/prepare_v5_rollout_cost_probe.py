"""Freeze/validate the bounded E156 GPU cost probe without loading a model.

The small envelope validator is safe to run before starting the parent deadline.
Full validation rehashes E9 and the original E154 runtime, but never deserializes
the checkpoint. Every execution choice is fixed here, not selected by a JSON
budget that could be relaxed merely by recomputing its sidecar digest.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ORIGINAL_PATH = 'bvh_output/root_motion_validation/principal_v5_temporalA/rollout_stage0_v1/protocol.json'
ORIGINAL_SHA256 = '646343905eaf343b20d3934925417fdcb1ed3f071da01cd5c48e2cd8bc6f2309'
INPUTS_SHA256 = 'd659d15d0357f58c7c57263ef78d524366bd26f0ad5246e76ef5dcdfd6cd996d'
CHECKPOINT_PATH = 'checkpoints/beat/beat_FM_aa_principal_v5_full_lr_control_v1/model/ckpt_e009.tar'
CHECKPOINT_SHA256 = '7c612e00018656b90f32c64b178fe323d1150b253251a93f4c5748c8399cd9f9'
OUT = 'bvh_output/root_motion_validation/principal_v5_temporalA/rollout_cost_probe_v1'
ARCHIVE_DIRECTORY = str(PurePosixPath(ORIGINAL_PATH).parent / 'remote_run_v1')
ARCHIVE_MANIFEST = ARCHIVE_DIRECTORY + '/results_manifest.json'
REFERENCE_MEMBER = 'run/2_scott_0_26_26/144123/self_history'
REFERENCE_ARRAY_SHA256 = '2cce17ae61da8c6c35034c03ac27f049c01f31aa487669324b4ee4f24501c28f'
REFERENCE_REPORT_SHA256 = '4f3bc4af71cac60b69d18eddf25a94776c682aa09ab21cd5db886dce536f9428'
REFERENCE_COLD_MEMBER = 'run/2_scott_0_26_26/144123/cold_start.npy'
REFERENCE_COLD_SHA256 = '629c04815416f4b417cc69b6cc9b164bb47935de21a9671e74e14c9ee647cb72'
REQUIRED_SOURCES = (
    'assets/run_v5_rollout_cost_probe.py',
    'assets/prepare_v5_rollout_cost_probe.py',
    'assets/verify_v5_rollout_cost_probe.py',
    'utils/rollout_stage0_optimized.py',
    'utils/rollout_stage0_optimized_runtime.py',
)
BUDGET = {
    'wall_time_seconds': 600, 'cuda_allocated_bytes': 32 * 2**30,
    'min_cuda_free_bytes': 34 * 2**30, 'cpu_gradient_storage_bytes': 8 * 2**30,
    'host_rss_bytes': 32 * 2**30, 'max_cases': 1, 'batch_size': 1,
    'rk4_steps': 50, 'training_updates': 0, 'workers': 1,
    'max_field_calls': 2200,
}
COUNTS = {
    'checkpoint_forward': 1000, 'new_ownership_probe': 0,
    'old_ownership_probe': 1200, 'repeated_new_ownership_probe': 0,
    'maximum_total_field_calls': 2200, 'cfm_or_endpoint_parameter_vjps': 0,
    'normal_forward_repeat': 0, 'history_probe': 0, 'raw_local_jacobian_capture': 0,
}
RUNTIME_CONTRACT = {
    'solver': 'rk4', 'sample_steps': 50, 'rollout_model_mode': 'eval',
    'postprocessing': 'disabled', 'parameter_updates': 0, 'optimizer_step_calls': 0,
    'checkpoint_and_complete_adam_before_after_unchanged': True,
    'state_buffers_modes_rng_and_parameter_grads_unchanged': True,
    'single_retained_graph': True, 'ordinary_rollout': False,
    'cfm_diagnostic': False, 'endpoint_parameter_vjps': False, 'history_probe': False,
    'ownership_probe_order': ['new', 'old', 'new'],
    'new_ownership_must_add_zero_field_calls': True,
    'reference_commit_max_absolute_error': 1e-5,
    'synchronized_cuda_phase_timing': True, 'save_actual_entry_history': True,
    'save_raw_local_jacobians': True, 'raw_local_jacobian_capture_extra_field_calls': 0,
    'parent_deadline_includes_startup_hashes_and_saving': True,
    'automatic_retry_or_extension': False,
    'partial_or_limit_status': 'STOP_INCOMPLETE',
    'quality_admission': 'NOT_EVALUATED', 'default_promotion': False,
    'counts_as_completed_stage0_case': False, 'training_authorized': False,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    def reject_constant(value):
        raise ValueError('Nonfinite JSON constant: ' + value)
    def unique_object(items):
        result = {}
        for key, value in items:
            require(key not in result, 'Duplicate JSON key: ' + key)
            result[key] = value
        return result
    return json.loads(Path(path).read_text(encoding='utf-8'),
                      parse_constant=reject_constant, object_pairs_hook=unique_object)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def valid_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def portable(value):
    require(isinstance(value, str) and value and '\\' not in value and ':' not in value,
            'Expected canonical portable relative path')
    path = PurePosixPath(value)
    require(not path.is_absolute() and '..' not in path.parts and '.' not in path.parts
            and value == path.as_posix() and value != '.',
            'Expected canonical portable relative path')
    return value


def confined(root, relative):
    root = Path(root).resolve()
    result = (root / portable(relative)).resolve()
    require(result != root and root in result.parents, 'Path escaped its bound root')
    return result


def selected_case():
    return {
        'case_id': '2_scott_0_26_26/144123/self_history', 'source_index': 0,
        'clip_id': '2_scott_0_26_26', 'speaker_id': 2, 'seed': 144123,
        'mode': 'self_history', 'warmup_window_indices': [0],
        'window_indices': [1, 2, 3, 4], 'score_relative_frames': [30, 70],
        'entry_history_relative_frames': [10, 30],
        'initial_history': 'same_current_model_window0_detached',
        'within_unit_history_gradient': 'full',
        'seed_rule': 'seed + source_window_index; reset per window in both paired paths',
    }


def checkpoint_binding():
    return {
        'path': CHECKPOINT_PATH, 'sha256': CHECKPOINT_SHA256,
        'role': 'E9_research_baseline_not_quality_approved',
        'complete_adam_required': True, 'expected_adam_step': 1510,
        'preparer_deserialized_checkpoint': False,
    }


def original_validator(path, *, root):
    # Deliberately lazy: envelope validation must not trigger checkpoint hashing.
    from assets.prepare_v5_rollout_stage0 import validate_protocol as validate_original
    return validate_original(path, root=root)


def reference_binding(manifest_digest):
    return {
        'array_path': 'reference.npy', 'report_path': 'reference_report.json',
        'array_sha256': REFERENCE_ARRAY_SHA256, 'report_sha256': REFERENCE_REPORT_SHA256,
        'archived_array_path': ARCHIVE_DIRECTORY + '/' + REFERENCE_MEMBER + '.npy',
        'archived_report_path': ARCHIVE_DIRECTORY + '/' + REFERENCE_MEMBER + '.json',
        'manifest_path': ARCHIVE_MANIFEST, 'manifest_sha256': manifest_digest,
        'bundled_manifest_path': 'reference_manifest.json',
        'cold_array_path': 'reference_cold.npy', 'cold_array_sha256': REFERENCE_COLD_SHA256,
        'archived_cold_array_path': ARCHIVE_DIRECTORY + '/' + REFERENCE_COLD_MEMBER,
    }


def validate_reference(manifest_path, array_path, report_path, cold_array_path):
    manifest = read(manifest_path)
    require(isinstance(manifest, dict) and isinstance(manifest.get('files'), dict),
            'Archived result manifest schema differs')
    for member, path, digest in (
        (REFERENCE_MEMBER + '.npy', array_path, REFERENCE_ARRAY_SHA256),
        (REFERENCE_MEMBER + '.json', report_path, REFERENCE_REPORT_SHA256),
        (REFERENCE_COLD_MEMBER, cold_array_path, REFERENCE_COLD_SHA256),
    ):
        item = manifest['files'].get(member, {})
        require(item.get('sha256') == digest and sha(path) == digest
                and item.get('bytes') == Path(path).stat().st_size,
                'Archived reference identity differs: ' + member)
    require(manifest['files'].get(ORIGINAL_PATH, {}).get('sha256') == ORIGINAL_SHA256
            and manifest.get('inputs_sha256_after') == INPUTS_SHA256
            and manifest.get('checkpoint_sha256_after') == CHECKPOINT_SHA256
            and manifest.get('source_files_unchanged') == 68
            and manifest.get('bundle_files_unchanged') == 7,
            'Archived E154 protocol/input/state binding differs')
    report = read(report_path)
    require(report.get('case') == selected_case()
            and report.get('protocol_sha256') == ORIGINAL_SHA256
            and report.get('state_unchanged') is True
            and report.get('optimizer_updates') == 0
            and report.get('quality_admission') == 'NOT_EVALUATED'
            and report.get('parity_max_abs_by_window') == [0., 0., 0., 0.]
            and report.get('window_seeds') == [144123, 144124, 144125, 144126, 144127],
            'Archived selected-case report contract differs')
    array = np.load(array_path, allow_pickle=False)
    require(array.dtype == np.float32 and array.shape == (1, 40, 192)
            and np.isfinite(array).all(), 'Archived committed array contract differs')
    cold = np.load(cold_array_path, allow_pickle=False)
    require(cold.dtype == np.float32 and cold.shape == (1, 60, 192)
            and np.isfinite(cold).all(), 'Archived cold committed array contract differs')
    require(np.array_equal(cold[:, 30:60], array[:, :30]),
            'Archived cold/self same-physical-frame identity differs')


def _validate_semantics(protocol):
    expected_keys = {
        'schema_version', 'experiment', 'decision', 'status', 'purpose', 'case', 'cases',
        'budget', 'counts', 'runtime_contract', 'source_protocol', 'checkpoint',
        'source_sha256', 'reference', 'inputs_path', 'inputs_sha256',
        'optimizer_updates', 'training_authorized',
    }
    require(isinstance(protocol, dict) and set(protocol) == expected_keys,
            'Unexpected cost-probe envelope fields')
    require(protocol['schema_version'] == 1 and protocol['experiment'] == 'E-156'
            and protocol['decision'] == 'D-103'
            and protocol['status'] == 'FROZEN_BEFORE_ANY_COST_PROBE_MODEL_EXECUTION'
            and protocol['purpose'] == 'single_case_ownership_cost_microbenchmark',
            'Only the frozen E156 cost-probe recipe is supported')
    require(protocol['budget'] == BUDGET, 'Cost-probe absolute resource limits changed')
    require(protocol['counts'] == COUNTS, 'Cost-probe field-call contract changed')
    require(protocol['case'] == selected_case() and protocol['cases'] == [selected_case()],
            'Cost-probe selected case changed')
    require(protocol['runtime_contract'] == RUNTIME_CONTRACT,
            'Cost-probe zero-update/runtime contract changed')
    require(protocol['source_protocol'] == {'path': ORIGINAL_PATH, 'sha256': ORIGINAL_SHA256},
            'Cost-probe original protocol binding changed')
    require(protocol['checkpoint'] == checkpoint_binding(), 'Cost-probe checkpoint binding changed')
    require(protocol['inputs_path'] == str(PurePosixPath(ORIGINAL_PATH).parent / 'inputs.npz')
            and protocol['inputs_sha256'] == INPUTS_SHA256,
            'Cost-probe original input binding changed')
    require(type(protocol['optimizer_updates']) is int and protocol['optimizer_updates'] == 0
            and protocol['training_authorized'] is False, 'Cost-probe training is forbidden')
    bindings = protocol['source_sha256']
    require(isinstance(bindings, dict) and set(bindings) == set(REQUIRED_SOURCES)
            and all(valid_digest(value) for value in bindings.values()),
            'Cost-probe runtime dependency coverage differs')
    reference = protocol['reference']
    require(isinstance(reference, dict) and valid_digest(reference.get('manifest_sha256'))
            and reference == reference_binding(reference['manifest_sha256']),
            'Cost-probe archived reference binding changed')
    return protocol


def load_envelope(protocol_path):
    """Check only small protocol bytes and fixed semantics; never hash E9."""
    path = Path(protocol_path).resolve()
    require(path.name == 'protocol.json', 'Expected protocol.json filename')
    require(path.stat().st_size <= 64 * 1024, 'Protocol envelope is unexpectedly large')
    sidecar = path.parent / 'protocol.sha256'
    require(sidecar.stat().st_size <= 128, 'Protocol sidecar is unexpectedly large')
    expected = sidecar.read_text(encoding='ascii').split()
    require(len(expected) == 2 and valid_digest(expected[0]) and expected[1] == 'protocol.json'
            and sha(path) == expected[0], 'Frozen cost-probe protocol SHA256 mismatch')
    return _validate_semantics(read(path))


def freeze(root=ROOT, out=None):
    root = Path(root).resolve()
    out = Path(out).resolve() if out is not None else root / OUT
    require(out != root and root in out.parents, 'Preparation output must remain inside repository root')
    require(not out.exists(), 'Preserve existing protocol/output; never overwrite frozen preparation')
    original_path = confined(root, ORIGINAL_PATH)
    require(sha(original_path) == ORIGINAL_SHA256, 'Original E154 protocol identity differs')
    old, inputs = original_validator(original_path, root=root)
    require(old.get('checkpoint') == checkpoint_binding()
            and selected_case() in old.get('cases', [])
            and old.get('inputs_sha256') == INPUTS_SHA256,
            'Original E154 bindings differ')
    require(Path(inputs).resolve() == confined(root, str(PurePosixPath(ORIGINAL_PATH).parent / 'inputs.npz')),
            'Original validator returned unexpected input path')
    manifest_path = confined(root, ARCHIVE_MANIFEST)
    array_path = confined(root, ARCHIVE_DIRECTORY + '/' + REFERENCE_MEMBER + '.npy')
    report_path = confined(root, ARCHIVE_DIRECTORY + '/' + REFERENCE_MEMBER + '.json')
    cold_array_path = confined(root, ARCHIVE_DIRECTORY + '/' + REFERENCE_COLD_MEMBER)
    validate_reference(manifest_path, array_path, report_path, cold_array_path)
    bindings = {relative: sha(confined(root, relative)) for relative in REQUIRED_SOURCES}
    protocol = {
        'schema_version': 1, 'experiment': 'E-156', 'decision': 'D-103',
        'status': 'FROZEN_BEFORE_ANY_COST_PROBE_MODEL_EXECUTION',
        'purpose': 'single_case_ownership_cost_microbenchmark',
        'case': selected_case(), 'cases': [selected_case()], 'budget': copy.deepcopy(BUDGET),
        'counts': copy.deepcopy(COUNTS), 'runtime_contract': copy.deepcopy(RUNTIME_CONTRACT),
        'source_protocol': {'path': ORIGINAL_PATH, 'sha256': ORIGINAL_SHA256},
        'checkpoint': checkpoint_binding(), 'source_sha256': bindings,
        'reference': reference_binding(sha(manifest_path)),
        'inputs_path': str(PurePosixPath(ORIGINAL_PATH).parent / 'inputs.npz'),
        'inputs_sha256': INPUTS_SHA256, 'optimizer_updates': 0, 'training_authorized': False,
    }
    _validate_semantics(protocol)
    # Validate everything before creating the exclusive destination. On an I/O
    # failure, a partial folder is preserved and cannot be silently reused.
    out.mkdir(parents=True, exist_ok=False)
    for source, name in ((array_path, 'reference.npy'), (report_path, 'reference_report.json'),
                         (manifest_path, 'reference_manifest.json'), (cold_array_path, 'reference_cold.npy')):
        with (out / name).open('xb') as destination:
            destination.write(source.read_bytes())
    validate_reference(out / 'reference_manifest.json', out / 'reference.npy',
                       out / 'reference_report.json', out / 'reference_cold.npy')
    with (out / 'protocol.json').open('x', encoding='utf-8') as stream:
        json.dump(protocol, stream, indent=2, allow_nan=False)
        stream.write('\n')
    digest = sha(out / 'protocol.json')
    with (out / 'protocol.sha256').open('x', encoding='ascii') as stream:
        stream.write(digest + '  protocol.json\n')
    return {'status': 'PREPARED_NOT_RUN', 'directory': str(out), 'protocol_sha256': digest,
            'case_id': selected_case()['case_id'], 'source_files': len(bindings),
            'optimizer_updates': 0, 'training_authorized': False}


def validate_protocol(protocol_path, *, root=ROOT):
    path, root = Path(protocol_path).resolve(), Path(root).resolve()
    require(root in path.parents, 'Protocol must remain inside repository root')
    protocol = load_envelope(path)
    original_path = confined(root, protocol['source_protocol']['path'])
    require(sha(original_path) == ORIGINAL_SHA256, 'Original E154 protocol identity differs')
    old, inputs = original_validator(original_path, root=root)
    require(old.get('checkpoint') == checkpoint_binding()
            and selected_case() in old.get('cases', [])
            and old.get('inputs_sha256') == INPUTS_SHA256,
            'Original E154 bindings differ')
    require(Path(inputs).resolve() == confined(root, protocol['inputs_path']),
            'Original validator returned unexpected input path')
    for relative, digest in protocol['source_sha256'].items():
        require(sha(confined(root, relative)) == digest, 'Cost-probe runtime source changed: ' + relative)
    reference = protocol['reference']
    array_path = confined(path.parent, reference['array_path'])
    report_path = confined(path.parent, reference['report_path'])
    manifest_path = confined(path.parent, reference['bundled_manifest_path'])
    cold_array_path = confined(path.parent, reference['cold_array_path'])
    require(sha(manifest_path) == reference['manifest_sha256'], 'Bundled reference manifest changed')
    validate_reference(manifest_path, array_path, report_path, cold_array_path)
    return protocol, old, Path(inputs).resolve(), array_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('freeze', 'validate'))
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--protocol', type=Path)
    args = parser.parse_args(argv)
    if args.phase == 'freeze':
        require(args.protocol is None, '--protocol is only used by validate')
        result = freeze(args.root, args.out)
    else:
        require(args.out is None, '--out is only used by freeze')
        protocol_path = args.protocol if args.protocol is not None else args.root / OUT / 'protocol.json'
        protocol, _, inputs, reference = validate_protocol(protocol_path, root=args.root)
        result = {'status': 'VALIDATED_NOT_RUN', 'case_id': protocol['case']['case_id'],
                  'protocol_sha256': sha(protocol_path), 'inputs_path': str(inputs),
                  'reference_path': str(reference), 'optimizer_updates': 0,
                  'training_authorized': False}
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
