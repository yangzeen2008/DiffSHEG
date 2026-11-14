"""Freeze E162 CPU preparation without changing the frozen E161 protocol or sources."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from assets import prepare_v5_rollout_combination as base

BASE_PATH = base.OUT + '/protocol.json'
BASE_SHA256 = 'ca716ee4ad7b847f6f404b0b936559ae3a71930ca41b4383483c7f4c2ab12da2'
FAILURE_PATH = 'logs/rollout_combination_remote_20261010/combination_results.tar'
FAILURE_SHA256 = '70142b7885fffeb0b455be61029a56b58cc4a8667665e34665d1c213e90c8d1c'
OUT = 'bvh_output/root_motion_validation/principal_v5_temporalA/rollout_combination_diagnostic_v1'
REQUIRED_SOURCES = (
    'assets/prepare_v5_rollout_combination_diagnostic.py',
    'assets/run_v5_rollout_combination_diagnostic.py',
    'assets/verify_v5_rollout_combination_diagnostic.py',
    'assets/rollout_combination_diagnostic_runtime.py',
    'assets/rollout_combination_failure_evidence.py',
    'tests/regression/rollout_combination_diagnostic_runtime_checks.py',
    'tests/regression/rollout_combination_failure_evidence_checks.py',
    'tests/regression/rollout_combination_diagnostic_protocol_checks.py',
    'tests/regression/rollout_combination_diagnostic_runner_checks.py',
    'tests/__init__.py',
    'tests/regression/__init__.py',
)
DIAGNOSTIC_CONTRACT = {
    'schema': 'rollout_combination_failure_evidence_v1',
    'export_on_failure': True,
    'failure_remains_rejected': True,
    'complete_export_is_not_equivalence_or_quality_acceptance': True,
    'missing_is_not_disconnected': True,
    'connected_zero_requires_exact_topology': True,
    'nonfinite_npy_preserved_if_already_available': True,
    'paired_generated_and_entry': 'both_available_paths',
    'paired_scalar_values': 'original_total_and_eight_endpoints',
    'buffer_and_state_hashes': 'worker_observations_not_model_free_reconstruction',
    'field_calls': 'actual_counter_and_phases_even_on_failure',
    'primary_and_secondary_errors': 'separate_no_masking',
    'extra_field_calls_or_vjps': 0,
    'export_max_bytes': 8 * 2**30,
    'export_chunk_bytes': 1 << 20,
    'budget_check_before_after_each_chunk_file_and_hash': True,
    'export_uses_original_case_and_aggregate_deadlines': True,
    'export_after_resource_stop': False,
    'observed_resource_stop_is_sticky': True,
    'partial_accumulators_separate_from_complete_gradients': True,
    'failed_endpoint_vjp_observation_preserved_without_merging': True,
    'partial_export_acceptance': False,
    'automatic_retry_or_extension': False,
    'rtol': 1e-4,
    'atol': 1e-6,
    'ordinary_checkpoint_output_atol': 1e-5,
    'raw_gradient_dtype': 'float32',
    'production_parameter_count': 552,
    'cpu_fixtures_are_not_real_gpu_results': True,
}


def additional_bindings(root):
    root = Path(root).resolve()
    return {rel: base.sha(base.confined(root, rel)) for rel in REQUIRED_SOURCES}


def read_envelope(protocol_path):
    path = Path(protocol_path).resolve()
    base.require(path.name == 'protocol.json' and path.is_file() and not path.is_symlink()
                 and path.stat().st_size <= 256 << 10, 'Diagnostic protocol must be bounded protocol.json')
    digest = base.sha(path)
    sidecar = path.with_suffix('.sha256')
    base.require(sidecar.is_file() and not sidecar.is_symlink() and sidecar.stat().st_size <= 128,
                 'Diagnostic digest sidecar missing or oversized')
    base.require(sidecar.read_text(encoding='utf-8').split() == [digest, 'protocol.json'],
                 'Diagnostic protocol digest binding differs')
    envelope = base.read(path)
    required = {'schema', 'experiment', 'decision', 'status', 'purpose', 'base_protocol',
                'failure_origin', 'additional_source_bindings', 'diagnostic_contract',
                'budget', 'training_authorized', 'optimizer_updates', 'quality_admission',
                'automatic_retry_or_extension', 'execution_state'}
    base.require(set(envelope) == required, 'Diagnostic protocol keys differ')
    fixed = {
        'schema': 'rollout_combination_diagnostic_protocol_v1', 'experiment': 'E-162',
        'decision': 'D-112', 'status': 'FROZEN_CPU_PREPARATION_REAL_GPU_NOT_RUN',
        'purpose': 'zero_update_equivalence_failure_observability',
        'base_protocol': {'path': 'base_e161/protocol.json', 'sha256': BASE_SHA256},
        'failure_origin': {'path': 'origin_failure.tar', 'sha256': FAILURE_SHA256,
                           'role': 'rejected_E161_evidence_only_not_execution_approval'},
        'diagnostic_contract': DIAGNOSTIC_CONTRACT, 'budget': base.BUDGET,
        'training_authorized': False, 'optimizer_updates': 0, 'quality_admission': 'NOT_EVALUATED',
        'automatic_retry_or_extension': False,
        'execution_state': 'CPU_PREPARED_GPU_NOT_RUN_AUTOMATIC_RETRY_NOT_AUTHORIZED',
    }
    for key, value in fixed.items():
        base.require(base.exact_json(envelope[key], value), 'Diagnostic protocol semantic differs: ' + key)
    bindings = envelope['additional_source_bindings']
    base.require(isinstance(bindings, dict) and set(bindings) == set(REQUIRED_SOURCES),
                 'Diagnostic source inventory differs')
    for digest_value in bindings.values():
        base.require(base.valid_digest(digest_value), 'Diagnostic source digest invalid')
    base_path = base.confined(path.parent, envelope['base_protocol']['path'])
    base.require(base_path.is_file() and base_path.stat().st_size <= 256 << 10,
                 'Original E161 protocol missing or oversized')
    base.require(base.sha(base_path) == BASE_SHA256, 'Original E161 protocol bytes differ')
    original = base.load_envelope(base_path)
    base.require(len(original['source_bindings']) == 86, 'Original E161 source count differs')
    origin = base.confined(path.parent, envelope['failure_origin']['path'])
    base.require(origin.is_file() and origin.stat().st_size == 133120,
                 'Historical rejected E161 archive size differs')
    base.require(base.sha(origin) == FAILURE_SHA256, 'Historical rejected E161 archive differs')
    return envelope, original, base_path


def load_envelope(protocol_path):
    """Return the original execution contract after strict new envelope validation."""
    _, original, _ = read_envelope(protocol_path)
    return original


def validate_protocol(protocol_path, *, root=ROOT):
    envelope, original, original_path = read_envelope(protocol_path)
    base.require(additional_bindings(root) == envelope['additional_source_bindings'],
                 'Diagnostic source bytes differ')
    validated, inputs, config, statistics = base.validate_protocol(original_path, root=root)
    base.require(base.exact_json(original, validated), 'Original E161 execution contract differs')
    return validated, inputs, config, statistics


def freeze(*, root=ROOT, output=None):
    root = Path(root).resolve()
    original_path = base.confined(root, BASE_PATH)
    base.require(base.sha(original_path) == BASE_SHA256, 'E161 original protocol changed')
    protocol, _, _, _ = base.validate_protocol(original_path, root=root)
    additional = additional_bindings(root)
    origin = base.confined(root, FAILURE_PATH)
    base.require(base.sha(origin) == FAILURE_SHA256, 'Rejected E161 evidence archive changed')
    destination = Path(output).resolve() if output is not None else base.confined(root, OUT)
    base.require(destination != root and root in destination.parents,
                 'Diagnostic freeze destination must be inside repository')
    base.require(not destination.exists(), 'Diagnostic freeze destination already exists')
    destination.mkdir(parents=True, exist_ok=False)
    bundle = destination / 'base_e161'
    bundle.mkdir()
    relatives = ['protocol.json', 'protocol.sha256', protocol['inputs_path'],
                 protocol['local_config_bundle_path'], protocol['provenance']['bundled_path']]
    relatives.extend(protocol['statistics']['bundled_files'])
    for relative in relatives:
        source = base.confined(original_path.parent, relative)
        target = base.confined(bundle, relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open('rb') as incoming, target.open('xb') as outgoing:
            shutil.copyfileobj(incoming, outgoing, length=1 << 20)
        base.require(base.sha(source) == base.sha(target), 'Copied E161 material bytes differ')
    with origin.open('rb') as incoming, (destination / 'origin_failure.tar').open('xb') as outgoing:
        shutil.copyfileobj(incoming, outgoing, length=1 << 20)
    envelope = {
        'schema': 'rollout_combination_diagnostic_protocol_v1', 'experiment': 'E-162', 'decision': 'D-112',
        'status': 'FROZEN_CPU_PREPARATION_REAL_GPU_NOT_RUN',
        'purpose': 'zero_update_equivalence_failure_observability',
        'base_protocol': {'path': 'base_e161/protocol.json', 'sha256': BASE_SHA256},
        'failure_origin': {'path': 'origin_failure.tar', 'sha256': FAILURE_SHA256,
                           'role': 'rejected_E161_evidence_only_not_execution_approval'},
        'additional_source_bindings': additional, 'diagnostic_contract': DIAGNOSTIC_CONTRACT,
        'budget': base.BUDGET, 'training_authorized': False, 'optimizer_updates': 0,
        'quality_admission': 'NOT_EVALUATED', 'automatic_retry_or_extension': False,
        'execution_state': 'CPU_PREPARED_GPU_NOT_RUN_AUTOMATIC_RETRY_NOT_AUTHORIZED',
    }
    path = destination / 'protocol.json'
    with path.open('x', encoding='utf-8') as stream:
        json.dump(envelope, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    digest = base.sha(path)
    with path.with_suffix('.sha256').open('x', encoding='utf-8') as stream:
        stream.write(digest + '  protocol.json\n')
    validate_protocol(path, root=root)
    return {'status': 'CPU_PREPARED_REAL_GPU_NOT_RUN', 'protocol': str(path), 'sha256': digest,
            'base_source_count': 86, 'additional_source_count': len(additional),
            'optimizer_updates': 0, 'checkpoint_deserialized': False, 'training_authorized': False,
            'quality_admission': 'NOT_EVALUATED'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--validate', type=Path)
    args = parser.parse_args(argv)
    if args.validate is not None:
        validate_protocol(args.validate, root=args.root)
        result = {'status': 'CPU_PROTOCOL_VALIDATED_REAL_GPU_NOT_RUN', 'protocol_sha256': base.sha(args.validate),
                  'checkpoint_deserialized': False, 'optimizer_updates': 0, 'training_authorized': False}
    else:
        result = freeze(root=args.root, output=args.output)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
