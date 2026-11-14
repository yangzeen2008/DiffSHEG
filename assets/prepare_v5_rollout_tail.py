"""Freeze/validate E158's five remaining zero-update stage-0 cases.

The envelope has fixed semantics and can be checked before starting expensive
hashing. Full validation checks E154's model/config/inputs/statistics/68 sources
without model deserialization, plus the exact archived three cases and E157
PASS bridge. A separate model-free final reviewer recomputes physical evidence.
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

BASE = 'bvh_output/root_motion_validation/principal_v5_temporalA/'
ORIGINAL_PATH = BASE + 'rollout_stage0_v1/protocol.json'
ORIGINAL_SHA256 = '646343905eaf343b20d3934925417fdcb1ed3f071da01cd5c48e2cd8bc6f2309'
INPUTS_PATH = BASE + 'rollout_stage0_v1/inputs.npz'
INPUTS_SHA256 = 'd659d15d0357f58c7c57263ef78d524366bd26f0ad5246e76ef5dcdfd6cd996d'
CHECKPOINT_PATH = 'checkpoints/beat/beat_FM_aa_principal_v5_full_lr_control_v1/model/ckpt_e009.tar'
CHECKPOINT_SHA256 = '7c612e00018656b90f32c64b178fe323d1150b253251a93f4c5748c8399cd9f9'
BRIDGE_PATH = BASE + 'rollout_fullcase_v1/protocol.json'
BRIDGE_SHA256 = 'e9b2e62a2942e3f66b0a7fb2cd1e5eab9c03ae17a1628a3f7e5f460c93a1fbb0'
ORIGINAL_ARCHIVE = BASE + 'rollout_stage0_v1/remote_run_v1'
BRIDGE_ARCHIVE = BASE + 'rollout_fullcase_v1/remote_run_v1'
OUT = BASE + 'rollout_tail_v1'
PRIOR_RUNTIME_SHA256 = {
    'assets/run_v5_rollout_fullcase.py': '678feb27c907dedd72190e5148908f077a5f0ea8797f3a6e1837b794f630a2c4',
    'assets/prepare_v5_rollout_fullcase.py': '19adfc92e9fb34fabb5f48224331a52aba6a29b13b87323f0982fb0a505e81dd',
    'assets/verify_v5_rollout_fullcase.py': '924b5a00bb1f3172cb73004b56f16666bd64ff008db848eee1a3bbf9bfc218ab',
    'assets/evaluate_v5_rollout_stage0_optimized.py': '3d08d6067c474264e9f61d24c837dd929be9cef1e810ffa9165a78b1e0f466b8',
    'utils/rollout_stage0_optimized.py': '83a3960484952ddade6d156b2ee38ebc61e934a6eb95c4f7f4cd189983d13786',
    'utils/rollout_stage0_optimized_runtime.py': 'f650ebcec44fe7f0ff5671fedbb9cda34d647dd47587b0e23536ce467d2cf8b6',
    'assets/run_v5_rollout_cost_probe.py': '4c4a9a97074c62ffb05e38906ebe5711bfb2d5e163c5f06cf48d372e99bad17d',
    'assets/prepare_v5_rollout_cost_probe.py': '8d5486cf99186e78e224d372ceabd04eaafb702565f57cb1bad51081cd99efe3',
    'assets/verify_v5_rollout_stage0_results.py': 'f8f71d0693b060beb88caf39b4a1df9e7a096eb8e7503822d00263f68b19ff16',
}
REQUIRED_SOURCES = (
    'assets/prepare_v5_rollout_tail.py', 'assets/run_v5_rollout_tail.py',
    'assets/verify_v5_rollout_tail.py', *PRIOR_RUNTIME_SHA256,
)
# These literal identities prevent replacing an earlier archive and merely
# recomputing the new protocol sidecar. Paths remain relative to the repo root.
PRIOR_ARTIFACT_SHA256 = {BASE + relative: digest for relative, digest in {
    'rollout_stage0_v1/protocol.sha256': 'e2660b66ffa31c71eed09ea5f0b2d9dc93e690536e8b5c5f8a14e7d30a7df617',
    'rollout_stage0_v1/remote_run_v1/results_manifest.json': '17f2adee867eaf67e626508c426f0aa2ee75895f145ed31eeff959ddfc2d07ea',
    'rollout_stage0_v1/remote_run_v1/independent_review.json': 'e5b211be43fe4e076851f3d61259309019836ba972c737999027f3162073c500',
    'rollout_stage0_v1/remote_run_v1/run/2_scott_0_26_26/144123/cold_start.json': '6e84f8dfc89e112b097b6a4f86bee08b2a28d8656cca186b5821248562328008',
    'rollout_stage0_v1/remote_run_v1/run/2_scott_0_26_26/144123/cold_start.npy': '629c04815416f4b417cc69b6cc9b164bb47935de21a9671e74e14c9ee647cb72',
    'rollout_stage0_v1/remote_run_v1/run/2_scott_0_26_26/144123/self_history.json': '4f3bc4af71cac60b69d18eddf25a94776c682aa09ab21cd5db886dce536f9428',
    'rollout_stage0_v1/remote_run_v1/run/2_scott_0_26_26/144123/self_history.npy': '2cce17ae61da8c6c35034c03ac27f049c01f31aa487669324b4ee4f24501c28f',
    'rollout_stage0_v1/remote_run_v1/run/2_scott_0_26_26/244123/cold_start.json': '88c227147f239f663e7360a59ed02b38674a3333223ad9c3b5a490753fa83149',
    'rollout_stage0_v1/remote_run_v1/run/2_scott_0_26_26/244123/cold_start.npy': 'c138e0bed3979fcf117bb896fb4e31ed87413afcaf71733dfb84e32381b28fe4',
    'rollout_fullcase_v1/protocol.json': BRIDGE_SHA256,
    'rollout_fullcase_v1/protocol.sha256': '9890477e6d01deb14ecd40315befd6c8cb59a2b7475310005344cc748181fd22',
    'rollout_fullcase_v1/reference.npy': '2cce17ae61da8c6c35034c03ac27f049c01f31aa487669324b4ee4f24501c28f',
    'rollout_fullcase_v1/reference_report.json': '4f3bc4af71cac60b69d18eddf25a94776c682aa09ab21cd5db886dce536f9428',
    'rollout_fullcase_v1/reference_cold.npy': '629c04815416f4b417cc69b6cc9b164bb47935de21a9671e74e14c9ee647cb72',
    'rollout_fullcase_v1/reference_manifest.json': '17f2adee867eaf67e626508c426f0aa2ee75895f145ed31eeff959ddfc2d07ea',
    'rollout_fullcase_v1/remote_run_v1/results_manifest.json': 'f6bed4cce940da035a09e66f4e53e894fa249c4f18f7b069188c42aa328c80e6',
    'rollout_fullcase_v1/remote_run_v1/independent_review.json': '9497a89b1c54d4b618c27fd138fe48ba6334136a0e613526cdc3394886f8c8de',
    'rollout_fullcase_v1/remote_run_v1/next_coverage_proposal.json': 'b4c09f3a9f3e0bcca4297ee49721360b4b7801054d82baff59bd2e6eeb57d11e',
    'rollout_fullcase_v1/remote_run_v1/run/result.json': 'b3ac41e3ee97038ee50364366f30c1cf3228dc6335d514ef3965a85fbece4851',
    'rollout_fullcase_v1/remote_run_v1/run/parent_receipt.json': '447413e6d9ad1c14f80c25105af509bbc504c5e1b95620a2484301a8e1153cef',
    'rollout_fullcase_v1/remote_run_v1/run/phase_journal.jsonl': '9578389a3670366dc07c02312bb602ba83eb464a60f5841afc0b9f822ecbb525',
    'rollout_fullcase_v1/remote_run_v1/run/2_scott_0_26_26/144123/self_history.json': '4c9784c3fb0ee1a8c34864a2940daa14c585ebd7bf6fb413882d953ad9e47308',
    'rollout_fullcase_v1/remote_run_v1/run/2_scott_0_26_26/144123/self_history.npy': '2cce17ae61da8c6c35034c03ac27f049c01f31aa487669324b4ee4f24501c28f',
    'rollout_fullcase_v1/remote_run_v1/run/2_scott_0_26_26/144123/self_history.history.npy': 'ecc85194a3733ec7307c97fe03200e682c2f9800538edb104b7e6406d8a57dc5',
}.items()}
BUDGET = {
    'wall_time_seconds': 7200, 'case_wall_time_seconds': 1800,
    'start_next_case_min_remaining_seconds': 1800,
    'cuda_allocated_bytes': 32 * 2**30, 'min_cuda_free_bytes': 34 * 2**30,
    'cpu_gradient_storage_bytes': 8 * 2**30, 'host_rss_bytes': 32 * 2**30,
    'max_cases': 5, 'batch_size': 1, 'rk4_steps': 50,
    'training_updates': 0, 'workers': 1, 'max_field_calls': 44200,
    'case_max_field_calls': {'cold_start': 8600, 'self_history': 9000},
}
COUNTS = {
    'normal_forward': 4600, 'checkpoint_forward': 4600,
    'ownership_probe': 0, 'history_probe': 3000, 'endpoint_parameter_vjps': 32000,
    'maximum_total_field_calls': 44200,
    'case_field_calls_in_order': [9000, 8600, 9000, 8600, 9000],
    'guard_excludes_cfm_diagnostic': True, 'cfm_forward_calls_outside_guard': 5,
    'cfm_batch_size': 4, 'cfm_parameter_vjps_outside_guard': 10,
    'endpoint_gradient_components_per_case': 8,
    'gradient_components_per_case': 10, 'gradient_pairwise_relations_per_case': 45,
}
RUNTIME_CONTRACT = {
    'solver': 'rk4', 'sample_steps': 50, 'rollout_model_mode': 'eval',
    'postprocessing': 'disabled', 'parameter_updates': 0, 'optimizer_step_calls': 0,
    'checkpoint_and_complete_adam_before_after_unchanged': True,
    'state_buffers_modes_rng_and_parameter_grads_unchanged': True,
    'single_retained_rollout_graph': True, 'ordinary_rollout': True,
    'cfm_diagnostic': True, 'cfm_model_mode': 'train_isolated_restored',
    'retain_cfm_graph_until_diagnostics_finished': True,
    'endpoint_parameter_vjps': True, 'separate_endpoint_parameter_vjps': 8,
    'history_probe': True, 'ownership_probe': 'direct_piece_graph',
    'new_ownership_must_add_zero_field_calls': True,
    'ordinary_checkpoint_window_max_absolute_error': 1e-5,
    'synchronized_cuda_phase_timing': True, 'save_actual_entry_history': True,
    'save_raw_parameter_gradients': False,
    'parent_deadline_includes_startup_hashes_and_saving': True,
    'aggregate_deadline_includes_validation_workers_reviews_and_saving': True,
    'single_worker_serial': True, 'stop_on_any_failure': True,
    'automatic_retry_or_extension': False, 'resume_partial_run': False,
    'partial_or_limit_status': 'STOP_INCOMPLETE',
    'quality_admission': 'NOT_EVALUATED', 'default_promotion': False,
    'training_authorized': False,
}
COMPARISON_CONTRACT = {
    'same_seed_cold_self_physical_overlap': {'comparison': 'bitwise', 'max_absolute_error': 0.0},
    'saved_entry_history': {'comparison': 'bitwise', 'reference': 'same_seed_cold_committed_frames_10_30'},
    'bridge_science_numeric': {'rtol': 1e-6, 'atol': 1e-8},
    'metadata_none_zero_and_structure': 'exact',
    'independent_physical': {
        'domain': 'RMS', 'rtol': 2e-4, 'atol_base': 2e-6, 'dt': 1 / 15,
        'atol_rule': '2e-6 * 15**derivative_order', 'mse_transform': 'sqrt',
        'non_squared_auxiliary_derivative_order': 0,
        'source': 'E154_predeclared_independent_physical_metric_rule',
    },
    'raw_gpu_parameter_gradient_identity': 'NOT_VERIFIABLE_REFERENCE_NOT_SAVED',
    'distinct_completed_case_coverage_before': 3,
    'new_distinct_cases_required': 5, 'bridge_adds_distinct_cases': 0,
    'distinct_completed_case_coverage_after_success': 8,
    'full_stage0_case_coverage_required': 8,
    'coverage_kind': 'cross_batch_original_three_plus_tail_five',
    'single_run_eight_case_completion': False,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact_json(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(exact_json(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(exact_json(a, b) for a, b in zip(actual, expected))
    return actual == expected


def read(path):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'Duplicate JSON key: ' + key)
            result[key] = value
        return result
    def constant(value):
        raise ValueError('Nonfinite JSON constant: ' + value)
    return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=pairs, parse_constant=constant)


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
            and value == path.as_posix() and value != '.', 'Expected canonical portable relative path')
    return value


def confined(root, relative):
    root = Path(root).resolve()
    path = (root / portable(relative)).resolve()
    require(root in path.parents, 'Path escaped its bound root')
    return path


def all_cases():
    cases = []
    for source_index, (clip, speaker) in enumerate((('2_scott_0_26_26', 2), ('4_lawrence_0_108_108', 4))):
        for seed in (144123, 244123):
            for mode in ('cold_start', 'self_history'):
                cold = mode == 'cold_start'
                cases.append({'case_id': f'{clip}/{seed}/{mode}', 'source_index': source_index,
                    'clip_id': clip, 'speaker_id': speaker, 'seed': seed, 'mode': mode,
                    'warmup_window_indices': [] if cold else [0],
                    'window_indices': [0, 1, 2, 3] if cold else [1, 2, 3, 4],
                    'score_relative_frames': [0, 60] if cold else [30, 70],
                    'entry_history_relative_frames': None if cold else [10, 30],
                    'initial_history': 'empty_mask' if cold else 'same_current_model_window0_detached',
                    'within_unit_history_gradient': 'full',
                    'seed_rule': 'seed + source_window_index; reset per window in both paired paths'})
    return cases


def selected_cases():
    return all_cases()[3:]


def checkpoint_binding():
    return {'path': CHECKPOINT_PATH, 'sha256': CHECKPOINT_SHA256,
            'role': 'E9_research_baseline_not_quality_approved', 'complete_adam_required': True,
            'expected_adam_step': 1510, 'preparer_deserialized_checkpoint': False}


def prior_coverage():
    return {'completed_case_ids': [case['case_id'] for case in all_cases()[:3]],
            'distinct_cases': 3, 'required_total_cases': 8, 'bridge_distinct_case_additions': 0,
            'original_archive_path': ORIGINAL_ARCHIVE, 'bridge_archive_path': BRIDGE_ARCHIVE,
            'bridge_review_status': 'PASS_COMPLETE_SINGLE_CASE_REPLAY_ONLY'}


def original_validator(path, *, root):
    from assets.prepare_v5_rollout_stage0 import validate_protocol as validate_original
    return validate_original(path, root=root)


def _validate_semantics(protocol):
    expected = {'schema_version', 'experiment', 'decision', 'status', 'purpose', 'cases', 'budget',
        'counts', 'runtime_contract', 'comparison_contract', 'source_protocol', 'bridge_protocol',
        'checkpoint', 'source_sha256', 'prior_artifacts', 'prior_coverage', 'inputs_path',
        'inputs_sha256', 'optimizer_updates', 'training_authorized'}
    require(isinstance(protocol, dict) and set(protocol) == expected, 'Unexpected tail envelope fields')
    for name, value in {'schema_version': 1, 'experiment': 'E-158', 'decision': 'D-105',
            'status': 'FROZEN_BEFORE_ANY_TAIL_MODEL_EXECUTION',
            'purpose': 'five_remaining_stage0_cases_zero_update', 'cases': selected_cases(),
            'budget': BUDGET, 'counts': COUNTS, 'runtime_contract': RUNTIME_CONTRACT,
            'comparison_contract': COMPARISON_CONTRACT,
            'source_protocol': {'path': ORIGINAL_PATH, 'sha256': ORIGINAL_SHA256},
            'bridge_protocol': {'path': BRIDGE_PATH, 'sha256': BRIDGE_SHA256},
            'checkpoint': checkpoint_binding(), 'prior_artifacts': PRIOR_ARTIFACT_SHA256,
            'prior_coverage': prior_coverage(), 'inputs_path': INPUTS_PATH, 'inputs_sha256': INPUTS_SHA256,
            'optimizer_updates': 0, 'training_authorized': False}.items():
        require(exact_json(protocol[name], value), 'Tail frozen contract changed: ' + name)
    sources = protocol['source_sha256']
    require(isinstance(sources, dict) and set(sources) == set(REQUIRED_SOURCES)
            and all(valid_digest(value) for value in sources.values()), 'Tail runtime dependency coverage differs')
    require(all(sources[key] == value for key, value in PRIOR_RUNTIME_SHA256.items()),
            'Tail prior runtime identity changed')
    return protocol


def load_envelope(protocol_path):
    """Small JSON and sidecar only; no dependency, input or checkpoint reads."""
    path = Path(protocol_path).resolve()
    require(path.name == 'protocol.json', 'Expected protocol.json filename')
    require(path.stat().st_size <= 64 * 1024, 'Protocol envelope is unexpectedly large')
    sidecar = path.parent / 'protocol.sha256'
    require(sidecar.stat().st_size <= 128, 'Protocol sidecar is unexpectedly large')
    expected = sidecar.read_text(encoding='ascii').split()
    require(len(expected) == 2 and valid_digest(expected[0]) and expected[1] == 'protocol.json'
            and sha(path) == expected[0], 'Frozen tail protocol SHA256 mismatch')
    return _validate_semantics(read(path))


def validate_prior_artifacts(root):
    """Check pinned bytes and their identity chain, without rerunning science."""
    root = Path(root).resolve()
    for relative, digest in PRIOR_ARTIFACT_SHA256.items():
        require(sha(confined(root, relative)) == digest, 'Prior artifact changed: ' + relative)
    original_manifest = read(confined(root, ORIGINAL_ARCHIVE + '/results_manifest.json'))
    require(original_manifest.get('inputs_sha256_after') == INPUTS_SHA256
            and original_manifest.get('checkpoint_sha256_after') == CHECKPOINT_SHA256
            and original_manifest.get('source_files_unchanged') == 68
            and original_manifest.get('bundle_files_unchanged') == 7,
            'Original archive model/input/runtime binding differs')
    require(original_manifest.get('files', {}).get(ORIGINAL_PATH, {}).get('sha256') == ORIGINAL_SHA256,
            'Original archive protocol binding differs')
    for case in all_cases()[:3]:
        for suffix in ('.json', '.npy'):
            member = 'run/' + case['case_id'] + suffix
            relative = ORIGINAL_ARCHIVE + '/' + member
            path = confined(root, relative)
            require(exact_json(original_manifest['files'].get(member),
                    {'sha256': PRIOR_ARTIFACT_SHA256[relative], 'bytes': path.stat().st_size}),
                    'Original complete-case manifest binding differs: ' + member)
        report = read(confined(root, ORIGINAL_ARCHIVE + '/run/' + case['case_id'] + '.json'))
        require(exact_json(report.get('case'), case) and report.get('protocol_sha256') == ORIGINAL_SHA256
                and report.get('state_unchanged') is True and type(report.get('optimizer_updates')) is int
                and report['optimizer_updates'] == 0 and report.get('quality_admission') == 'NOT_EVALUATED',
                'Original completed-case report binding differs')
        array = np.load(confined(root, ORIGINAL_ARCHIVE + '/run/' + case['case_id'] + '.npy'), allow_pickle=False)
        require(array.dtype == np.float32 and array.shape == (1, 60 if case['mode'] == 'cold_start' else 40, 192)
                and np.isfinite(array).all(), 'Original completed-case array differs')
    from assets.prepare_v5_rollout_fullcase import load_envelope as load_bridge
    bridge = load_bridge(confined(root, BRIDGE_PATH))
    require(exact_json(bridge['source_sha256'], PRIOR_RUNTIME_SHA256), 'Bridge runtime identities differ')
    review = read(confined(root, BRIDGE_ARCHIVE + '/independent_review.json'))
    require(review.get('status') == 'PASS_COMPLETE_SINGLE_CASE_REPLAY_ONLY'
            and review.get('protocol_sha256') == BRIDGE_SHA256 and review.get('failures') == []
            and review.get('distinct_stage0_cases_added') == 0
            and review.get('real_stage0_coverage') == {'completed': 3, 'required': 8}
            and review.get('training_authorized') is False
            and review.get('quality_admission') == 'NOT_EVALUATED', 'Required E157 PASS bridge differs')
    manifest = read(confined(root, BRIDGE_ARCHIVE + '/results_manifest.json'))
    require(manifest.get('old_source_files_unchanged') == 68 and manifest.get('new_source_files_unchanged') == 9
            and manifest.get('original_bundle_files_unchanged') == 7
            and manifest.get('checkpoint_sha256_after') == CHECKPOINT_SHA256
            and manifest.get('protocol_sha256_after') == BRIDGE_SHA256, 'Bridge archive identity differs')
    for relative, digest in PRIOR_ARTIFACT_SHA256.items():
        prefix = BRIDGE_ARCHIVE + '/run/'
        if relative.startswith(prefix):
            member = relative[len(BRIDGE_ARCHIVE) + 1:]
            require(exact_json(manifest['files'].get(member), {'sha256': digest, 'bytes': confined(root, relative).stat().st_size}),
                    'Bridge manifest member differs: ' + member)
    result = read(confined(root, BRIDGE_ARCHIVE + '/run/result.json'))
    parent = read(confined(root, BRIDGE_ARCHIVE + '/run/parent_receipt.json'))
    require(parent.get('status') == 'WORKER_COMPLETED_REQUIRES_REVIEW' and parent.get('child_exit_code') == 0
            and result.get('status') == 'FULL_CASE_COMPLETE_REQUIRES_REVIEW'
            and parent.get('protocol_sha256') == result.get('protocol_sha256') == BRIDGE_SHA256
            and parent.get('result_sha256') == PRIOR_ARTIFACT_SHA256[BRIDGE_ARCHIVE + '/run/result.json']
            and parent.get('phase_journal_head_sha256') == result.get('phase_journal_head_sha256'),
            'Bridge parent/result identity chain differs')
    proposal = read(confined(root, BRIDGE_ARCHIVE + '/next_coverage_proposal.json'))
    require(exact_json(proposal.get('remaining_cases'), selected_cases())
            and proposal.get('source_fullcase_protocol_sha256') == BRIDGE_SHA256,
            'Original remaining-case proposal differs')


def validate_dependencies(protocol, root):
    original_path = confined(root, ORIGINAL_PATH)
    require(sha(original_path) == ORIGINAL_SHA256, 'Original E154 protocol identity differs')
    old, inputs = original_validator(original_path, root=root)
    require(exact_json(old.get('checkpoint'), checkpoint_binding()) and exact_json(old.get('cases'), all_cases())
            and old.get('inputs_sha256') == INPUTS_SHA256 and len(old.get('source_sha256', {})) == 68,
            'Original E154 model/cases/input/68-source binding differs')
    require(Path(inputs).resolve() == confined(root, INPUTS_PATH), 'Original validator returned unexpected input path')
    for relative, digest in protocol['source_sha256'].items():
        require(sha(confined(root, relative)) == digest, 'Tail runtime source changed: ' + relative)
    validate_prior_artifacts(root)
    return old, Path(inputs).resolve()


def freeze(root=ROOT, out=None):
    root = Path(root).resolve()
    out = Path(out).resolve() if out is not None else root / OUT
    require(out != root and root in out.parents, 'Preparation output must remain inside repository root')
    require(not out.exists(), 'Preserve existing protocol/output; never overwrite frozen preparation')
    bindings = {relative: sha(confined(root, relative)) for relative in REQUIRED_SOURCES}
    protocol = {'schema_version': 1, 'experiment': 'E-158', 'decision': 'D-105',
        'status': 'FROZEN_BEFORE_ANY_TAIL_MODEL_EXECUTION', 'purpose': 'five_remaining_stage0_cases_zero_update',
        'cases': selected_cases(), 'budget': copy.deepcopy(BUDGET), 'counts': copy.deepcopy(COUNTS),
        'runtime_contract': copy.deepcopy(RUNTIME_CONTRACT), 'comparison_contract': copy.deepcopy(COMPARISON_CONTRACT),
        'source_protocol': {'path': ORIGINAL_PATH, 'sha256': ORIGINAL_SHA256},
        'bridge_protocol': {'path': BRIDGE_PATH, 'sha256': BRIDGE_SHA256},
        'checkpoint': checkpoint_binding(), 'source_sha256': bindings,
        'prior_artifacts': dict(PRIOR_ARTIFACT_SHA256), 'prior_coverage': prior_coverage(),
        'inputs_path': INPUTS_PATH, 'inputs_sha256': INPUTS_SHA256, 'optimizer_updates': 0, 'training_authorized': False}
    _validate_semantics(protocol)
    validate_dependencies(protocol, root)
    out.mkdir(parents=True, exist_ok=False)
    with (out / 'protocol.json').open('x', encoding='utf-8') as stream:
        json.dump(protocol, stream, indent=2, allow_nan=False)
        stream.write('\n')
    digest = sha(out / 'protocol.json')
    with (out / 'protocol.sha256').open('x', encoding='ascii') as stream:
        stream.write(digest + '  protocol.json\n')
    return {'status': 'PREPARED_NOT_RUN', 'directory': str(out), 'protocol_sha256': digest,
            'cases': len(protocol['cases']), 'source_files': len(bindings),
            'prior_artifacts': len(PRIOR_ARTIFACT_SHA256), 'optimizer_updates': 0, 'training_authorized': False}


def validate_protocol(protocol_path, *, root=ROOT):
    path, root = Path(protocol_path).resolve(), Path(root).resolve()
    require(root in path.parents, 'Protocol must remain inside repository root')
    protocol = load_envelope(path)
    old, inputs = validate_dependencies(protocol, root)
    return protocol, old, inputs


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
        path = args.protocol if args.protocol is not None else args.root / OUT / 'protocol.json'
        protocol, _, inputs = validate_protocol(path, root=args.root)
        result = {'status': 'VALIDATED_NOT_RUN', 'cases': len(protocol['cases']),
                  'protocol_sha256': sha(path), 'inputs_path': str(inputs),
                  'optimizer_updates': 0, 'training_authorized': False}
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
