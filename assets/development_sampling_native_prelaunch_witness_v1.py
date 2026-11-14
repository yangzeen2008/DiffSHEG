"""Pure E222 preparation witness for staged E223 candidate entry points.

Verification consumes explicit metadata and raw bytes. A checked witness is
never a native capability; all current candidate authority requests refuse.
"""
from assets import development_sampling_native_admission_plan_v1 as preparation

SCHEMA = 'e223_native_prelaunch_witness_v1'
WITNESS_KIND = 'E222_CPU_PREPARATION_ONLY'
E222_PROTOCOL_PATH = 'logs/e222_native_admission_plan_20261012/protocol_v1.json'
CURRENT_CANONICAL_PATHS = {
    'bootstrap':'assets/development_sampling_native_model_init_bootstrap_v12.py',
    'parent':'assets/development_sampling_native_model_init_parent_v12.py',
    'worker':'assets/development_sampling_native_model_init_worker_v12.py',
    'admission':'assets/development_sampling_model_init_admission_v12.py',
    'monitor':'assets/development_sampling_actual_model_monitor_v12.py',
    'target':'assets/development_sampling_native_gpu_target_v12.py',
    'backend':'assets/development_sampling_source_bound_model_init_backend_v12.py',
    'driver':'assets/probe_development_sampling_native_model_init_v12.py',
    'loader':'assets/development_sampling_inference_source_loader_v13.py'}
BUNDLE_KEYS = {'witness_kind','current_candidate_bindings','legacy_retained_controls_counted_as_fresh',
    'native_protocol_issued','preparation_plan','preparation_receipt','preparation_marker',
    'preparation_raw_log','preparation_raw_stdout','protocol_binding','log_binding','stdout_binding',
    'marker_binding','source_review','source_review_binding'}


class NativePrelaunchWitnessError(ValueError):
    pass


def _require(value, message):
    if not value:
        raise NativePrelaunchWitnessError(message)


def verify_prelaunch_witness(explicit_bundle):
    """Check the old raw preparation witness, preserving its original scope.

    New candidate bindings are typed declarations. Their physical source and
    frozen-snapshot checks belong to the candidate bootstrap/CPU driver; this
    witness neither proves their execution nor counts its old fifty cases as
    current-candidate controls.
    """
    preparation._closed(explicit_bundle, BUNDLE_KEYS, 'explicit prelaunch witness bundle')
    preparation._same(explicit_bundle['witness_kind'], WITNESS_KIND, 'old preparation witness kind')
    preparation._same(explicit_bundle['legacy_retained_controls_counted_as_fresh'], 0,
        'no historical retained case counts as fresh')
    preparation._same(explicit_bundle['native_protocol_issued'], False, 'no native protocol issued')
    candidate = explicit_bundle['current_candidate_bindings']
    preparation._closed(candidate, CURRENT_CANONICAL_PATHS, 'nine current candidate declarations')
    current = {}
    for role, path in CURRENT_CANONICAL_PATHS.items():
        binding = preparation._binding(candidate[role], source=True)
        preparation._same(binding['path'], path, 'current candidate role path')
        _require(binding['bytes'] > 0, 'Nonempty declared candidate source')
        current[role] = dict(binding)
    protocol_binding = preparation._binding(explicit_bundle['protocol_binding'])
    preparation._same(protocol_binding['path'], E222_PROTOCOL_PATH, 'preserved E222 preparation protocol')
    old = preparation.verify_prelaunch_controls(
        explicit_bundle['preparation_plan'], explicit_bundle['preparation_receipt'],
        explicit_bundle['preparation_marker'], explicit_bundle['preparation_raw_log'],
        raw_stdout=explicit_bundle['preparation_raw_stdout'], protocol_binding=protocol_binding,
        log_binding=explicit_bundle['log_binding'], stdout_binding=explicit_bundle['stdout_binding'],
        marker_binding=explicit_bundle['marker_binding'], source_review=explicit_bundle['source_review'],
        source_review_binding=explicit_bundle['source_review_binding'])
    _require(type(old) is dict and old['status'] == 'CPU_METADATA_VALID_NATIVE_ACTIVATION_BLOCKED'
        and old['can_launch'] is False and old['native_authority'] is False
        and old['metadata_only'] is True and old['metadata_control_complete'] is True,
        'Checked preparation metadata remains blocked')
    return dict(schema=SCHEMA, status='E222_PREPARATION_WITNESS_CHECKED_NATIVE_BLOCKED',
        witness_kind=WITNESS_KIND, old_witness_checked=True, metadata_only=True,
        can_launch=False, native_authority=False, native_protocol_issued=False,
        capability_issued=False, registered_native_capability=False,
        current_candidate_bindings=current, candidate_bindings_declaration_checked=True,
        candidate_raw_execution_verified=False, current_candidate_controls_verified=False,
        current_candidate_fresh_tests=None, old_witness_fresh_tests=50,
        legacy_retained_controls_counted_as_fresh=0,
        preparation_protocol_binding=dict(protocol_binding),
        preparation_source_review_binding=dict(explicit_bundle['source_review_binding']),
        preparation_metadata_verification=old, full_live_call_closure_complete=False,
        real_registration_or_model_issuer_evaluated=False, scientific_completion=False,
        full_gradient_scientific_completions='0/2', training_admission='NO_GO')


def require_candidate_native_authority(result):
    """No current metadata result, including a forged dict, can issue authority."""
    raise NativePrelaunchWitnessError(
        'E223 candidate native activation is blocked: CPU preparation witness grants no native capability')


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_IO', witness_kind=WITNESS_KIND,
        metadata_only=True, can_launch=False, native_authority=False, native_protocol_issued=False,
        capability_issued=False, actors_imported=False, native_clock_constructed=False,
        native_jobs_created=0, process_launches=0, model_calls=0, gpu_queries=0,
        checkpoint_payload_read=False, sealed_outputs_read=False, scientific_completion=False,
        full_gradient_scientific_completions='0/2', training_admission='NO_GO')
