"""CPU-only candidate phase allocation for a future canonical init protocol.

This file describes observation placement. It imports no actor, reads no file,
executes no callback, and cannot issue a model or native capability. E212 actors
remain unchanged. The four replaced E212 phase names are used, not unused.
"""
from __future__ import annotations

SCHEMA = 'development_sampling_model_init_phase_plan_v1'
STATUS = 'CPU_ONLY_PHASE_PLAN_NOT_INSTALLED'
E212_PHASE_NAMES = (
    'worker_ready', 'material_capture', 'material_recheck_before_init', 'material_recheck_after_init',
    'model_material_read', 'framework_enable', 'torch_import', 'bank_decode', 'nvml_target', 'target_verify',
    'inference_source_import', 'encoder_construct', 'checkpoint_load', 'model_cuda_transfer',
    'checkpoint_encoder_hash', 'model_construct', 'model_state_load', 'backend_initialized',
    'backend_cleanup', 'entry_retire', 'query_close', 'terminal_raw_recheck',
)
PHASE_REPLACEMENTS = (
    ('framework_enable', 'model_cuda_postcheck'),
    ('nvml_target', 'model_state_dict_snapshot'),
    ('model_construct', 'model_state_tensor_hash'),
    ('terminal_raw_recheck', 'model_terminal_state_hash'),
)
PHASE_NAMES = (
    'worker_ready', 'material_capture', 'material_recheck_before_init', 'material_recheck_after_init',
    'model_material_read', 'model_cuda_postcheck', 'torch_import', 'bank_decode', 'model_state_dict_snapshot',
    'target_verify', 'inference_source_import', 'encoder_construct', 'checkpoint_load', 'model_cuda_transfer',
    'checkpoint_encoder_hash', 'model_state_tensor_hash', 'model_state_load', 'backend_initialized',
    'backend_cleanup', 'entry_retire', 'query_close', 'model_terminal_state_hash',
)
PHASE_STAGES = ('BEFORE', 'AFTER')
PHASE_EVENT_CAP = 44
PHASE_LINE_CAP_BYTES = 2048
CANONICAL_MIGRATIONS = (
    ('assets/development_sampling_native_model_init_bootstrap_v9.py',
     'assets/development_sampling_native_model_init_bootstrap_v10.py', 'phase whitelist and fixed closure'),
    ('assets/development_sampling_native_model_init_parent_v9.py',
     'assets/development_sampling_native_model_init_parent_v10.py', 'canonical bootstrap and worker identities'),
    ('assets/development_sampling_native_model_init_worker_v9.py',
     'assets/development_sampling_native_model_init_worker_v10.py', 'canonical imports and two removed phase pairs'),
    ('assets/development_sampling_model_init_admission_v9.py',
     'assets/development_sampling_model_init_admission_v10.py', 'same typed capability and canonical imports'),
    ('assets/development_sampling_actual_model_monitor_v9.py',
     'assets/development_sampling_actual_model_monitor_v10.py', 'explicit observation scope and CUDA postcheck phases'),
    ('assets/development_sampling_native_gpu_target_v9.py',
     'assets/development_sampling_native_gpu_target_v10.py', 'same target gates and canonical imports'),
    ('assets/development_sampling_source_bound_model_init_backend_v9.py',
     'assets/development_sampling_source_bound_model_init_backend_v10.py', 'two explicit state_hash caller scopes'),
    ('assets/development_sampling_inference_source_loader_v10.py',
     'assets/development_sampling_inference_source_loader_v11.py', 'same inference source closure and canonical identities'),
    ('assets/probe_development_sampling_native_model_init_v9.py',
     'assets/probe_development_sampling_native_model_init_v10.py', 'fresh protocol and bindings; no E212 authority reuse'),
)
UNCHANGED_GATES = (
    'original 240-second inclusive initialization horizon',
    'original 900-second owner horizon',
    'original 270-second outer controller horizon',
    'both original 2-second cleanup horizons',
    'typed original STOP and sticky original first failure',
    'canonical process birth/image/argv, Job ownership and RSS checks',
    'all existing admission, outer action and state_hash before/after checks',
    'one complete native check at every unchanged tensor-hash callback',
    'all original raw material/source/runtime custody and terminal raw recheck',
    'same strict state load, readonly/eval, CUDA transfer and zero-forward hook',
    'same two state_hash calls and same tensor/hash byte operations',
    'same owned initialization proxy, original cleanup and no automatic retry',
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _exact_value(actual, expected):
    """Compare plain data with exact types, including bool versus int."""
    if type(actual) is not type(expected):
        return False
    if type(expected) is dict:
        return set(actual) == set(expected) and all(
            _exact_value(actual[key], expected[key]) for key in expected)
    if type(expected) is list:
        return len(actual) == len(expected) and all(
            _exact_value(left, right) for left, right in zip(actual, expected))
    return actual == expected


def phase_contract():
    """Fresh metadata; this does not install an emitter or write to fd 2."""
    return dict(schema='e213_candidate_native_worker_phase_v1', names=sorted(PHASE_NAMES),
        stages=list(PHASE_STAGES), maximum_events=PHASE_EVENT_CAP, line_cap_bytes=PHASE_LINE_CAP_BYTES,
        output_fd=2, unbuffered_fd_write=True, fsync_claimed=False,
        observation_only=True, actual_authority=False, installed=False,
        duplicate_behavior='RETURN_ORIGINAL_EVENT_WITHOUT_SAMPLING_OR_IO',
        errors_behavior='SAVE_FAILURE_WITHOUT_BLOCKING_CLEANUP',
        native_birth_freshly_requeried=False)


def validate_phase_request(name, stage):
    _require(type(name) is str and name in PHASE_NAMES
        and type(stage) is str and stage in PHASE_STAGES, 'Exact candidate observation phase')
    return name, stage


def phase_plan():
    """Return a new, mutable plain-data copy of the complete candidate plan."""
    replacements = []
    old_sites = {
        'framework_enable': 'worker.main around boot.enable_frameworks(entry)',
        'nvml_target': "ActualModelMonitor._ACTION_PHASES['physical_target_query']",
        'model_construct': "ActualModelMonitor._ACTION_PHASES['diffusion_construct']",
        'terminal_raw_recheck': 'worker.main around entry.recheck_inputs()',
    }
    for old_name, new_name in PHASE_REPLACEMENTS:
        replacements.append(dict(old_phase=old_name, new_phase=new_name, old_phase_used_in_e212=True,
            old_emission_site=old_sites[old_name], remove_only_old_phase_emission=True,
            operation_and_existing_gates_retained=True, separate_old_phase_timing_lost=True))
    return dict(schema=SCHEMA, status=STATUS, baseline_evidence='E212', installed=False,
        io_calls=0, file_reads=0, output_written=False, model_calls=0, native_calls=0,
        framework_imported=False, actual_authority=False, model_init_authorized=False,
        sampling_authorized=False, training_authorized=False, scientific_completion=False,
        gradient_recheck_completed=False, cost_comparison_completed=False,
        baseline_phase_names=sorted(E212_PHASE_NAMES), candidate_contract=phase_contract(),
        phase_replacements=replacements, unused_old_names=[],
        retained_old_phase_names=sorted(set(E212_PHASE_NAMES) - {old for old, unused in PHASE_REPLACEMENTS}),
        fixed_limits=dict(phase_names=22, phase_events=44, phase_line_bytes=2048,
            native_init_seconds=240, owner_seconds=900, outer_seconds=270,
            cleanup_horizons_seconds=[2, 2], model_forward_calls=0, optimizer_updates=0),
        unchanged_gates=list(UNCHANGED_GATES),
        observation_scope=dict(first='loaded_model', second='terminal_model',
            explicit_callers_required=True, inferred_ordinal_forbidden=True,
            implicit_native_or_model_execution=False, new_runtime_gate_calls=0,
            first_caller='SourceBoundModelInitBackend.initialize_encoder_state: self.state_hash()',
            second_caller='_initialization_facts: core.state_hash()',
            first_proposed_call="self.state_hash(observation_scope='loaded_model')",
            second_proposed_call="core.state_hash(observation_scope='terminal_model')",
            proxy='development_sampling_full_backend_v2._InitializationMonitor.__getattr__',
            proxy_kept=True, proxy_rebind_or_resource_closure_change=False,
            action_labels_unchanged=True, monitor_action_keyword='phase_scope',
            scope_selects_observations_only=True),
        placements=[
            dict(phase='model_cuda_postcheck', kind='EXISTING_GATE_PAIR', scope='loaded_model',
                source='assets/development_sampling_actual_model_monitor_v9.py', function='ActualModelMonitor.action',
                only_action_label='model_cuda_transfer',
                before="after phase('model_cuda_transfer', AFTER), immediately before self.check(label+':after')",
                after="immediately after existing self.check(label+':after') returns",
                includes_existing_post_action_check=True, adds_operation_or_gate=False,
                after_proves='existing CUDA action postcheck returned; its observed checks passed',
                after_does_not_prove=['GPU asynchronous work fully settled', 'state_hash called', 'complete model initialized'],
                failure_effect='existing sticky first failure; AFTER absent if postcheck raises'),
            dict(phase='model_state_dict_snapshot', kind='EXISTING_ACTION_PAIR', scope='loaded_model',
                source='assets/development_sampling_source_bound_model_init_backend_v9.py',
                function='SourceBoundModelInitBackend.state_hash', only_action_label='model_state_dict_snapshot',
                before='after existing action precheck, immediately before self.model.state_dict()',
                after='after existing state_dict operation returns, before existing action postcheck',
                includes_existing_post_action_check=False, adds_operation_or_gate=False,
                after_proves='first state_dict operation returned',
                after_does_not_prove=['snapshot postcheck passed', 'tensor hash returned', 'complete model initialized'],
                failure_effect='operation or precheck failure prevents AFTER; postcheck failure may coexist with AFTER'),
            dict(phase='model_state_tensor_hash', kind='EXISTING_ACTION_PAIR', scope='loaded_model',
                source='assets/development_sampling_source_bound_model_init_backend_v9.py',
                function='SourceBoundModelInitBackend.state_hash', only_action_label='model_state_tensor_hash',
                before='after existing action precheck, immediately before frozen.nested_tensor_hash(state, self.torch, check=...)',
                after='after existing nested_tensor_hash returns, before existing action postcheck',
                includes_existing_post_action_check=False, adds_operation_or_gate=False,
                after_proves='first complete model tensor hash operation returned with its unchanged interior callbacks',
                after_does_not_prove=['hash action postcheck passed', 'state_hash_after check passed', 'hash equals original encoder',
                    'terminal repeated hash returned', 'complete model initialized'],
                failure_effect='operation, callback or precheck failure prevents AFTER; postcheck failure may coexist with AFTER'),
            dict(phase='model_terminal_state_hash', kind='SECOND_EXISTING_HASH_CALL_PAIR', scope='terminal_model',
                source='assets/development_sampling_source_bound_model_init_backend_v9.py', function='_initialization_facts',
                only_action_label=None,
                before="immediately before existing core.state_hash(observation_scope='terminal_model')",
                after='immediately after that same state_hash returns, before its existing encoder equality assertion',
                includes_existing_post_action_check=True, adds_operation_or_gate=False,
                after_proves='second state_hash returned including both unchanged action postchecks and state_hash_after check',
                after_does_not_prove=['terminal hash equals original encoder', 'terminal parameter/bank metadata passed',
                    'model_init_terminal_original_owner check passed', 'complete model initialized'],
                failure_effect='AFTER absent when any internal operation, callback or existing check raises'),
        ],
        sequences=dict(
            cuda_action_baseline=['action_before_check', 'MODEL_INIT_ONLY_capability_check',
                'model_cuda_transfer:BEFORE', 'original_model_to', 'model_cuda_transfer:AFTER', 'action_after_check', 'return'],
            cuda_action_candidate=['action_before_check', 'MODEL_INIT_ONLY_capability_check',
                'model_cuda_transfer:BEFORE', 'original_model_to', 'model_cuda_transfer:AFTER',
                'model_cuda_postcheck:BEFORE', 'action_after_check', 'model_cuda_postcheck:AFTER', 'return'],
            loaded_state_hash_candidate=['state_hash_before_check', 'snapshot_action_before_check',
                'model_state_dict_snapshot:BEFORE', 'original_model_state_dict', 'model_state_dict_snapshot:AFTER',
                'snapshot_action_after_check', 'hash_action_before_check', 'model_state_tensor_hash:BEFORE',
                'original_nested_tensor_hash_and_all_callbacks', 'model_state_tensor_hash:AFTER',
                'hash_action_after_check', 'state_hash_after_check', 'return_hash'],
            terminal_state_hash_candidate=['model_terminal_state_hash:BEFORE', 'state_hash_before_check',
                'snapshot_action_before_check', 'original_model_state_dict', 'snapshot_action_after_check',
                'hash_action_before_check', 'original_nested_tensor_hash_and_all_callbacks', 'hash_action_after_check',
                'state_hash_after_check', 'return_hash', 'model_terminal_state_hash:AFTER', 'original_encoder_equality_assertion']),
        duplicate_event_policy=dict(original_duplicate_behavior_retained=True,
            loaded_snapshot_and_tensor_phase_emissions=1, terminal_snapshot_and_tensor_phase_emissions=0,
            terminal_composite_phase_emissions=1, first_events_never_reused_as_second_evidence=True,
            phase_only_unique_name_stage_pairs=44, new_event_cap=False,
            second_hash_removed=False, cached_hash_result_reused=False),
        after_semantics=dict(action_after='operation returned before the original action postcheck',
            postcheck_after='existing action postcheck returned',
            terminal_hash_after='second state_hash call returned before caller encoder equality and terminal checks',
            missing_after_is_exact_failure_location=False, before_after_is_continuous_enforcement=False,
            after_is_complete_model_certificate=False, no_new_cuda_synchronize=True),
        canonical_migrations=[dict(current=old, candidate=new, review_scope=why,
            current_file_immutable=True, candidate_file_created=False) for old, new, why in CANONICAL_MIGRATIONS],
        future_protocol_requirements=[
            'new exact canonical source closure, actor references, source identities and namespace',
            'fresh protocol with unchanged caps and full source/history/runtime custody',
            'explicit two hash callers and fail-closed exact phase scope validation',
            'CPU source/ordering/failure/duplicate/canonical controls before any native attempt',
            'independent frozen source review before any native attempt',
            'separate explicit bounded native execution decision; this CPU plan issues no capability',
        ],
        current_e212_actors_modified=False, canonical_wiring_implemented=False,
        full_native_execution_ready=False, actual_timing_measured=False,
        separate_old_phase_timings_preserved=False, observation_tradeoff_disclosed=True)


def validate_phase_plan(plan):
    """Fail closed on any mutation; this accepts data and never runs the plan."""
    _require(type(plan) is dict and _exact_value(plan, phase_plan()), 'Exact CPU-only phase plan')
    _require(len(PHASE_NAMES) == len(set(PHASE_NAMES)) == 22
        and len(E212_PHASE_NAMES) == len(set(E212_PHASE_NAMES)) == 22
        and PHASE_EVENT_CAP == len(PHASE_NAMES) * len(PHASE_STAGES)
        and PHASE_LINE_CAP_BYTES == 2048, 'Unchanged 22/44/2048 observation caps')
    removed = {old for old, unused in PHASE_REPLACEMENTS}
    added = {new for unused, new in PHASE_REPLACEMENTS}
    _require(len(removed) == len(added) == 4 and removed <= set(E212_PHASE_NAMES)
        and not added & set(E212_PHASE_NAMES)
        and set(PHASE_NAMES) == (set(E212_PHASE_NAMES) - removed) | added,
        'Exactly four used E212 observations replaced; operations and gates remain')
    return True


def describe():
    return dict(schema=SCHEMA, status=STATUS, io_calls=0, file_reads=0, output_written=False,
        model_calls=0, native_calls=0, framework_imported=False,
        actual_authority=False, model_init_authorized=False, sampling_authorized=False,
        training_authorized=False, scientific_completion=False,
        gradient_recheck_completed=False, cost_comparison_completed=False,
        current_e212_actors_modified=False, canonical_wiring_implemented=False,
        full_native_execution_ready=False, actual_timing_measured=False,
        phase_names=22, phase_events=44, phase_line_bytes=2048,
        used_old_phase_slots_replaced=4, unused_old_phase_slots_replaced=0,
        second_state_hash_kept=True, before_after_gate_order_kept=True,
        separate_old_phase_timings_preserved=False)
