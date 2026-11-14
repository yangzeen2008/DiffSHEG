"""CPU-only contract for proposed E164 VJP path controls.

This validates a design, not an executable GPU protocol or an authorization.
It imports no numerical framework and cannot launch workers or load models.
"""
from __future__ import annotations

SCHEMA = 'rollout_vjp_path_cpu_design_v1'
STATUS = 'CPU_OBSERVED_GPU_CONTROLS_PROPOSED_NOT_EXECUTABLE'
COMPONENTS = ('gesture_pose', 'gesture_velocity', 'gesture_acceleration', 'gesture_jerk',
              'face_reconstruction', 'face_velocity', 'face_acceleration', 'face_jerk')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(value, expected, label):
    require(type(value) is int and value == expected, 'Unexpected count/budget: ' + label)


def _digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def validate_plan(plan):
    """Reject promotion, missing coverage, altered arithmetic and budget drift."""
    require(isinstance(plan, dict) and plan.get('schema') == SCHEMA, 'Unknown plan schema')
    require(plan.get('status') == STATUS and plan.get('experiment') == 'E-164', 'Invalid scope/status')
    for name in ('gpu_execution_authorized', 'training_authorized', 'accepted', 'scientific_passed',
                 'automatic_retry_or_extension', 'executable_gpu_runner_present'):
        require(plan.get(name) is False, 'Design cannot promote execution or science: ' + name)
    _integer(plan.get('optimizer_updates'), 0, 'optimizer_updates')
    require(plan.get('component_order') == list(COMPONENTS), 'Frozen component order differs')
    require(type(plan.get('coefficient')) is float and plan['coefficient'] == .125,
            'Engineering coefficient differs')
    gate = plan.get('comparison_gate', {})
    require(gate == {'atol_float32': 9.999999974752427e-7,
                     'rtol_float32': 9.999999747378752e-5,
                     'direction': 'expected=declared_reference, actual=declared_comparison',
                     'replacement_of_original_e163_gate': False}, 'Frozen tolerance/scope differs')
    coverage = plan.get('inherited_e163_coverage', {})
    _integer(coverage.get('parameters'), 552, 'parameters')
    _integer(coverage.get('coordinates'), 156042224, 'coordinates')
    _integer(coverage.get('weighted_failed_coordinates'), 154961, 'weighted_failed_coordinates')
    _integer(coverage.get('weighted_failed_parameters'), 416, 'weighted_failed_parameters')
    _integer(coverage.get('frozen_source_count'), 110, 'frozen_source_count')
    require(coverage.get('scientific_gate_status') == 'FAIL', 'E163 negative result changed')
    bindings = plan.get('input_bindings', {})
    require(isinstance(bindings, dict) and len(bindings) >= 5, 'Missing local evidence bindings')
    for path, binding in bindings.items():
        require(isinstance(path, str) and path and not path.startswith(('/', '\\'))
                and ':' not in path and '..' not in path.replace('\\', '/').split('/'), 'Unconfined path')
        require(isinstance(binding, dict) and _digest(binding.get('sha256'))
                and type(binding.get('bytes')) is int and 0 <= binding['bytes'] <= (64 << 20),
                'Invalid small bound input: ' + path)
    stages = plan.get('proposed_gpu_stages')
    require(isinstance(stages, list) and [s.get('id') for s in stages] == ['G0', 'G1'],
            'Unexpected GPU stage inventory')
    expected = (
        {'field_calls': 0, 'output_vjps': 10, 'parameter_vjps': 0, 'wall_seconds': 120,
         'host_rss_bytes': 2 << 30, 'cuda_allocated_bytes': 1 << 30,
         'physical_gpu_memory_bytes': 2 << 30, 'export_bytes': 16 << 20},
        {'field_calls': 4000, 'output_vjps': 0, 'parameter_vjps': 4, 'wall_seconds': 600,
         'host_rss_bytes': 16 << 30, 'cuda_allocated_bytes': 8 << 30,
         'physical_gpu_memory_bytes': 10 << 30, 'export_bytes': 3 << 30},
    )
    for stage, budget in zip(stages, expected):
        require(stage.get('status') == 'PROPOSED_NOT_EXECUTED' and stage.get('automatic_start') is False,
                'GPU stage cannot start from CPU validation')
        require(stage.get('budget') == budget, 'GPU design budget differs: ' + stage['id'])
        require(all(type(v) is int for v in stage['budget'].values()), 'Budget integers cannot be booleans')
        require(stage.get('cost_is_measured') is False, 'Proposed limits are not measured costs')
    g0, g1 = stages
    require(g0.get('output_shape') == [1, 60, 192] and g0.get('model_loaded') is False,
            'G0 is saved-output-only')
    require(g1.get('mode') == 'cold_start' and g1.get('rk4_steps') == 50,
            'G1 complete cold RK4/50 required')
    _integer(g1.get('forward_calls'), 800, 'G1 forward_calls')
    _integer(g1.get('maximum_recompute_calls_per_parameter_vjp'), 800, 'G1 VJP recompute calls')
    require(g1['budget']['field_calls'] == g1['forward_calls'] +
            g1['budget']['parameter_vjps'] * g1['maximum_recompute_calls_per_parameter_vjp'],
            'G1 call arithmetic inconsistent')
    require(g1.get('physical_parameter_maps') == 4 and
            g1.get('raw_float32_payload_bytes') == 4 * 156042224 * 4,
            'G1 export accounting differs')
    require(g1['raw_float32_payload_bytes'] + (128 << 20) <= g1['budget']['export_bytes'],
            'G1 raw maps plus reserve exceed export limit')
    require(g1.get('prerequisite') == 'BOUND_G0_ARTIFACT_AND_MATCHED_TARGET_PREFLIGHT',
            'G1 must consume bound G0 evidence')
    cotangent = g1.get('native_incoming_cotangent_observation', {})
    require(cotangent == {'hook_returns_none': True, 'captures_per_native_vjp': 1,
                          'native_repeat_bitwise_required': True,
                          'native_vs_g0_combined_sha_required': True,
                          'shape': [1, 60, 192], 'dtype': 'float32',
                          'same_device_required': True, 'finite_required': True, 'read_only': True,
                          'extra_parameter_vjps': 0, 'extra_field_calls': 0,
                          'failure_blocks_upstream_attribution': True},
            'Missing native incoming cotangent observation')
    for field in ('repeat_parameters_full_coverage_required', 'repeat_parameter_bitwise_required_for_attribution',
                  'native_injected_full_coverage_required',
                  'comparison_failures_block_attribution'):
        require(g1.get(field) is True, 'Missing full-parameter causal control: ' + field)
    require(g1.get('optimizer_instantiated') is False and g1.get('original_cfm_branch_executed') is False,
            'Path isolation does not include Adam or a CFM update/gradient')
    lifecycle = plan.get('required_future_executor_controls', {})
    required = ('strict_source_and_checkpoint_identity', 'owned_process_hard_deadline',
                'owned_process_identity_and_cleanup', 'sticky_resource_stop', 'no_export_after_resource_stop',
                'primary_error_preserved', 'parameter_rng_buffer_identity_before_after',
                'target_gpu_preflight_required', 'all_parameter_coordinate_coverage',
                'none_zero_missing_topology_distinct', 'no_automatic_kernel_flag_change')
    require(all(lifecycle.get(name) is True for name in required), 'Missing future executor control')
    require(plan.get('coverage_claim') == 'CPU_LAYOUT_AND_OUTPUT_COTANGENT_ONLY_NOT_GPU_EQUIVALENCE',
            'CPU observations cannot promote GPU coverage')
    require(plan.get('unique_operator_root_cause') == 'UNKNOWN', 'Operator attribution remains unresolved')
    return {'valid': True, 'scope': 'CPU_DESIGN_CONTRACT_ONLY', 'gpu_execution_authorized': False,
            'scientific_passed': False, 'optimizer_updates': 0}
