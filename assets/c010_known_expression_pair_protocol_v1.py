"""CPU-only preparation and offline contracts. This module has no GPU entry point."""
from pathlib import Path
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parents[1]
OLD_PLAN = 'logs/e580_matched_pilot_bank_and_driver_20261020/paired_pilot_launch_plan_v3.json'
OLD_GPU = 'logs/e580_matched_recipe_pilot_retry1_20261020/GPU_result_v1.json'
SEEDS = (144123, 244123)
GROUPS = ('left_arm', 'right_arm', 'left_fingers', 'right_fingers')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads((ROOT / path).read_text('utf8'))


def binding(path):
    file = ROOT / path
    digest = hashlib.sha256()
    with file.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return dict(path=path, bytes=file.stat().st_size, sha256=digest.hexdigest())


def check(expected):
    require(binding(expected['path']) == expected, 'Input binding changed: ' + expected['path'])


def capture_contract(arrays):
    """Validate committed ownership, without evaluating quality or loading a model."""
    import numpy as np
    keys = {'committed'} | {f'{kind}_{i}' for kind in ('window', 'prefix', 'mask') for i in range(4)}
    require(set(arrays) == keys, 'Exactly 13 capture arrays required')
    require(arrays['committed'].shape == (8, 60, 192), 'Original batch/committed layout')
    for key, value in arrays.items():
        require(value.shape == ((8, 60, 192) if key == 'committed' else (8, 34, 192)), 'Capture shape')
        require(value.dtype == (np.dtype('bool') if key.startswith('mask_') else np.dtype('float32')), 'Capture dtype')
        require(np.isfinite(value).all(), 'Finite capture')
    for i in range(4):
        window, prefix, mask = (arrays[f'{kind}_{i}'] for kind in ('window', 'prefix', 'mask'))
        expected = np.zeros_like(mask)
        if i:
            expected[:, :20] = True
            require(np.array_equal(prefix[:, :20], arrays[f'window_{i-1}'][:, 10:30]), 'Own generated history')
        require(np.array_equal(mask, expected), 'Original known-mask ownership')
        require(not np.any(prefix[:, 20:] if i else prefix), 'No hidden future in prefix')
        require(window[mask].tobytes() == prefix[mask].tobytes(), 'Known coordinates bitwise preserved')
    committed = np.concatenate([arrays['window_0'][:, :30]] + [arrays[f'window_{i}'][:, 20:30] for i in range(1, 4)], axis=1)
    require(committed.tobytes() == arrays['committed'].tobytes(), 'Commit exact original slices')
    return dict(arrays=13, batch=8, windows=4, committed_frames=60, own_history=True)


def pair_capture_contract(baseline, candidate):
    capture_contract(baseline)
    capture_contract(candidate)
    require(baseline['window_0'].tobytes() == candidate['window_0'].tobytes(), 'Cold window must remain bitwise identical')
    for key in baseline:
        if key.startswith('mask_'):
            require(baseline[key].tobytes() == candidate[key].tobytes(), 'Mask equality')
        else:
            require(baseline[key][..., 141:].tobytes() == candidate[key][..., 141:].tobytes(), 'Actual expression output/history identity')
    # Gesture histories may differ after the first changed free window. Never force
    # candidate history back to baseline, or call that a closed-loop comparison.
    return dict(cold_window_bitwise_equal=True, expression_arrays_bitwise_equal=True,
                independent_own_history=True)


def compare_scores(pairs):
    """Reuse the existing 173-coordinate zero-tolerance Pareto screen; no total score."""
    from assets.experimental_rollout_pair_quality_v1 import compare_case, profile
    require(len(pairs) == 16, 'All 8 sources x 2 seeds required')
    keys, rows = set(), []
    for a, b in pairs:
        key = (a['source_index'], a['seed'])
        require(key not in keys and key[0] in range(8) and key[1] in SEEDS, 'Unique frozen source/seed')
        keys.add(key)
        for field in ('clip', 'source_index', 'seed', 'source_role', 'step', 'recipe', 'definition', 'support'):
            require(a[field] == b[field], 'Score pairing mismatch: ' + field)
        require(a['recipe'] == 'x0' and a['step'] == 240 and a['source_role'] == 'EXPOSED_DEVELOPMENT', 'Same x0 pilot endpoint')
        for score in (a, b):
            require(len(score['native173']) == 173 and profile(score['original_metrics']) == score['native173'], 'Unmodified native173 schema/values')
            require(set(score['activity_log_distance']) == set(GROUPS), 'All activity groups required')
            for field in ('pose_RMS_radians', 'face_RMSE_coefficients'):
                require(type(score[field]) in (int, float) and math.isfinite(score[field]) and score[field] >= 0, 'Finite physical summary')
        require(a['face_RMSE_coefficients'] == b['face_RMSE_coefficients'], 'Actual face metric identity')
        comparison = compare_case(a['original_metrics'], b['original_metrics'])
        activity, unresolved = {}, []
        for group in GROUPS:
            av, bv = a['activity_log_distance'][group], b['activity_log_distance'][group]
            if av is None or bv is None:
                unresolved.append(group)
            else:
                require(all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in (av, bv)), 'Finite activity distance')
                activity[group] = bv - av
        rows.append(dict(source_index=key[0], seed=key[1], clip=a['clip'],
                         native173=comparison, activity_distance_difference=activity,
                         unresolved_activity=unresolved,
                         pose_difference=b['pose_RMS_radians']-a['pose_RMS_radians']))
    regressions = sum(row['native173']['regression_count'] for row in rows)
    activity_regressions = sum(v > 0 for row in rows for v in row['activity_distance_difference'].values())
    unresolved = sum(len(row['unresolved_activity']) for row in rows)
    pose_difference = math.fsum(row['pose_difference'] for row in rows) / 16
    continuity = sum(row['native173']['continuity_improvements'] for row in rows)
    status = ('UNRESOLVED_ACTIVITY_NO_POSITIVE_DECISION' if unresolved else
              'REGRESSION_STOP' if regressions or activity_regressions else
              'DIRECTION_WORTH_REVIEW_NO_PROMOTION' if pose_difference < 0 and continuity > 0 else
              'NO_JOINT_IMPROVEMENT_STOP')
    return dict(status=status, rows=rows, native173_regressions=regressions,
                activity_regressions=activity_regressions, unresolved_activity=unresolved,
                mean_pose_difference=pose_difference, continuity_improvements=continuity,
                comparison_tolerance=0, no_composite=True, quality_admission='NOT_EVALUATED',
                automatic_training=False, automatic_promotion=False)


def build_protocol():
    old = read(OLD_PLAN)
    for item in old['source_bindings']:
        check(item)
    gpu = read(OLD_GPU)
    arm = next(a for a in gpu['arms'] if a['recipe'] == 'x0')
    require(arm['updates'] == 240 and arm['no_optimizer_checkpoint'], 'Fixed terminal x0 checkpoint')
    check(arm['model_only_state'])  # Bytes only: never deserialize .pt in preparation.
    definitions = [b for b in old['variant_bindings'] if 'pilot_x0_definition_' in b['path']]
    require(len(definitions) == 1, 'One frozen x0 configuration')
    for item in definitions + [old[k] for k in ('selection_binding', 'environment_binding', 'platform_binding', 'primitive_topology_binding')]:
        check(item)
    for role in ('monitor_generation', 'monitor_scoring'):
        check(old['banks'][role])
    selection = [r for r in read(old['selection_binding']['path'])['source_selection'] if r['role'] == 'development_monitor']
    require(len(selection) == 8, 'Original source order')
    evaluations = [r for r in gpu['evaluations'] if r['recipe'] == 'x0' and r['step'] == 240]
    require(sorted(r['seed'] for r in evaluations) == list(SEEDS), 'Both original generation seeds')
    for row in evaluations:
        require(row['model_hash'] == arm['final_hash'] and row['counts']['forward_network_calls'] == 800, 'Original checkpoint/call identity')
        check(row['binding'])
    scores = []
    for seed in SEEDS:
        for source in range(8):
            scores.append(binding(f'logs/e580_matched_recipe_pilot_retry1_20261020/CPU_review_continuation_v1/x0_step240_seed{seed}_source{source}_score_v1.json'))
    sources = [binding(p) for p in (
        'assets/c010_known_expression_pair_protocol_v1.py',
        'assets/check_c010_known_expression_pair_preparation_v1.py',
        'assets/c010_known_expression_input_ablation_v1.py',
        'assets/e582_expression_input_ablation_v1.py',
        'assets/e580_paired_recipe_gpu_worker_v2.py',
        'assets/e580_paired_recipe_score_worker_v3.py',
        'assets/e580_paired_recipe_owned_v2.py',
        'assets/experimental_rollout_pair_quality_v1.py',
        'assets/saved_output_proxy_e433_v1.py',
        'utils/rollout_stage0.py', 'models/transformer.py', 'models/flow_matching.py',
        'utils/window_stitching.py', 'utils/prefix_conditioning.py', 'utils/rollout_objectives.py')]
    return dict(
        status='CPU_PROTOCOL_PREPARED_NOT_A_GPU_LAUNCHER', version=1,
        question='Does known-region expression-to-gesture input impose extra gesture cost at this fixed x0 checkpoint?',
        checkpoint=arm['model_only_state'], expected_state_hash=arm['final_hash'],
        expected_buffer_hash=evaluations[0]['buffer_hash'], configuration=definitions[0],
        old_plan_binding=binding(OLD_PLAN), old_GPU_result_binding=binding(OLD_GPU),
        prior_source_bindings_verified=len(old['source_bindings']), source_bindings=sources,
        environment_binding=old['environment_binding'], platform_binding=old['platform_binding'],
        selection_binding=old['selection_binding'], sources=selection,
        banks={role: old['banks'][role] for role in ('monitor_generation', 'monitor_scoring')},
        generation_bank_allowlist=['aud_feat', 'pretrain_aud_feat', 'id', 'indices', 'aa_mean', 'aa_std', 'face_mean', 'face_std'],
        generation_forbidden=['monitor_scoring bank', 'training bank', 'raw data', 'GT motion', 'sealed/holdout', 'trainer', 'optimizer'],
        baseline_captures=evaluations, baseline_scores=scores,
        intervention=dict(adapter=sources[2], routes=['enabled', 'suppress_known'],
                          changed='Only detached expr_cond at expression_y outpainting_mask coordinates before concat',
                          preserve=['unknown expression features', 'history state and projection', 'audio', 'expression branch', 'weights', 'detach', 'sampler', 'noise', 'rotations']),
        schedule=[dict(route=route, seed=seed, batch_shape=[8, 34, 192], source_order=list(range(8)),
                       windows=4, field_calls=800, branch='cold_start', mode='normal', own_history=True)
                  for route in ('enabled', 'suppress_known') for seed in SEEDS],
        baseline_gate='Both enabled rollouts must match all 13 archived arrays byte-for-byte BEFORE any suppress_known call',
        runtime_gates=['exact checkpoint state/buffer hashes before and after every rollout',
                       'no grad graph, backward, optimizer, trainer or weight export',
                       '800 real full-network calls per rollout; total exactly 3200 on success',
                       'each branch consumes its own generated history; exact original masks and commit slices',
                       'candidate cold window and all expression capture arrays bitwise equal to enabled',
                       'runtime environment and all bindings revalidated before Torch/model import'],
        scoring=dict(native_count=173, physical_count=5985, cases=32, baseline_reuse_cases=16,
                     new_candidate_cases=16, reuse_baseline_only_after_exact_raw_replay=True,
                     existing_worker_source=sources[5], topology_binding=old['primitive_topology_binding'],
                     independent_absolute_tolerance=old['independent_metric_absolute_tolerance'],
                     independent_relative_tolerance=old['independent_metric_relative_tolerance'],
                     numerical_resolution_floor=old['numerical_resolution_floor'],
                     rule='Existing per-case 173-coordinate zero-tolerance Pareto screen plus all four activity distances. Any regression stops. Positive direction requires lower mean pose RMS and at least one continuity improvement, without any regression or unresolved activity.',
                     aggregation='Report all 16 pairs and source means over both seeds, each group/seam/interior/local/full; no independent N=16 claim',
                     derivative_note='component_mse derivatives measure GT error, not self-jitter; no claim that low jerk alone is natural',
                     quality_admission='NOT_EVALUATED', promotion=False),
        proposed_budget=dict(owner_seconds=1440, GPU_seconds=900, CPU_scoring_seconds=480,
                             cleanup_reserve_seconds=60, full_network_call_cap=3200,
                             optimizer_update_cap=0, backward_cap=0, model_instances=1,
                             host_RSS_bytes=8 << 30, GPU_allocated_bytes=6 << 30,
                             GPU_reserved_bytes=8 << 30, required_free_GPU_bytes=9 << 30,
                             export_bytes=128 << 20, checkpoint_exports=0,
                             basis=dict(prior_mixed_training_and_inference_seconds=gpu['seconds'],
                                        prior_full_network_calls=gpu['counts']['forwards'],
                                        note='Ceiling only; mixed prior runtime is not a per-inference timing estimate or a runtime acceptance test')),
        lifecycle=dict(reuse_owner='assets/e580_paired_recipe_owned_v2.py',
                       reuse_native_factory=read(old['environment_binding']['path'])['phase_job_factory_source']['binding'],
                       STOP='new run namespace/STOP.json; owner watchdog and per-field cooperative checks',
                       failure='Stop owned worker, close owned process/job handles, preserve partial captures/error receipt; never score partial coverage as success',
                       final_success_requires='worker exit, empty owned job, closed handles, actual counts, bounds and input hashes read back',
                       automatic_retry=False, automatic_followup=False,
                       native_integration_tested_this_turn=False),
        not_ready=['new inference-only worker/owned dispatch integration', 'separate CPU scorer binding to new outputs', 'STOP/deadline/cleanup acceptance of that exact entry'],
        model_loaded=False, model_forwards=0, GPU_calls=0, optimizer_updates=0,
        GPU_execution_ready=False, automatic_launch=False, training_allowed=False,
        scope='Exposed development sensitivity only. Failure closes this candidate, no gain/length/source/seed sweep; no default or manuscript change.')
