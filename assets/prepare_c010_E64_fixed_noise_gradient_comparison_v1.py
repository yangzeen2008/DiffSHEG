"""Read original ES receipts and freeze one disabled fixed-state comparison.

No model/data reader, optimizer, gradient calculation or execution entrypoint.
"""
from collections import Counter
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.c010_es_owned_process import bounded_json, file_binding, require
OUT = ROOT/'logs/c010_E64_fixed_noise_gradient_comparison_design_20261027'
E32 = ROOT/'logs/c010_E32_authorized_single_20261026T060759Z'
PREFIX = ROOT/'logs/c010_CE64_E_recovery_authorized_single_20261026T151445Z'
E64 = ROOT/'logs/c010_CE64_E59_suffix_authorized_single_20261026T184808Z'


def read(path):
    path = Path(path)
    require(path.stat().st_size < 8 << 20, 'Bounded existing metadata only')
    return json.loads(path.read_text('utf8'))


def main():
    started = time.monotonic()
    require(not OUT.exists(), 'Exclusive fixed-state noise comparison design')
    sections = [(E32, 'enabled_learning_protocol_v2.json', 'learning_actual', 1, 32),
                (PREFIX, 'enabled_protocol_v1.json', 'actual_run/E', 33, 59),
                (E64, 'enabled_protocol_v1.json', 'actual_run/E', 60, 64)]
    protocols = [read(folder/filename) for folder, filename, _, _, _ in sections]
    source_rows = protocols[0]['data']['train']
    require(all(p['data']['train'] == source_rows for p in protocols), 'Same original four train sources')
    accepted_prefix = read(PREFIX/'deadline_prefix_CPU_audit_v1/result_v1.json')
    require(accepted_prefix['accepted_reuse'] and accepted_prefix['last_saved_absolute_step'] == 59
            and accepted_prefix['returned_and_saved_new_updates'] == 27, 'Use accepted27 steps, not interrupted60')
    require((E32/'learning_actual/completion_v1.json').exists(), 'Accepted original32 completion')
    final = read(E64/'actual_run/generation_result_v1.json')
    require(final['failure'] is None and final['updates'] == 5 and final['absolute_steps']['E'] == 64,
            'Actual final five updates completed')
    paths = [Path(__file__), E32/'learning_actual/completion_v1.json',
             PREFIX/'deadline_prefix_CPU_audit_v1/result_v1.json', E64/'actual_run/generation_result_v1.json',
             ROOT/'utils/c010_conditional_endpoint_pair.py', ROOT/'utils/c010_e32_real_ports_v1.py',
             ROOT/'utils/c010_es_control_objective.py', ROOT/'utils/c010_c32_real_ports.py',
             ROOT/'logs/c010_CE32to64_dynamic_alignment_CPU_20261027/result_v1.json']
    rows = []
    for (folder, filename, subdir, first, last), protocol in zip(sections, protocols):
        paths.append(folder/filename)
        tasks = [t for t in protocol['tasks'] if t['kind'] == 'endpoint_update' and first <= t['step'] <= last]
        require([t['step'] for t in tasks] == list(range(first, last+1)), 'Exact accepted update interval')
        for task in tasks:
            path = folder/subdir/('task_'+str(task['index'])+'_ES_readout_v1.json')
            r = read(path)
            require(r['task'] == task and r['optimizer_completion_claimed'] is False, 'Native objective readout, not own completion proof')
            receipt = r['pair_receipt']; index = task['source_index']; source = source_rows[index]
            identity = {k: source[k] for k in ('clip', 'source_speaker_id', 'window_indices')}
            require(receipt['source_identity'] == identity and receipt['pair_seed'] == task['seeds'][0]
                    and len(task['seeds']) == 1 and receipt['distinct_full_draws'] == 2,
                    'One two-rollout ES estimator per accepted update')
            require(receipt['events'] == ['generation_1_start', 'generation_1_return',
                    'generation_2_start', 'generation_2_return', 'labels_read']
                    and receipt['cold_start_each'] and receipt['own_observed_histories_checked']
                    and receipt['labels_read_after_both_returns'] and receipt['head_shared_and_unchanged'],
                    'Original pair/noise/history roles retained')
            require(receipt['ideal_statistical_iid_not_proven'], 'Do not claim a PRNG independence proof')
            paths.append(path)
            rows.append(dict(step=task['step'], source_index=index, source_identity=identity,
                actual_pair_seed=receipt['pair_seed'], distinct_rollouts_in_estimator=2,
                original_label_lookup_seed=source['noise_seed'], receipt_binding=file_binding(path),
                accepted_update_interval=[first, last]))
    require([r['step'] for r in rows] == list(range(1, 65)), '64 accepted steps, no interrupted task counted')
    seeds = [r['actual_pair_seed'] for r in rows]
    require(len(set(seeds)) == 64 and seeds == list(range(261002001, 261002065)), 'Actual fresh pair seed each update')
    counts = dict(Counter(r['source_index'] for r in rows))
    require(counts == dict.fromkeys(range(4), 16), 'All four source histories retained')
    p = protocols[-1]
    monitor_task = next(t for t in p['tasks'] if t['kind'] == 'endpoint_monitor' and t['step'] == 64 and t['source_index'] == 0)
    monitor_path = E64/'actual_run/E'/('task_'+str(monitor_task['index'])+'_ES_readout_v1.json')
    monitor = read(monitor_path)
    require(monitor['task'] == monitor_task, 'Existing source0 E64 monitor baseline')
    paths.append(monitor_path)
    last_source0 = [r for r in rows if r['source_index'] == 0][-1]
    require(last_source0['step'] == 61, 'Original last source0 update seed, no empirical search')
    endpoint = final['branches']['E']['snapshots'][-1]
    require(endpoint['step'] == 64, 'Original complete E64 metadata')
    bindings = list({str(path): file_binding(path) for path in paths}.values())
    OUT.mkdir(exist_ok=False)
    bounded_json(OUT/'accepted_training_noise_receipts_v1.json', dict(
        status='ORIGINAL_ACCEPTED_ES_UPDATE_NOISE_METADATA_DESCRIBED_NOT_CAUSAL_EVIDENCE',
        rows=rows, accepted_updates=64, distinct_pair_seed_ids=64, per_source_updates=counts,
        same_source_label_lookup_seed_is_not_draw_seed=True,
        rollout_draw_ids_from_receipts=128, independent_training_repeats=0,
        ideal_statistical_iid_not_established=True, existing_completion_and_prefix_audits_reused=True,
        new_models=0, new_fields=0, new_AD=0, new_updates=0, new_GT_or_label_payload_reads=0,
        bindings=bindings))
    proposal = dict(schema='c010_E64_two_fixed_noise_estimates_design_only_v1',
        status='DESIGN_ONLY_NOT_IMPLEMENTED_OR_ADMITTED', execution_enabled=False, execution_ready=False,
        training_authorized=False, scope_created=False, new_runtime_entrypoint_implemented=False,
        question='At the same E64 state and same first training source, do two existing noise-pair draws produce materially different raw full-ES parameter gradients?',
        distinction_from_old_work='Unlike cross-step/cross-source stored gradients, hold head, source, objective and history policy fixed; unlike W/CFM geometry, use actual E64 full-own-history ES.',
        parameter_metadata_copied_not_checkpoint_read=endpoint,
        fixed_source=source_rows[0],
        draws=[dict(role='existing_E64_source0_monitor', pair_seed=monitor_task['seeds'][0],
                    existing_scalar_values=monitor['values'], original_receipt_binding=file_binding(monitor_path)),
               dict(role='existing_last_source0_training_pair_seed_at_fixed64', pair_seed=last_source0['actual_pair_seed'],
                    original_update_step=61, original_receipt_binding=last_source0['receipt_binding'])],
        invariants=dict(parent=p['parent'], parameter_family='original34392 head',
                        objective='unchanged full ES', current_state='same unchanged E64 for both draws',
                        reference='independent full reference', candidate_history='own full generated history, no detach',
                        source_selection='first original training source, not selected by development quality',
                        optimizer_instances=0, optimizer_step_calls=0, checkpoint_writes=0),
        proposed_exact_cost=dict(real_parent_fields=9600, full_ES_parameter_VJPs=2, raw_pair_estimators=2,
            complete_candidate_rollouts=4, reference_rollouts=4, train_label_payload_reads=2,
            development_label_reads=0, optimizer_instances=0, updates=0),
        proposed_limits=dict(owner_seconds=1200, worker_seconds=1080, watchdog_seconds=1140,
            CPU_readback_seconds=120, worker_RSS_bytes=8 << 30, GPU_allocated_bytes=6 << 30,
            GPU_reserved_bytes=8 << 30, output_bytes=64 << 20, log_bytes=8 << 20),
        readouts=['two raw four-block gradients and norms', 'gradient cosine and arithmetic-mean cancellation ratio',
                  'mean-before-one-global-clip compared with separate-clips-before-mean, as descriptive CPU math only'],
        mean_rule='gbar=(g1+g2)/2 before one shared norm0.5 clip; no per-pair normalization or per-block reweighting',
        no_Adam_simulation_or_parameter_update=True,
        interpretation=dict(two_draws_not_variance_estimate_or_quality_proof=True,
            mean_gradient_need_not_improve_both_arms=True,
            existing_development_gain_signs_do_not_predict_parameter_gradient_signs=True,
            identical_gradients_would_only_limit_this_fixed_pair_hypothesis=True,
            different_gradients_would_not_identify_noise_as_unique_jitter_cause=True,
            unbiased_estimator_does_not_imply_unbiased_clipped_Adam_update=True),
        no_learning_or_quality_stage_authorized_by_design=True,
        no_new_seed_or_source_selection=True, independent_confirmation=False,
        automatic_retry=False, automatic_extension=False, queued_actions=[],
        original_quality_STOP_unchanged=True,
        current_turn_actual=dict(models=0, fields=0, AD=0, updates=0, labels=0),
        required_before_any_execution=['new implementation limited to this exact zero-update scope',
            'numeric mean/clip order readback and same-state ownership safeguards',
            'one distinct bounded observation scope; old consumed scopes not reusable'])
    bounded_json(OUT/'disabled_comparison_design_v1.json', proposal)
    for binding in bindings:
        require(file_binding(binding['path']) == binding, 'Original receipts/source files preserved')
    require(not any(n.split('.')[0] in ('torch', 'numpy', 'scipy', 'models', 'datasets', 'trainers') for n in sys.modules),
            'No tensor, model, optimization, noise, motion or label reader')
    require(time.monotonic()-started < 15, 'CPU15s metadata-only bound')
    receipt = dict(status='PREMISE_VERIFIED_AND_ONE_ZERO_UPDATE_COMPARISON_DEFINED_DISABLED',
        accepted_update_receipts=64, distinct_actual_pair_seed_ids=64, existing_source0_draw_pair_ids=proposal['draws'],
        not_evidence_that_noise_variance_is_root_cause=True,
        no_runtime_implementation_or_scope=True, current_new_models=0, current_new_fields=0,
        current_new_AD=0, current_new_updates=0, current_new_labels=0,
        CPU_seconds=time.monotonic()-started,
        bindings=[file_binding(OUT/'accepted_training_noise_receipts_v1.json'), file_binding(OUT/'disabled_comparison_design_v1.json')])
    bounded_json(OUT/'result_v1.json', receipt)
    print(json.dumps({k: v for k, v in receipt.items() if k != 'bindings'}, ensure_ascii=True))


if __name__ == '__main__':
    main()
