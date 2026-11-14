"""JSON-only new paired evidence envelope; no legacy protocol impersonation.

Reuses field names, validators and source-weighted aggregators, never the old
64k runtime validator. Measurements and runtime producers remain unauthenticated.
Synthetic evidence can exercise decisions but never gets a real pass status.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

from utils import c010_arm_screen_gate as legacy
from utils.c010_es_control_driver import PROTOCOL_SHA256, RECIPES, load_protocol, tasks

SCHEMA = 'c010_es_repulsion_control_evidence_v1'
DEFINITION = dict(unit_kind='cold_start', dt_seconds=1/15, committed_frames=60,
                  seams=[30, 40, 50], amplitude_block_frames=10,
                  angular_convention='preceding_body_log_then_untransported_component_differences')
require, number, integer, digest = legacy.require, legacy.number, legacy.integer, legacy.digest


def _runtime(payload, plan):
    r = payload['runtime']
    require(r['errors'] == [] and r['resources_closed'] is True, 'Complete runtime and cleanup required')
    require(r['discarded_smoke_updates'] == 0 and type(r['discarded_smoke_updates']) is int,
            'No discarded smoke updates')
    for name in ('candidate_full_history_gradient', 'reference_independent',
                 'parent_parameters_and_buffers_unchanged', 'input_payload_bindings_verified',
                 'shared_zero_bank_identity_verified', 'owner_tree_identity_verified'):
        require(r[name] is True, 'Observed runtime invariant required: '+name)
    if payload['origin'] == 'prospective_run':
        require(r['evidence_kind'] == 'observed', 'Fixture ledger cannot represent a real run')
    else:
        require(r['evidence_kind'] == 'synthetic_fixture', 'Explicit fixture receipt required')
    for key, limit in (('owner_seconds', 'owner_seconds'), ('worker_seconds', 'worker_seconds'),
                       ('peak_GPU_allocated_bytes', 'GPU_allocated_bytes'),
                       ('peak_GPU_reserved_bytes', 'GPU_reserved_bytes'),
                       ('peak_tree_RSS_bytes', 'worker_RSS_bytes'), ('output_bytes', 'output_bytes'),
                       ('log_bytes', 'log_bytes')):
        require(number(r[key], key) <= plan['limits'][limit], 'Runtime cap exceeded: '+key)
    require(r['owner_seconds'] >= r['worker_seconds'], 'Whole owner clock must cover worker')
    phase_caps = {'shared': plan['limits']['shared_initial_monitor_seconds']}
    for recipe in RECIPES:
        phase_caps[recipe+'/train'] = plan['limits']['train_and_fixed_monitors_seconds_per_recipe']
        phase_caps[recipe+'/development'] = plan['limits']['development_seconds_per_recipe']
    require(set(r['phase_seconds']) == set(phase_caps), 'All phase times required')
    for phase, cap in phase_caps.items():
        require(number(r['phase_seconds'][phase], phase) <= cap, 'Phase time cap exceeded')
    require(math.fsum(r['phase_seconds'].values()) <= r['worker_seconds'], 'Phase times exceed worker')
    expected_tasks = tasks(plan)
    require(len(r['tasks']) == len(expected_tasks), 'All paired task receipts required')
    for row, task in zip(r['tasks'], expected_tasks):
        for key, value in vars(task).items():
            require(type(row[key]) is type(value) and row[key] == value, 'Task identity/order mismatch: '+key)
        integer(row['actual_fields'], task.field_cap, 'per-task actual fields')
        number(row['completed_elapsed'], 'task elapsed')
    times = [row['completed_elapsed'] for row in r['tasks']]
    require(times == sorted(times) and times[-1] <= r['worker_seconds'], 'Single monotonic task clock required')
    integer(r['actual_full_field_calls_including_recompute'], 192000, 'whole actual fields')
    require(sum(row['actual_fields'] for row in r['tasks']) == 192000, 'Task/whole field totals disagree')
    require(r['optimizer_updates'] == dict.fromkeys(RECIPES, 8)
            and all(type(x) is int for x in r['optimizer_updates'].values()), 'Exactly8 updates each')
    init = r['initializations']
    require(set(init) == set(RECIPES), 'Two independent initializations required')
    for recipe in RECIPES:
        row = init[recipe]
        digest(row['head_sha256'], 'initial head')
        require(row['parent_model_sha256'] == plan['common']['parent']['expected_model_state_sha256_from_archive'],
                'Original E9 state required')
        require(row['adam_state_empty'] is True and row['zero_last_affine'] is True,
                'Fresh zero-affine head and Adam state required')
        integer(row['trainable_parameters'], 34392, 'residual trainable parameters')
        require(type(row['optimizer_instance']) is str and row['optimizer_instance'], 'Optimizer instance identity required')
    a, b = (init[k] for k in RECIPES)
    require(a['head_sha256'] == b['head_sha256'] and a['optimizer_instance'] != b['optimizer_instance'],
            'Identical initial head, distinct Adam instances required')
    monitors = r['monitors']
    required = {(recipe, step, m['source_index'], m['pair_seed'])
                for recipe, steps in (('shared', [0]), (RECIPES[0], [4, 8]), (RECIPES[1], [4, 8]))
                for step in steps for m in plan['common']['train_monitor']['fixed_conditions']}
    require(len(monitors) == len(required) == 20, 'Shared0 and both4/8 monitor banks required')
    seen = set()
    for row in monitors:
        key = row['recipe'], row['step'], row['source_index'], row['pair_seed']
        require(key in required and key not in seen, 'Duplicate or unexpected monitor identity')
        seen.add(key)
        for name in ('attraction', 'repulsion', 'full_ES'):
            number(row[name], 'monitor '+name)
        require(math.isclose(row['full_ES'], row['attraction']-row['repulsion'], rel_tol=2e-6, abs_tol=1e-7),
                'Monitor objective decomposition mismatch')
        require(row['labels_read_after_both_returns'] is True, 'Monitor label ordering required')


def _metric(metric, label):
    require(isinstance(metric, dict), 'Metric record required: '+label)
    for name in ('target_sha256', 'conditions_sha256', 'noise_sha256', 'capture_sha256'):
        digest(metric[name], name)
    for name, fields in (('native173', legacy.native_fields()), ('segment_errors', legacy.segment_fields()),
                         ('world_hand_errors', legacy.world_fields())):
        legacy.numeric_profile(metric[name], fields, label+'/'+name)
    require(set(metric['self_motion']) == legacy.self_fields(), 'Complete self-motion fields required')
    for name, row in metric['self_motion'].items():
        require(set(row) == {'prediction_energy', 'target_energy'}, 'Raw energy pairs required')
        for value in row.values():
            number(value, name)


def _validate(payload, plan):
    require(isinstance(payload, dict) and payload['schema'] == SCHEMA, 'New paired evidence schema required')
    require(payload['protocol_sha256'] == PROTOCOL_SHA256, 'New paired protocol SHA required')
    require(payload['origin'] in ('synthetic_fixture', 'prospective_run'), 'Explicit evidence origin required')
    require(payload['precision'] == 'float32' and payload['definition'] == DEFINITION, 'Exact FP32 physical definition required')
    require(payload['parent_checkpoint_sha256'] == plan['common']['parent']['expected_checkpoint_sha256_from_archive'],
            'Original parent checkpoint identity required')
    require(payload['motion_cache_id'] == plan['data']['motion_cache_id'], 'Original cache lineage required')
    _runtime(payload, plan)
    dev = plan['data']['development']
    clips = [r['clip'] for r in dev]
    seeds = {r['clip']: r['noise_seeds'] for r in dev}
    expected = {(clip, seed) for clip in clips for seed in seeds[clip]}
    require(set(payload['recipes']) == set(RECIPES), 'Both recipes required')
    indexed = {}
    for recipe in RECIPES:
        rows = payload['recipes'][recipe]
        require(type(rows) is list and len(rows) == 16, 'All16 endpoint cases per recipe required')
        result = {}
        for row in rows:
            require(type(row['clip']) is str and type(row['seed']) is int, 'Typed source/noise identity required')
            key = row['clip'], row['seed']
            require(key in expected and key not in result, 'Unknown/duplicate case')
            source = next(s for s in dev if s['clip'] == row['clip'])
            integer(row['source_speaker_id'], source['source_speaker_id'], 'speaker')
            require(row['window_indices'] == source['window_indices']
                    and all(type(n) is int for n in row['window_indices']), 'Exact source window indices')
            integer(row['endpoint_update'], 8, 'fixed case endpoint')
            require(type(row['protected_values_equal']) is bool, 'Observed protection boolean required')
            require(set(row['protected_coverage']) == {'committed', 'history', 'stages'}, 'Protection coverage required')
            for field, count in (('committed', 60*168), ('history', 3*20*168), ('stages', 4*200*34*168)):
                integer(row['protected_coverage'][field], count, field+' coverage')
            for arm in ('baseline', 'candidate'):
                _metric(row[arm], recipe+'/'+arm)
            for field in ('target_sha256', 'conditions_sha256', 'noise_sha256'):
                require(row['baseline'][field] == row['candidate'][field], 'Paired '+field+' mismatch')
            for name in legacy.self_fields():
                require(row['baseline']['self_motion'][name]['target_energy']
                        == row['candidate']['self_motion'][name]['target_energy'], 'Paired target energy mismatch')
            result[key] = row
        for clip in clips:
            first = result[clip, seeds[clip][0]]['baseline']
            for seed in seeds[clip][1:]:
                other = result[clip, seed]['baseline']
                for field in ('target_sha256', 'conditions_sha256'):
                    require(first[field] == other[field], 'Same source target/condition mismatch across seeds')
                for name in legacy.self_fields():
                    require(first['self_motion'][name]['target_energy'] == other['self_motion'][name]['target_energy'],
                            'Source target energy mismatch across seeds')
        indexed[recipe] = result
    for key in expected:
        # Independent generation under same noise must reproduce identical E9.
        require(indexed[RECIPES[0]][key]['baseline'] == indexed[RECIPES[1]][key]['baseline'],
                'Cross-recipe E9 reference, target, condition or noise mismatch')
    return indexed, clips, seeds


def _costs(rows, from_name, to_name):
    regressions, differences = [], []
    for (clip, seed), row in rows.items():
        if not row['protected_values_equal']:
            regressions.append(dict(clip=clip, seed=seed, metric='protected_values_equal'))
        for profile in ('native173', 'segment_errors', 'world_hand_errors'):
            for name, a in row[from_name][profile].items():
                b = row[to_name][profile][name]
                item = dict(clip=clip, seed=seed, metric=profile+'/'+name, baseline=a, candidate=b, delta=b-a)
                differences.append(item)
                if b > a:
                    regressions.append(item)
    return regressions, differences


def _core(rows, clips, seeds, from_name='baseline', to_name='candidate'):
    checks = []
    for arm in legacy.ARMS:
        field = 'gesture_jerk/interior/'+arm
        values = [legacy.nested_rms(rows, clips, seeds,
                  lambda row, name=name: row[name]['self_motion'][field]['prediction_energy'])
                  for name in (from_name, to_name)]
        checks.append(dict(metric=field, baseline=values[0], candidate=values[1],
                           passed=values[0] > 0 and values[1] <= .95*values[0]))
        field = legacy.FULL_AMPLITUDE+arm
        values = [legacy.nested_mean(rows, clips, seeds, lambda row, name=name: row[name]['native173'][field])
                  for name in (from_name, to_name)]
        checks.append(dict(metric=field, baseline=values[0], candidate=values[1],
                           passed=values[1] <= .95*values[0], zero_baseline_preserved=values[0] == values[1] == 0))
    values = [legacy.nested_rms(rows, clips, seeds, lambda row, name=name: math.fsum(
                row[name]['native173']['component_mse/gesture_pose/full/'+a] for a in legacy.ARMS)/2)
              for name in (from_name, to_name)]
    checks.append(dict(metric='combined_arm_pose_RMS', baseline=values[0], candidate=values[1],
                       passed=values[0] > 0 and values[1] <= .95*values[0]))
    for row in checks:
        a, b = row['baseline'], row['candidate']
        row.update(delta=b-a, reduction=None if a == 0 else 1-b/a,
                   no_worse=b <= a, improves_five_percent=a > 0 and b <= .95*a)
    return checks


def evaluate(payload, plan):
    origin = payload.get('origin') if isinstance(payload, dict) else None
    result = dict(schema='c010_es_repulsion_control_decision_v1', protocol_sha256=PROTOCOL_SHA256,
                  evidence_origin=origin, producer_authenticated=False, motion_measurements_recomputed=False,
                  independent_confirmation=False, naturalness='NOT_MEASURED', coordination='NOT_ESTABLISHED',
                  default_promotion=False, automatic_training_extension=False,
                  evaluator_model_calls=0, evaluator_optimizer_updates=0)
    try:
        rows, clips, seeds = _validate(payload, plan)
        individual = {}
        for recipe in RECIPES:
            regressions, differences = _costs(rows[recipe], 'baseline', 'candidate')
            checks = _core(rows[recipe], clips, seeds)
            decision = ('REGRESSION_STOP' if regressions else 'DEVELOPMENT_SCREEN_PASS_ONLY'
                        if all(c['passed'] for c in checks) else 'NO_MEANINGFUL_JOINT_GAIN_STOP')
            individual[recipe] = dict(gate_decision=decision, regressions=regressions,
                                      benefit_checks=checks, all_cost_differences=differences)
        paired = {key: dict(baseline=rows[RECIPES[0]][key]['candidate'],
                            candidate=rows[RECIPES[1]][key]['candidate'],
                            protected_values_equal=rows[RECIPES[0]][key]['protected_values_equal']
                                and rows[RECIPES[1]][key]['protected_values_equal'])
                  for key in rows[RECIPES[0]]}
        regressions, differences = _costs(paired, 'baseline', 'candidate')
        checks = _core(paired, clips, seeds)
        b_passes = individual[RECIPES[1]]['gate_decision'] == 'DEVELOPMENT_SCREEN_PASS_ONLY'
        incremental = (b_passes and not regressions and all(c['no_worse'] for c in checks)
                       and any(c['improves_five_percent'] for c in checks))
        b_has_gain = any(c['delta'] < 0 for c in individual[RECIPES[1]]['benefit_checks'])
        a_passes = individual[RECIPES[0]]['gate_decision'] == 'DEVELOPMENT_SCREEN_PASS_ONLY'
        category = ('FINITE_INCREMENTAL_REPULSION_SUPPORT_ONLY' if incremental else
                    'B_QUALIFIED_WITHOUT_CLEAR_INCREMENTAL_SUPPORT' if b_passes else
                    'BENEFIT_WITH_REMAINING_REGRESSIONS_NO_PROMOTION'
                        if b_has_gain and individual[RECIPES[1]]['regressions'] else
                    'A_ONLY_QUALIFIED_THIS_BUDGET' if a_passes else
                    'NEITHER_RECIPE_QUALIFIED_THIS_BUDGET')
        result.update(decision=category, recipes=individual, B_vs_A=dict(regressions=regressions,
                      all_cost_differences=differences, core_checks=checks, incremental_support=incremental),
                      source_count=8, seed_cases_per_recipe=16, errors=[])
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, AttributeError) as exc:
        result.update(decision='INCOMPLETE_OR_RUNTIME_STOP', errors=[str(exc)])
    result['status'] = 'SYNTHETIC_TEST_ONLY' if origin == 'synthetic_fixture' else result['decision']
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    require(args.input.suffix.lower() == args.out.suffix.lower() == '.json' and not args.out.exists(),
            'Explicit JSON input and exclusive new output required')
    raw = legacy._read_raw(args.input)
    plan = load_protocol()
    try:
        payload = legacy._parse_json(raw)
        result = evaluate(payload, plan)
    except (ValueError, UnicodeError) as exc:
        result = evaluate({}, plan)
        result['errors'] = [str(exc)]
    result['input_sha256'] = hashlib.sha256(raw).hexdigest()
    with args.out.open('x', encoding='utf8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(dict(status=result['status'], decision=result['decision'])))


if __name__ == '__main__':
    main()
