"""Describe whole-panel support for a single-case interpretation.

Only saved scalar quality records are read. No candidate selection, new motion
measurement, model, checkpoint, label, seed, training, or statistical test.
"""
import json
import math
from collections import Counter
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.c010_es_owned_process import bounded_json, file_binding, require
from utils.c010_es_control_evaluation import _core, _costs
RUN = ROOT/'logs/c010_CE64_E59_suffix_authorized_single_20261026T184808Z'
OUT = ROOT/'logs/c010_CE64_source_seed_joint_support_CPU_20261027'


def read(path):
    path = Path(path)
    require(path.stat().st_size < 8 << 20, 'Bounded saved JSON only')
    return json.loads(path.read_text('utf8'))


def sign(delta):
    return 'decrease' if delta < 0 else 'increase' if delta > 0 else 'equal'


def classify(core):
    left, right = core[0], core[2]
    return dict(left=sign(left['delta']), right=sign(right['delta']),
                both_jerks_strictly_decrease=left['delta'] < 0 and right['delta'] < 0,
                opposite_jerk_signs=left['delta']*right['delta'] < 0,
                all_five_no_worse=all(row['no_worse'] for row in core),
                all_five_strictly_decrease=all(row['delta'] < 0 for row in core),
                all_five_improve_five_percent=all(row['improves_five_percent'] for row in core))


def raw_scalars(metric):
    return dict(left_jerk_energy=metric['self_motion']['gesture_jerk/interior/left_arm']['prediction_energy'],
                right_jerk_energy=metric['self_motion']['gesture_jerk/interior/right_arm']['prediction_energy'],
                left_amplitude=metric['native173']['amplitude_absolute_error/full/0:60/gesture_pairwise_rms_radians/left_arm'],
                right_amplitude=metric['native173']['amplitude_absolute_error/full/0:60/gesture_pairwise_rms_radians/right_arm'],
                left_pose_mse=metric['native173']['component_mse/gesture_pose/full/left_arm'],
                right_pose_mse=metric['native173']['component_mse/gesture_pose/full/right_arm'])


def main():
    start = time.monotonic()
    require(not OUT.exists(), 'One complete fixed-panel interpretation check')
    p = read(RUN/'enabled_protocol_v1.json')
    summary_path = RUN/'saved_metrics_quality_recovery_v1/summary_v1.json'
    previous = ROOT/'paper-workbench/records/2026-10-27-c010-E64-actual-increment-jerk-account.md'
    paths = [Path(__file__), RUN/'enabled_protocol_v1.json', RUN/'actual_run/metrics_v1.json', summary_path,
             previous, ROOT/'utils/c010_es_control_evaluation.py', ROOT/'utils/c010_arm_screen_gate.py']
    bindings = [file_binding(path) for path in paths]+[p['old_metrics'][f] for f in ('C', 'E')]
    for b in bindings:
        require(file_binding(b['path']) == b, 'Bound existing scalar inputs')
    OUT.mkdir(exist_ok=False)
    plan = dict(status='COMPLETE_FIXED_SOURCE_SEED_PANEL_DESCRIPTIVE_CHECK', bindings=bindings,
                families=['C', 'E'], cases=p['cases'], case_count_per_family=16, sources=8,
                seeds_per_source=[1234, 4321], old_step=32, new_step=64,
                original_core_and_cost_rules_unchanged=True,
                numerical_signs='exact descriptive deltas; no significance or perceptual claim',
                seed_consistency='both original seeds, no pooling away sign disagreement',
                no_new_metric_definition=True, no_candidate_or_source_selection=True,
                no_future_holdout_assignment=True, independent_confirmation=False,
                original_quality_STOP_unchanged=True, CPU_seconds=15, RSS_bytes=128 << 20,
                output_bytes=8 << 20, new_models=0, new_fields=0, new_AD=0, new_updates=0, new_labels=0)
    bounded_json(OUT/'plan_v1.json', plan)
    old = {f: read(p['old_metrics'][f]['path'])['cases'] for f in ('C', 'E')}
    new = read(RUN/'actual_run/metrics_v1.json')['recipes']
    saved = read(summary_path)
    panel, families = [], {}
    for family in plan['families']:
        indexed = {}
        require(len(old[family]) == len(new[family]) == 16, 'All16 original cases')
        for spec, a, b in zip(p['cases'], old[family], new[family]):
            identity = spec['identity']
            require(all({k: row[k] for k in identity} == identity for row in (a, b)), 'Original fixed identity/order')
            require(a['baseline'] == b['baseline'], 'Exact common E9 measurements')
            require(a['protected_values_equal'] and b['protected_values_equal'], 'Original protection')
            for key in ('target_sha256', 'conditions_sha256', 'noise_sha256', 'measurement_definition'):
                require(a['candidate'][key] == b['candidate'][key], 'Same endpoint evaluation context')
            key = identity['clip'], identity['seed']
            row = dict(baseline=a['candidate'], candidate=b['candidate'], protected_values_equal=True)
            indexed[key] = row
            core = _core({key: row}, [key[0]], {key[0]: [key[1]]})
            regressions, differences = _costs({key: row}, 'baseline', 'candidate')
            require(len(differences) == 289, 'All original cost coordinates')
            panel.append(dict(family=family, index=spec['index'], source_index=spec['source_index'],
                              identity=identity, core=core, classification=classify(core),
                              raw32=raw_scalars(a['candidate']), raw64=raw_scalars(b['candidate']),
                              original_cost_regressions=len(regressions),
                              regression_counts_by_profile=dict(Counter(x['metric'].split('/')[0] for x in regressions)),
                              regression_fields=[x['metric'] for x in regressions]))
        source_rows = []
        clips = list(dict.fromkeys(spec['identity']['clip'] for spec in p['cases']))
        seeds = {clip: [1234, 4321] for clip in clips}
        for i, clip in enumerate(clips):
            cases = [row for row in panel if row['family'] == family and row['identity']['clip'] == clip]
            require(len(cases) == 2 and [row['identity']['seed'] for row in cases] == seeds[clip], 'Both original seeds')
            pooled = _core(indexed, [clip], seeds)
            signs = {arm: [row['classification'][arm] for row in cases] for arm in ('left', 'right')}
            stable = {arm: len(set(vals)) == 1 for arm, vals in signs.items()}
            source_rows.append(dict(source_index=i, clip=clip, pooled_core=pooled,
                                    pooled_classification=classify(pooled), seed_signs=signs,
                                    signs_consistent_across_seeds=stable,
                                    both_seeds_both_jerks_strictly_decrease=all(row['classification']['both_jerks_strictly_decrease'] for row in cases),
                                    both_seeds_all_five_no_worse=all(row['classification']['all_five_no_worse'] for row in cases),
                                    both_seeds_all_five_strictly_decrease=all(row['classification']['all_five_strictly_decrease'] for row in cases),
                                    both_seeds_zero_original_cost_regressions=all(row['original_cost_regressions'] == 0 for row in cases),
                                    regression_counts_by_seed=[row['original_cost_regressions'] for row in cases]))
        pooled = _core(indexed, clips, seeds)
        regressions, _ = _costs(indexed, 'baseline', 'candidate')
        require(pooled == saved['recipes'][family]['vs_own32']['core'], 'Original all-source aggregation exactly preserved')
        require(len(regressions) == saved['recipes'][family]['vs_own32']['regression_count'], 'Original all-cost total preserved')
        cases = [row for row in panel if row['family'] == family]
        count_fields = ['both_jerks_strictly_decrease', 'opposite_jerk_signs', 'all_five_no_worse',
                        'all_five_strictly_decrease', 'all_five_improve_five_percent']
        counts = {name: sum(row['classification'][name] for row in cases) for name in count_fields}
        counts.update(zero_original_cost_regressions=sum(row['original_cost_regressions'] == 0 for row in cases),
                      both_jerks_decrease_without_any_cost_regression=sum(row['classification']['both_jerks_strictly_decrease'] and
                          row['original_cost_regressions'] == 0 for row in cases))
        families[family] = dict(case_count=16, source_count=8,
                               seed_level_jerk_sign_pairs=dict(Counter(row['classification']['left']+'/'+row['classification']['right'] for row in cases)),
                               case_counts=counts, source_rows=source_rows,
                               sources_both_seeds_both_jerks_decrease=sum(row['both_seeds_both_jerks_strictly_decrease'] for row in source_rows),
                               sources_both_seeds_all_five_no_worse=sum(row['both_seeds_all_five_no_worse'] for row in source_rows),
                               sources_both_seeds_zero_cost_regressions=sum(row['both_seeds_zero_original_cost_regressions'] for row in source_rows),
                               sources_any_arm_seed_sign_disagreement=sum(not all(row['signs_consistent_across_seeds'].values()) for row in source_rows),
                               original_aggregate_core=pooled, original_cost_regressions=len(regressions))
    bounded_json(OUT/'panel_v1.json', dict(cases=panel, families=families))
    for b in bindings:
        require(file_binding(b['path']) == b, 'All original scalar evidence unchanged')
    require(not any(n.split('.')[0] in ('numpy', 'scipy', 'torch', 'models', 'datasets', 'trainers') for n in sys.modules),
            'No geometry, motion, model, dataset, or checkpoint imports')
    import psutil
    elapsed = time.monotonic()-start
    require(elapsed < 15 and psutil.Process().memory_info().rss < 128 << 20, 'CPU15s/128MiB bound')
    result = dict(status='SOURCE_SEED_JOINT_SUPPORT_DESCRIPTION_COMPLETE_NOT_NEW_QUALITY',
                  families={key: {k: v for k, v in val.items() if k not in ('source_rows', 'original_aggregate_core')}
                            for key, val in families.items()},
                  original_aggregate_values_exactly_preserved=True, no_selected_candidate_or_source=True,
                  independent_training_repeats=0, independent_confirmation=False,
                  numerical_signs_not_statistical_significance=True, no_causal_component_attribution=True,
                  original_quality_STOP_unchanged=True, new_models=0, new_fields=0, new_AD=0, new_updates=0,
                  new_motion_or_label_payload_reads=0, automatic_extension=False, queued_actions=[],
                  CPU_seconds=elapsed, peak_RSS_bytes=psutil.Process().memory_info().peak_wset,
                  bindings=[file_binding(OUT/'plan_v1.json'), file_binding(OUT/'panel_v1.json')])
    bounded_json(OUT/'result_v1.json', result)
    print(json.dumps(result, ensure_ascii=True))


if __name__ == '__main__':
    main()
