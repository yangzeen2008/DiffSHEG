"""Decimal scalar readback and complete, unselected seed stratification.

No new scores, candidates, seeds, labels, motions, models, or training.
"""
from collections import Counter
from decimal import Decimal, localcontext
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.c010_es_owned_process import bounded_json, file_binding, require
OUT = ROOT/'logs/c010_CE64_source_seed_joint_support_CPU_20261027'
RUN = ROOT/'logs/c010_CE64_E59_suffix_authorized_single_20261026T184808Z'


def read(path):
    path = Path(path)
    require(path.stat().st_size < 8 << 20, 'Bounded saved scalar JSON')
    return json.loads(path.read_text('utf8'))


def delta_sign(a, b):
    return 'decrease' if b < a else 'increase' if b > a else 'equal'


def values(raws):
    def mean(key):
        return sum(Decimal(str(raw[key])) for raw in raws)/Decimal(len(raws))
    return [mean('left_jerk_energy').sqrt(), mean('left_amplitude'), mean('right_jerk_energy').sqrt(),
            mean('right_amplitude'), ((mean('left_pose_mse')+mean('right_pose_mse'))/2).sqrt()]


def main():
    start = time.monotonic()
    plan, panel, result = (read(OUT/name) for name in ['plan_v1.json', 'panel_v1.json', 'result_v1.json'])
    protocol = read(RUN/'enabled_protocol_v1.json')
    new = read(RUN/'actual_run/metrics_v1.json')['recipes']
    old = {f: read(protocol['old_metrics'][f]['path'])['cases'] for f in ('C', 'E')}
    paths = [OUT/name for name in ['plan_v1.json', 'panel_v1.json', 'result_v1.json']]
    bindings = [file_binding(path) for path in paths+[Path(__file__), RUN/'enabled_protocol_v1.json',
                RUN/'actual_run/metrics_v1.json']]+[protocol['old_metrics'][f] for f in ('C', 'E')]
    for b in result['bindings']:
        require(file_binding(b['path']) == b, 'Producer result binding')
    checks, errors = 0, []

    def close(got, expected):
        nonlocal checks
        err = abs(float(got)-expected)
        require(err <= 1e-12+1e-12*max(abs(float(got)), abs(expected)), 'Decimal independently reconstructed original aggregation')
        errors.append(err)
        checks += 1

    strata = {}
    with localcontext() as ctx:
        ctx.prec = 80
        for family in ('C', 'E'):
            rows = [row for row in panel['cases'] if row['family'] == family]
            for row, a, b in zip(rows, old[family], new[family]):
                for tag, saved in [('raw32', a['candidate']), ('raw64', b['candidate'])]:
                    vals = values([row[tag]])
                    field = 'baseline' if tag == 'raw32' else 'candidate'
                    for i, val in enumerate(vals):
                        close(val, row['core'][i][field])
                    # Compare all six inputs against the original metric records.
                    raw = row[tag]
                    expected = [saved['self_motion']['gesture_jerk/interior/left_arm']['prediction_energy'],
                                saved['self_motion']['gesture_jerk/interior/right_arm']['prediction_energy'],
                                saved['native173']['amplitude_absolute_error/full/0:60/gesture_pairwise_rms_radians/left_arm'],
                                saved['native173']['amplitude_absolute_error/full/0:60/gesture_pairwise_rms_radians/right_arm'],
                                saved['native173']['component_mse/gesture_pose/full/left_arm'],
                                saved['native173']['component_mse/gesture_pose/full/right_arm']]
                    require(list(raw.values()) == expected, 'Original six raw scalar inputs, no changed metric')
                left = delta_sign(row['raw32']['left_jerk_energy'], row['raw64']['left_jerk_energy'])
                right = delta_sign(row['raw32']['right_jerk_energy'], row['raw64']['right_jerk_energy'])
                require([left, right] == [row['classification'][x] for x in ('left', 'right')], 'Raw energy sign classification')
                changed = [domain+'/'+key for domain in ('native173', 'segment_errors', 'world_hand_errors')
                           for key, v in a['candidate'][domain].items() if b['candidate'][domain][key] > v]
                require(changed == row['regression_fields'] and len(changed) == row['original_cost_regressions'], 'All original costs, no cutoffs')
                checks += 3
            for source in panel['families'][family]['source_rows']:
                local = [row for row in rows if row['identity']['clip'] == source['clip']]
                for tag, field in [('raw32', 'baseline'), ('raw64', 'candidate')]:
                    for i, val in enumerate(values([row[tag] for row in local])):
                        close(val, source['pooled_core'][i][field])
                for arm in ('left', 'right'):
                    signs = [delta_sign(row['raw32'][arm+'_jerk_energy'], row['raw64'][arm+'_jerk_energy']) for row in local]
                    require(signs == source['seed_signs'][arm], 'Source paired signs')
                    checks += 1
            for tag, field in [('raw32', 'baseline'), ('raw64', 'candidate')]:
                for i, val in enumerate(values([row[tag] for row in rows])):
                    close(val, panel['families'][family]['original_aggregate_core'][i][field])
            seed_rows = []
            for seed in plan['seeds_per_source']:
                group = [row for row in rows if row['identity']['seed'] == seed]
                noise_groups = {}
                for source, before, after in zip(rows, old[family], new[family]):
                    if source['identity']['seed'] == seed:
                        require(before['candidate']['noise_sha256'] == after['candidate']['noise_sha256'], 'Original32/64 same-noise pairing')
                        noise_groups.setdefault(after['candidate']['noise_sha256'], []).append(source['identity']['clip'])
                seed_rows.append(dict(seed=seed, cases=len(group),
                    left_sign_counts=dict(Counter(row['classification']['left'] for row in group)),
                    right_sign_counts=dict(Counter(row['classification']['right'] for row in group)),
                    sign_pair_counts=dict(Counter(row['classification']['left']+'/'+row['classification']['right'] for row in group)),
                    both_jerks_strictly_decrease=sum(row['classification']['both_jerks_strictly_decrease'] for row in group),
                    all_five_no_worse=sum(row['classification']['all_five_no_worse'] for row in group),
                    unchanged_raw_noise_digest_groups=noise_groups,
                    original_cost_regression_range=[min(row['original_cost_regressions'] for row in group),
                                                    max(row['original_cost_regressions'] for row in group)]))
            strata[family] = dict(seed_rows=seed_rows,
                maximum_absolute_jerk_relative_delta_percent=max(abs(row['core'][i]['reduction']*100) for row in rows for i in (0, 2)),
                cannot_treat_same_seed_sources_as_independent_noise_replicates=True,
                noise_mechanism_causally_identified=False, no_recommendation_to_choose_better_seed=True)
    bounded_json(OUT/'seed_strata_v1.json', dict(status='ALL_ORIGINAL_SEEDS_DESCRIBED_NO_SEED_SELECTION',
                 families=strata, posthoc_descriptive_only=True, new_models=0, new_fields=0, new_updates=0, new_labels=0))
    for b in bindings:
        require(file_binding(b['path']) == b, 'Original scalar inputs preserved')
    require(not any(n.split('.')[0] in ('numpy', 'scipy', 'torch', 'models', 'datasets', 'trainers') for n in sys.modules),
            'Decimal and scalar evidence only')
    require(time.monotonic()-start < 15, 'CPU15s bound')
    receipt = dict(status='INDEPENDENT_DECIMAL_PANEL_READBACK_COMPLETE', decimal_precision=80,
                   scalar_checks=checks, max_absolute_core_reconstruction_error=max(errors),
                   all_original_cost_signs_reconstructed=True, independent_geometry_recomputed=False,
                   new_models=0, new_fields=0, new_AD=0, new_updates=0, new_motion_or_label_payload_reads=0,
                   CPU_seconds=time.monotonic()-start,
                   bindings=bindings+[file_binding(OUT/'seed_strata_v1.json')])
    bounded_json(OUT/'scalar_readback_v1.json', receipt)
    print(json.dumps(dict(status=receipt['status'], checks=checks, max_error=max(errors),
                         strata=strata), ensure_ascii=True))


if __name__ == '__main__':
    main()
