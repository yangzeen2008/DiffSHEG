"""Scalar/vector verification of actual finite-change projections; no labels."""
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
OUT = ROOT/'logs/c010_CE32to64_dynamic_alignment_CPU_20261027'
RUN = ROOT/'logs/c010_CE64_E59_suffix_authorized_single_20261026T184808Z'


def read(p):
    return json.loads(Path(p).read_text('utf8'))


def main():
    started = time.monotonic()
    plan, all_rows, result = (read(OUT/name) for name in ['plan_v1.json', 'all_case_alignment_v1.json', 'result_v1.json'])
    correction = read(OUT/'plan_metadata_correction_v1.json')
    require(correction['plan_binding'] == file_binding(OUT/'plan_v1.json') and correction['field'] == 'no_new_target'
            and correction['stored_value'] is False and correction['effective_value'] is True,
            'Preserved original metadata flag with explicit correction')
    p = read(RUN/'enabled_protocol_v1.json')
    old = {family: read(p['old_metrics'][family]['path'])['cases'] for family in ('C', 'E')}
    new = read(RUN/'actual_run/metrics_v1.json')['recipes']
    checks, errors = 0, []
    def close(a, b, atol=1e-10):
        nonlocal checks
        error = abs(float(a)-float(b))
        require(error <= atol+1e-11*max(abs(float(a)), abs(float(b))), 'Independent scalar/vector readback')
        checks += 1
        errors.append(error)
    import numpy as np
    with np.load(OUT/'derived_actual_jerk_vectors_v1.npz', allow_pickle=False) as z:
        data = {key: z[key] for key in z.files}
    groups = {side: [i for i, name in enumerate(data['joint_names']) if str(name).startswith(prefix)]
              for side, prefix in [('left_arm', 'L'), ('right_arm', 'R')]}
    require(all(len(ids) == 4 for ids in groups.values()), 'Canonical named handedness')
    inside = data['interior_mask']
    masks = dict(full=np.ones(57, dtype=bool), interior=inside, seam=~inside)
    def dot(x, y):
        count = x.shape[0]*x.shape[1]
        return math.fsum(float(a)*float(b) for a, b in zip(x.flat, y.flat))/count
    with localcontext() as ctx:
        ctx.prec = 80
        for row in all_rows['rows']:
            family, index, region, side = (row[key] for key in ('family', 'index', 'region', 'side'))
            a, b = (data[family+'_case'+str(index)+'_'+key][masks[region]][:, groups[side]] for key in ('J32', 'J64'))
            delta = b-a
            e32, e64, de, cross = dot(a, a), dot(b, b), dot(delta, delta), dot(a, delta)
            for value, key in [(e32, 'E32_self_energy'), (e64, 'E64_self_energy'), (de, 'increment_energy'), (cross, 'self_cross_dot')]:
                close(value, row[key])
            close(e64-e32, 2*cross+de)
            field = 'component_mse/gesture_jerk/'+region+'/'+side
            err32, err64 = (records[family][index]['candidate']['native173'][field] for records in (old, new))
            require((err32, err64) == (row['E32_paired_error_energy'], row['E64_paired_error_energy']), 'Original paired-reference scalar errors')
            d32, d64, dd = (Decimal(str(x)) for x in (err32, err64, de))
            paired_dot = (d32+dd-d64)/2
            cosine = paired_dot/(d32*dd).sqrt()
            close(paired_dot, row['dot_increment_to_negative_paired_error'])
            close(cosine, row['cosine_to_negative_E32_paired_reference_error'])
            close(-cross/math.sqrt(e32*de), row['cosine_to_negative_E32_self_jerk'])
            close(math.sqrt(de/e32), row['increment_over_E32_self_RMS'])
            close(100*(math.sqrt(e64/e32)-1), row['self_RMS_relative_change_percent'])
            close(100*((d64/d32).sqrt()-1), row['paired_error_RMS_relative_change_percent'])
            # Derive the four-way sign category from the untouched original scores.
            s0 = 'decrease' if e64 < e32 else 'increase' if e64 > e32 else 'equal'
            s1 = 'decrease' if err64 < err32 else 'increase' if err64 > err32 else 'equal'
            require(row['category'] == s0+'_self/'+s1+'_paired_error', 'Both raw signs retained')
            checks += 2
        fields = ['E32_self_energy', 'E64_self_energy', 'increment_energy', 'self_cross_dot',
                  'E32_paired_error_energy', 'E64_paired_error_energy']
        for family, strata in all_rows['families'].items():
            for seed, arm_stats in strata.items():
                for side, summary in arm_stats.items():
                    rows = [row for row in all_rows['rows'] if row['family'] == family and row['region'] == 'interior'
                            and row['side'] == side and (seed == 'all_original_seeds' or row['identity']['seed'] == int(seed))]
                    require(len(rows) == summary['cases'], 'Original source/seed counts')
                    for key in fields:
                        mean = sum(Decimal(str(row[key])) for row in rows)/len(rows)
                        close(mean, summary[key])
                    require(dict(Counter(row['category'] for row in rows)) == summary['case_categories'], 'All cases included, no candidate selection')
                    checks += 2
    for binding in plan['bindings']+result['bindings']:
        require(file_binding(binding['path']) == binding, 'Original files and actual metric records unchanged')
    require(not any(n.split('.')[0] in ('torch', 'scipy', 'models', 'datasets', 'trainers') for n in sys.modules), 'No model, geometry or label reader')
    require(time.monotonic()-started < 60, 'CPU60s readback')
    receipt = dict(status='FSUM_ACTUAL_VECTORS_AND_DECIMAL_PAIRED_ERROR_PROJECTION_READBACK_PASS',
        checks=checks, max_absolute_error=max(errors), decimal_precision=80,
        geometry_not_independently_recomputed=True, GT_trajectory_not_read=True,
        plan_metadata_flag_correction_verified=True, new_models=0, new_fields=0, new_AD=0, new_updates=0,
        new_labels=0, CPU_seconds=time.monotonic()-started,
        bindings=[file_binding(path) for path in [Path(__file__), OUT/'plan_v1.json', OUT/'all_case_alignment_v1.json',
                  OUT/'result_v1.json', OUT/'derived_actual_jerk_vectors_v1.npz', OUT/'plan_metadata_correction_v1.json']])
    bounded_json(OUT/'scalar_readback_v1.json', receipt)
    print(json.dumps({k: v for k, v in receipt.items() if k != 'bindings'}, ensure_ascii=True))


if __name__ == '__main__':
    main()
