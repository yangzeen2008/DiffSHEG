"""Finite paired derivative-coordinate error identity; JSON scalars only."""
import hashlib
import json
import math
from pathlib import Path


def require(value, message):
    if not value:
        raise ValueError(message)


def split_error(e1, e2, distance):
    require(all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in (e1, e2, distance)), 'Finite nonnegative raw inputs')
    a = (e1+e2)/2
    d = distance*distance
    v = d/4
    m = a-v
    tolerance = 1e-10*max(1., a, v)
    require(m >= -tolerance, 'Incompatible target/scale/support: negative mean-vector error')
    require(abs(m+v-a) <= tolerance, 'Error identity closure')
    roundoff = m < 0
    return dict(E1=e1, E2=e2, paired_RMS=distance, D=d, A=a, V=v, M=m,
                V_fraction=None if a == 0 else v/a, M_fraction=None if a == 0 else m/a,
                negative_M_roundoff=roundoff, V_majority=None if roundoff or a == 0 else v > m,
                closure_error=abs(m+v-a))


def analyze(plan, documents):
    bypath = {str(Path(k)): v for k, v in documents.items()}
    get = lambda binding: bypath[str(Path(binding['path']))]
    complete, jobs = get(plan['generation_complete']), get(plan['scoring_jobs'])
    require(len(complete['receipts']) == 30 and len(jobs['jobs']) == 30, 'Original all30 generation/scoring lineage')
    temporal = get(plan['temporal_analysis'])
    require(temporal['status'] == 'FIXED_STATIC_DYNAMIC_PAIR_RESPONSES_NOT_QUALITY' and len(temporal['rows']) == 4, 'Exact preceding fixed analysis')
    metrics, admissions = {}, []
    statistics_digest = None
    for case in plan['cases']:
        packet, metadata = get(case['metric']), get(case['metadata'])
        require(packet['status'] == 'OFFLINE_CAPTURE_METRICS_NOT_QUALITY_PASS' and packet['origin'] == metadata['origin'] == 'prospective_capture', 'Original metric packet only')
        require(packet['model_calls'] == packet['optimizer_updates'] == 0, 'Original dedicated metric role')
        require(packet['metadata_sha256'] == case['metadata']['sha256'] and packet['input_bundle_sha256'] == case['bundle']['sha256'], 'Packet input lineage')
        found = [r for r in complete['receipts'] if r['case_id'] == case['case_id'] and r['track'] == 'E9']
        job = [j for j in jobs['jobs'] if j['case_id'] == case['case_id'] and j['track'] == 'E9']
        require(len(found) == len(job) == 1, 'Unique original case receipt/job')
        receipt, job = found[0], job[0]
        require(receipt['status'] == 'GENERATION_COMPLETE' and receipt['frames'] == 60 and receipt['split'] == 'val'
                and receipt['mode'] == 'cold_self_history' and receipt['label_payload_reads'] == 0
                and receipt['cache_id'] == '95337d7cf22c4b16b4a7c3906ad40658', 'Original generation policy')
        require(receipt['file']['sha256'] == case['capture']['sha256'] and receipt['file']['bytes'] == case['capture']['bytes'], 'Exact current capture binding')
        for role in ('bundle', 'metadata'):
            require(Path(job[role]['path']) == Path(case[role]['path'])
                    and job[role]['sha256'] == case[role]['sha256'] and job[role]['bytes'] == case[role]['bytes'], 'Original scoring job binding')
        m = packet['metrics']
        for key in ('conditions_sha256', 'noise_sha256'):
            require(m[key] == metadata[key] == receipt[key], 'Conditions/noise lineage')
        definition = m['measurement_definition']
        require(definition['schema'] == 'c010_arm_motion_metrics_v1' and definition['fps'] == 15
                and definition['unique_committed_frames'] == 60
                and definition['target_digest_binds_normalized_labels_statistics_skeleton'], 'Original physical metric definition')
        source_digest = hashlib.sha256(json.dumps(metadata['source'], sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()
        require(definition['source_metadata_sha256'] == source_digest, 'Original source metadata digest')
        for key in ('statistics_sha256',):
            value = definition[key]
            require(type(value) is str and len(value) == 64 and all(c in '0123456789abcdef' for c in value), 'Nonempty statistical digest')
        if statistics_digest is None:
            statistics_digest = definition['statistics_sha256']
        require(definition['statistics_sha256'] == statistics_digest, 'Same effective statistics across all four packets')
        require(type(m['target_sha256']) is str and len(m['target_sha256']) == 64, 'Target digest required')
        for filename, digest in plan['metric_math_bindings'].items():
            require(packet['frozen_math_bindings'][filename] == digest, 'Original frozen metric math')
        metrics[case['name']] = m
        admissions.append(dict(name=case['name'], target_sha256=m['target_sha256'], statistics_sha256=statistics_digest,
                               source_metadata_sha256=source_digest, input_bundle_sha256=packet['input_bundle_sha256'], conditions_and_noise_match=True))
    rows = []
    for recording in ('val_chain_00000', 'val_chain_01000'):
        names = [recording+'_seed_'+str(seed)+'_E9' for seed in (1234, 4321)]
        first, second = (metrics[name] for name in names)
        require(first['target_sha256'] == second['target_sha256']
                and first['measurement_definition']['source_metadata_sha256'] == second['measurement_definition']['source_metadata_sha256'], 'Same target/statistics/skeleton per recording')
        pair = [r for r in temporal['rows'] if r['contrast'] == 'seed'
                and r['first'] == names[0]+'.npz' and r['second'] == names[1]+'.npz']
        require(len(pair) == 1, 'Exact same-source seed derivative pair')
        for order, derivative in enumerate(('velocity', 'acceleration', 'jerk'), 1):
            for kind, groups in plan['groups'].items():
                for group in groups:
                    found = [m for m in pair[0]['measurements']['temporal'] if m['kind'] == kind
                             and m['group'] == group and m['derivative_order'] == order]
                    require(len(found) == 1 and found[0]['frames'] == 60-order, 'Matched complete internal derivative support')
                    key = kind+'_'+derivative+'/full/'+group
                    t1, t2 = (m['self_motion'][key]['target_energy'] for m in (first, second))
                    require(math.isfinite(t1) and t1 >= 0 and t1 == t2, 'Same target derivative energy')
                    errors = [m['native173']['component_mse/'+key] for m in (first, second)]
                    value = split_error(errors[0], errors[1], found[0]['RMS'])
                    rows.append(dict(recording=recording, kind=kind, group=group, derivative_order=order,
                                     frames=60-order, units=found[0]['units']+' squared', target_energy=t1, **value))
    require(len(rows) == 48, 'All48 fixed derivative cells')
    primary = [r for r in rows if r['kind'] == 'gesture' and r['group'] in ('left_arm', 'right_arm') and r['derivative_order'] == 3]
    require(len(primary) == 4, 'All four frozen primary cells')
    return dict(status='FINITE_PAIRED_TARGET_ERROR_IDENTITY_NOT_QUALITY', admission=admissions, rows=rows,
                primary_claim=dict(cells=primary, all_four_V_majority=all(r['V_majority'] is True for r in primary)),
                boundary='M is error of a derivative-vector mean, not a realizable motion or population bias. V is finite disagreement, not population variance, avoidable error or causal jitter fraction.')
