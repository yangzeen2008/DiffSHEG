"""New cache-reuse checks only; original own-history verifier stays unchanged."""
import numpy as np
from utils.c010_es_owned_process import require


def verify_pair_arrays(baseline,candidate):
    from utils.c010_arm_zero_update_pipeline import _verify_arrays
    from utils.c010_range_finite_readback_v1 import layout
    require(set(baseline)==set(candidate),'Same complete34 observation fields')
    before=_verify_arrays(baseline,np);after=_verify_arrays(candidate,np)
    require(all(np.array_equal(candidate[k],baseline[k]) for k in baseline if k.startswith(('reference_','noise_'))),'All cached reference and noise arrays match new candidate')
    _,ids=layout();arm={3*i+j for i in ids for j in range(3)};protected=[i for i in range(192) if i not in arm]
    for arrays in (baseline,candidate):
        for i in range(4):
            for kind in ('window','prefix'):
                require(np.array_equal(arrays[f'candidate_{kind}_{i}'][...,protected],arrays[f'reference_{kind}_{i}'][...,protected]),'All168 cached and new protected coordinates')
    return dict(baseline=before,candidate=after)


def verify_baseline_manifest(manifest,row,expected_hash):
    require(manifest['identity']==row['identity'] and manifest['point']=='baseline'
        and manifest['parameters_hash']==manifest['source_parameters_hash']==expected_hash
        and manifest['own_history_verified'] and manifest['source_unchanged'] and manifest['copy_unchanged']
        and manifest['AD']==manifest['optimizer_instances']==manifest['committed_updates']==0
        and manifest['conditions_sha256']==row['baseline_conditions_sha256'] and manifest['noise_sha256']==row['baseline_noise_sha256'],
        'Exact immutable cache provenance, source and noise')


def score_barrier(worker):
    require(worker['failure'] is None and worker['actual_fields']==6400 and len(worker['cases'])==4
        and [r['case'] for r in worker['cases']]==[f'source_{i:02d}_plus' for i in range(4)]
        and worker['AD']==worker['optimizer_instances']==worker['committed_updates']==worker['target_archive_parses']==0
        and worker['all_original_states_unchanged'] and worker['all_point_copies_unchanged'],'All four complete immutable cases before cached target access')
