"""Only new cache provenance/pair/barrier checks, no GT or old suites."""
import copy
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import require,bounded_json,file_binding
from utils.c010_range_finite_readback_v1 import read
from utils.c010_cached_baseline_pair_v1 import verify_pair_arrays,verify_baseline_manifest,score_barrier


def main():
    out=ROOT/'logs/c010_cached_baseline_CPU_20261026';out.mkdir(exist_ok=False)
    design=read(ROOT/'logs/c010_common_direction_design_20261026/saved_baseline_reuse_manifest_v1.json');row=design['cases'][0]
    m=read(row['baseline_manifest_binding']['path']);plus_manifest=read(ROOT/'logs/c010_interior_finite_real_20261025T232006Z/actual_run/plus/capture_manifest_v1.json')
    bindings=[row['baseline_manifest_binding'],row['baseline_arrays_binding'],plus_manifest['arrays_binding']]
    for b in bindings:require(file_binding(b['path'])==b,'Old complete control bytes intact')
    with np.load(row['baseline_arrays_binding']['path'],allow_pickle=False) as z:base={k:z[k].copy() for k in z.files}
    with np.load(plus_manifest['arrays_binding']['path'],allow_pickle=False) as z:plus={k:z[k].copy() for k in z.files}
    verify_baseline_manifest(m,row,design['expected_original_parameter_hash']);verify_pair_arrays(base,plus);checks=['valid_existing_cached_pair']
    bad=copy.deepcopy(row);bad['identity']['seed']+=1
    try:verify_baseline_manifest(m,bad,design['expected_original_parameter_hash'])
    except ValueError:checks.append('cached_identity_mismatch_rejected')
    bad={k:v.copy() for k,v in plus.items()};key=next(k for k in bad if k.startswith('noise_initial_'));bad[key].flat[0]+=1
    try:verify_pair_arrays(base,bad)
    except ValueError:checks.append('raw_noise_mismatch_rejected')
    try:score_barrier(dict(failure=None,actual_fields=4800,cases=[]))
    except ValueError:checks.append('incomplete_capture_blocks_target_access')
    require(len(checks)==4,'Four new cache-reuse checks')
    bounded_json(out/'CPU_result_v1.json',dict(status='NEW_CACHED_BASELINE_PAIR_CPU4_PASS',check_count=4,checks=checks,
        new_model_calls=0,new_AD=0,new_target_archive_parses=0,new_label_payload_reads=0,committed_updates=0,
        source_bindings=[file_binding(__file__),file_binding(ROOT/'utils/c010_cached_baseline_pair_v1.py')]+bindings))
    print('NEW_CACHED_BASELINE_PAIR_CPU4_PASS')


if __name__=='__main__':main()
