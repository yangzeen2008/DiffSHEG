"""Four new two-point scoring checks using only the old exposed source archive."""
import copy
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import require,bounded_json,file_binding
from utils.c010_range_finite_readback_v1 import read
from utils.c010_transfer_pair_score_v1 import amplitude_pair,decide


def main():
    out=ROOT/'logs/c010_transfer_pair_CPU_20261026';out.mkdir(exist_ok=False)
    old=ROOT/'logs/c010_interior_finite_real_20261025T232006Z';p=read(old/'enabled_protocol_v1.json')
    b=p['target_archive_binding'];require(file_binding(b['path'])==b,'Only already-used source0 cached target')
    with np.load(b['path'],allow_pickle=False) as z:target=z['target'].copy();mean=z['mean'].copy();std=z['std'].copy()
    motions={};bindings=[]
    for point in ('baseline','plus'):
        b2=read(old/'actual_run'/point/'capture_manifest_v1.json')['arrays_binding'];require(file_binding(b2['path'])==b2,'Old completed motion')
        with np.load(b2['path'],allow_pickle=False) as z:motions[point]=z['candidate_committed'].copy()
        bindings.append(b2)
    import torch
    torch.set_num_threads(2)
    rows=amplitude_pair(motions,target,mean,std);prior=read(old/'actual_run/native_amplitude_readback_v1.json')['rows']
    difference=max(abs(r['amplitude_radians'][k]-next(x for x in prior if (x['start'],x['stop'],x['group'])==(r['start'],r['stop'],r['group']))['amplitude_radians'][k]) for r in rows for k in ('baseline','plus','target'))
    metrics={k:read(old/'actual_run/CPU_readback_v1.json')['point_metrics'][k] for k in ('baseline','plus')};gate=read(p['rule_binding']['path'])['numeric_gate']
    require(difference<1e-12 and decide(metrics,rows,gate)['status']=='FIXED_DIRECTION_PAIR_SUPPORTED','Same actual14 scalar values and supported pair')
    checks=['two_point_native14_parity_and_supported_pair']
    bad=copy.deepcopy(rows);bad[0]['absolute_GT_errors_radians']['plus']=bad[0]['absolute_GT_errors_radians']['baseline']+1e-9
    require(decide(metrics,bad,gate)['status']=='FIXED_DIRECTION_PAIR_NOT_SUPPORTED','No native tolerance added');checks.append('tiny_native_regression_rejected')
    equal=copy.deepcopy(metrics);equal['plus']['range']=equal['baseline']['range']
    require(not decide(equal,rows,gate)['range_down'],'Unresolved range cannot pass');checks.append('no_range_benefit_rejected')
    try:decide(metrics,rows[:-1],gate)
    except ValueError:checks.append('missing_native_coordinate_rejected')
    require(len(checks)==4 and not torch.cuda.is_initialized(),'Four new paired scoring checks, no GPU')
    paths=[__file__,ROOT/'utils/c010_transfer_pair_score_v1.py',old/'actual_run/native_amplitude_readback_v1.json',old/'actual_run/CPU_readback_v1.json',p['rule_binding']['path']]
    bounded_json(out/'CPU_result_v1.json',dict(status='NEW_TRANSFER_PAIR_CPU4_PASS',check_count=4,checks=checks,max_native_parity_error=difference,
        cached_source0_TRAIN_target_archive_parses=1,new_cohort_label_payload_parses=0,new_model_calls=0,new_AD=0,committed_updates=0,
        old_interface_and_lifecycle_suites_not_rerun=True,source_bindings=[file_binding(x) for x in paths]+bindings))
    print(dict(status='NEW_TRANSFER_PAIR_CPU4_PASS',native_parity_error=difference,new_cohort_label_reads=0))


if __name__=='__main__':main()
