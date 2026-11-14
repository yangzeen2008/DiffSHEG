"""Independent NumPy dot-product readback; no Torch or derivative recomputation."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'logs/c010_real_pair_endpoint_directions_20261025'
OUT=BASE/'corrected_v2'


def main():
    read=lambda p:json.loads(p.read_text('utf8'))
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    plan=read(OUT/'frozen_plan_v1.json');result=read(OUT/'directional_result_v1.json')
    for item in plan['input_bindings']:
        path=Path(item['path']);assert sha(path)==item['sha256'] and path.stat().st_size==item['bytes'],str(path)
    failedplan=read(BASE/'frozen_plan_v1.json')
    assert sha(BASE/'failed_analyzer_v1.py')==failedplan['input_bindings'][0]['sha256']
    names=('full_ES','attraction_only','repulsion_contribution')
    arm={3*j+k for j in (3,4,5,6,25,26,27,28) for k in range(3)}
    protected=[j for j in range(192) if j not in arm]
    errors=[];decomp=[];unchanged=0
    with np.load(OUT/'endpoint_directions_and_metric_gradients_v1.npz',allow_pickle=False) as saved,np.load(BASE/'endpoint_directions_and_metric_gradients_v1.npz',allow_pickle=False) as failed:
        assert set(saved.files)==set(failed.files) and len(saved.files)==134
        for key in saved.files:
            assert np.array_equal(saved[key],failed[key]),key
            assert saved[key].shape==(1,60,192) and np.isfinite(saved[key]).all(),key
            assert np.count_nonzero(saved[key][...,protected])==0,key
            unchanged+=1
        for i in (1,2):
            decomp.append(float(np.max(np.abs(saved[f'direction_full_ES_{i}']-saved[f'direction_attraction_only_{i}']-saved[f'direction_repulsion_contribution_{i}']))))
        for j,row in enumerate(result['rows']):
            for name in names:
                dot=sum(float(np.sum(saved[f'metric_gradient_{j:03}_{i}']*saved[f'direction_{name}_{i}'])) for i in (1,2))
                expected=row['directions'][name]['AD_slope']
                error=abs(dot-expected);errors.append(error)
                assert error<=1e-9+1e-11*abs(expected),(row['key'],name,error)
                fd=row['directions'][name]['finite_difference_slope']
                assert abs(dot-fd)<=1e-6+1e-5*max(abs(dot),abs(fd))
    assert len(errors)==192 and max(decomp)<1e-10
    counts={kind:sum(v['kind']==kind and v['directions']['full_ES']['sign']=='increase' for v in result['rows'])
            for kind in ('pose_RMS','own_jerk_RMS','GT_jerk_error_RMS','amplitude_abs_error')}
    assert counts=={'pose_RMS':1,'own_jerk_RMS':5,'GT_jerk_error_RMS':4,'amplitude_abs_error':10}
    assert not any(v['directions'][n]['sign']=='numerically_unresolved' for v in result['rows'] for n in names)
    assert not any(n.split('.')[0] in ('torch','models','trainers','datasets') for n in sys.modules)
    receipt=dict(status='NUMPY_DIRECTIONAL_READBACK_PASS_NOT_MODEL_OR_QUALITY_GATE',metric_rows=64,dot_products_checked=192,
        archive_arrays_bitwise_equal_before_and_after_lossless_compression=unchanged,
        maximum_dot_product_difference=max(errors),maximum_direction_decomposition_error=max(decomp),
        nonarm_endpoint_coordinates_zero=True,full_ES_increase_counts=counts,
        original_uncompressed_bytes=(BASE/'endpoint_directions_and_metric_gradients_v1.npz').stat().st_size,
        corrected_compressed_bytes=(OUT/'endpoint_directions_and_metric_gradients_v1.npz').stat().st_size,
        original_output_budget_failure_preserved=True,model_calls=0,model_VJPs=0,optimizer_updates=0,
        no_parameter_update_or_real_quality_inference=True)
    with (OUT/'numpy_readback_v1.json').open('x',encoding='utf8') as stream:json.dump(receipt,stream,ensure_ascii=False,indent=2)
    print(json.dumps(receipt,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
