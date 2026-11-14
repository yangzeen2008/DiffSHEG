"""Saved scalar/product and cotangent readback; no new derivatives or models."""
from pathlib import Path
import hashlib
import json
import math
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_conditional_energy_moments_20261025'
OLD=ROOT/'logs/c010_real_pair_endpoint_directions_20261025/corrected_v2'
def read(p):return json.loads(p.read_text('utf8'))
def main():
    plan=read(OUT/'frozen_plan_v1.json');report=read(OUT/'saved_pair_moment_result_v1.json');previous=read(OLD/'directional_result_v1.json')
    for row in plan['input_bindings']:
        p=Path(row['path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'] and p.stat().st_size==row['bytes']
    lookup={(r['draw'],r['arm'],r['kind'],r['scope']):j for j,r in enumerate(previous['rows'])}
    max_relative=0.;count=0;increases=[]
    with np.load(OLD/'endpoint_directions_and_metric_gradients_v1.npz',allow_pickle=False) as archive:
        for row in report['rows']:
            values=[d['original_RMS'] for d in row['draws']];target=row['draws'][0]['target_RMS']
            expected_product=(values[0]**2-target**2)*(values[1]**2-target**2)
            assert expected_product==row['cross_product_value']
            for d,item in enumerate(row['draws']):
                a=values[d];b=values[1-d];h=1e-20
                # Complex-step checks the new scalar polynomial independently.
                derivative=(((a+1j*h)**2-target**2)*(b*b-target*target)).imag/h
                err=abs(derivative-item['product_gradient_coefficient'])/(1+abs(derivative))
                max_relative=max(max_relative,err);assert err<1e-12
                j=lookup[d+1,row['arm'],row['kind'],row['scope']]
                raw=[archive[f'metric_gradient_{j:03}_{k}'] for k in (1,2)]
                assert np.count_nonzero(raw[1-d])==0,'No other-draw metric dependency'
                direction_sign=math.copysign(1,a-target)
                rms_grad=[direction_sign*g if row['kind']=='amplitude_abs_error' else g for g in raw]
                direction=[-derivative*g for g in rms_grad]
                absolute_grad=[direction_sign*g for g in rms_grad]
                dot=math.fsum(float(np.sum(g*v)) for g,v in zip(absolute_grad,direction))
                recorded=item['own_absolute_RMS_deviation_slope']
                assert abs(dot-recorded)<1e-10+1e-12*max(abs(dot),abs(recorded))
                if dot>1e-8+1e-7*abs(a-target):increases.append(dict(draw=d+1,arm=row['arm'],scope=row['scope'],kind=row['kind']))
                count+=1
    assert count==40 and len(increases)==2
    assert all(r['kind']=='amplitude_abs_error' and r['arm']=='right_arm' and r['scope']=='block5' for r in increases)
    assert not any(n.split('.')[0] in ('torch','models','trainers','datasets') for n in sys.modules)
    audit=dict(status='SAVED_MOMENT_FORMULA_AND_LOCAL_SIGNS_PASS',scalar_complex_step_checks=count,
        saved_cotangent_dot_products=count,max_scalar_derivative_scaled_difference=max_relative,
        original_inputs_unchanged=True,per_feature_local_conflicts=increases,
        no_joint_direction_checked=True,no_parameter_or_quality_guarantee=True,
        new_model_calls=0,new_autodiff_calls=0,new_model_VJPs=0,optimizer_updates=0,new_generated_motion=0)
    with (OUT/'completion_readback_v1.json').open('x',encoding='utf8') as f:json.dump(audit,f,indent=2,allow_nan=False)
    print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
