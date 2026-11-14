"""Exact rational piecewise-derivative check; no model/metric recomputation."""
from pathlib import Path
from fractions import Fraction as F
import hashlib
import json
import math
import sys

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_physical_feature_crps_20261025'
def read(p):return json.loads(p.read_text('utf8'))
def sgn(v):return int(v>0)-int(v<0)
def main():
    plan=read(OUT/'frozen_plan_v1.json');result=read(OUT/'saved_pair_feature_crps_v1.json')
    for row in plan['input_bindings']:
        p=Path(row['path']);assert p.stat().st_size==row['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
    def score(a,b,y):return (abs(a-y)+abs(b-y)-abs(a-b))/2
    checked=0;zeros=0;decreases=0;maxdiff=0.
    for row in result['rows']:
        u=[F.from_float(x['energy']) for x in row['draws']];y=F.from_float(row['draws'][0]['target_energy'])
        assert row['smooth']
        lower,upper=sorted(u);closed=max(lower-y,y-upper,F(0))
        assert score(*u,y)==closed
        for i,item in enumerate(row['draws']):
            step=min(abs(u[i]-y),abs(u[i]-u[1-i]))/4
            assert step>0
            plus=list(u);minus=list(u);plus[i]+=step;minus[i]-=step
            derivative=(score(*plus,y)-score(*minus,y))/(2*step)
            assert derivative==F.from_float(item['scalar_energy_derivative'])
            rms_coefficient=float(derivative)*2*item['original_RMS']
            assert rms_coefficient==item['RMS_derivative']
            slope=-sgn(item['signed_RMS_gap'])*rms_coefficient*item['squared_RMS_gradient_norm']
            maxdiff=max(maxdiff,abs(slope-item['own_absolute_RMS_deviation_slope']))
            assert slope==item['own_absolute_RMS_deviation_slope']
            assert slope<=0
            zeros+=derivative==0;decreases+=slope<0;checked+=1
    assert checked==40 and zeros==21 and decreases==19
    # independent finite-law expectation via the expected CRPS CDF integral
    boundary=read(OUT/'exact_distribution_and_boundary_v1.json')
    for case in boundary['exact_cases']:
        table=case['iid_alternative_rows']
        assert sum(F(x['probability']) for x in table)==1
        total=sum(F(x['probability'])*F(x['score']) for x in table)
        assert total==F(case['alternative_risk'])
        assert F(case['alternative_risk'])-F(case['true_risk'])==F(case['excess_risk'])==F(1,2)
    protected={
        'article/thesis_draft.md':'35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a',
        'article/experiment_results.md':'b9f0f6141b2a0f67d5c7e5645df718cee95cb4817d47dc1fcb2e4daef7b5048f',
        'logs/c010_arm_eight_update_screen_20261025/actual_run/gate_result_inclusive_timing_v2.json':'b7e9e6dc116014a9838b3526fb5c3a29568efa97f437c3ec1c38e3e7739edbcf'}
    for p,h in protected.items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h
    assert not any(n.split('.')[0] in ('numpy','scipy','torch','models','trainers','datasets') for n in sys.modules)
    receipt=dict(status='EXACT_PIECEWISE_DERIVATIVE_AND_SAVED_SIGN_READBACK_PASS',
        scalar_piecewise_derivatives_checked=checked,zero_scalar_derivatives=zeros,own_deviation_decreases=decreases,
        maximum_saved_slope_difference=maxdiff,energy_scalar_perturbations=80,new_motion_perturbations=0,
        frozen_inputs_articles_and_old_gate_unchanged=True,new_model_calls=0,new_autodiff_calls=0,new_model_VJPs=0,
        new_generated_motion=0,optimizer_updates=0,no_joint_parameter_or_quality_claim=True)
    with (OUT/'completion_readback_v1.json').open('x',encoding='utf8') as f:json.dump(receipt,f,indent=2,allow_nan=False)
    print(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
