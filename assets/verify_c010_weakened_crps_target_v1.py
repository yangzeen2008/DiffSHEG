"""Independent exact-polynomial stationarity and affine-sign readback."""
from pathlib import Path
from fractions import Fraction as F
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_weakened_crps_target_20261025'
def read(p):return json.loads(p.read_text('utf8'))
def main():
    plan=read(OUT/'frozen_plan_v1.json');target=read(OUT/'population_target_certificate_v1.json')
    result=read(OUT/'symbolic_signal_and_decision_v1.json')
    for row in plan['input_bindings']:
        p=Path(row['path']);assert p.stat().st_size==row['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
    # Differentiate the saved risk polynomial in q, without using analyzer helpers.
    terms={tuple(map(int,k.split(','))):F(v) for k,v in target['risk_polynomial'].items()}
    dq={}
    for (p,q,l),v in terms.items():
        if q:dq[p,q-1,l]=q*v
    assert dq=={(0,0,0):F(1),(0,0,1):-F(1),(1,0,0):-F(2),(0,1,1):F(2)}
    # 2lambda*qstar = 2p+lambda-1 exactly cancels all terms.
    residual=dict(dq);del residual[(0,1,1)]
    for k,v in {(1,0,0):F(2),(0,0,1):F(1),(0,0,0):-F(1)}.items():residual[k]=residual.get(k,F(0))+v
    assert not any(residual.values())
    # Explicit KKT nonnegative excess certificates for delta=(1-lambda)/2.
    kkt=dict(lower_branch='lambda*q^2+2*(delta-p)*q >=0 when p<=delta and q>=0',
        interior_branch='lambda*(q-qstar)^2 >=0',
        upper_branch='lambda*(1-q)^2+2*(p-(1-delta))*(1-q) >=0 when p>=1-delta and q<=1',
        CDF_feasibility='clipped affine map of a monotone right-continuous CDF is again a CDF')
    old=read(ROOT/'logs/c010_physical_feature_crps_20261025/saved_pair_feature_crps_v1.json')
    indexed={(r['kind'],r['arm'],r['scope'],d['draw']):d for r in old['rows'] for d in r['draws']}
    restored=0;existing=0
    for r in result['rows']:
        key=r['kind'],r['arm'],r['scope'],r['draw'];d=indexed[key]
        k=d['original_RMS']*d['squared_RMS_gradient_norm']
        assert k==r['K'] and r['constant']==-k and abs(r['lambda_coefficient'])==k and k>0
        if r['lambda_coefficient']>0:
            assert d['scalar_energy_derivative']==0 and r['own_deviation_slope_form']=='-K*(1-lambda)';restored+=1
        else:
            assert d['scalar_energy_derivative']!=0 and r['own_deviation_slope_form']=='-K*(1+lambda)';existing+=1
    assert (restored,existing)==(21,19)
    protected={
        'article/thesis_draft.md':'35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a',
        'article/experiment_results.md':'b9f0f6141b2a0f67d5c7e5645df718cee95cb4817d47dc1fcb2e4daef7b5048f',
        'logs/c010_arm_eight_update_screen_20261025/actual_run/gate_result_inclusive_timing_v2.json':'b7e9e6dc116014a9838b3526fb5c3a29568efa97f437c3ec1c38e3e7739edbcf'}
    for p,h in protected.items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h
    assert not any(n.split('.')[0] in ('numpy','scipy','torch','models','trainers','datasets') for n in sys.modules)
    receipt=dict(status='POPULATION_CDF_STATIONARITY_AND_ALL_SYMBOLIC_SIGNS_PASS',
        exact_risk_derivative_and_stationarity_verified=True,KKT_branch_certificates=kkt,
        affine_saved_draw_rows_verified=40,restored_signs=restored,retained_signs=existing,
        no_candidate_lambda_evaluated=True,no_numeric_resolution_or_parameter_guarantee=True,
        original_inputs_articles_and_old_gate_unchanged=True,new_model_calls=0,new_autodiff_calls=0,new_model_VJPs=0,
        new_generated_motion=0,optimizer_updates=0)
    with (OUT/'completion_readback_v1.json').open('x',encoding='utf8') as f:json.dump(receipt,f,indent=2,allow_nan=False)
    print(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
