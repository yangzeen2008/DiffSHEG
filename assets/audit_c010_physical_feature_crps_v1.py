"""Exact/scalar audit of physical-feature distribution scoring; stdlib only.

No metrics/arrays/cotangents are recomputed. Fixed values and norm-squares
come from the previously independently accepted energy-moment readback.
"""
from pathlib import Path
from fractions import Fraction as F
import hashlib
import itertools
import json
import math
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'logs/c010_conditional_energy_moments_20261025'
OUT=ROOT/'logs/c010_physical_feature_crps_20261025'
def read(p):return json.loads(Path(p).read_text('utf8'))
def bind(p):
    p=Path(p);data=p.read_bytes()
    return dict(path=str(p),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
def check(row):assert bind(row['path'])==row,'Changed evidence '+row['path']
def save(n,value):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
def sg(x):return 1 if x>0 else (-1 if x<0 else 0)
def fair(a,b,y):return (abs(a-y)+abs(b-y)-abs(a-b))/2
def interval(a,b,y):return max(min(a,b)-y,y-max(a,b),0)
def risk(q,p):return sum(w1*w2*wy*fair(a,b,y) for (a,w1),(b,w2),(y,wy) in itertools.product(q,q,p))
def cdf_distance(q,p):
    grid=sorted(set(v for v,w in q+p));total=F(0)
    for l,r in zip(grid[:-1],grid[1:]):
        fq=sum(w for v,w in q if v<=l);fp=sum(w for v,w in p if v<=l)
        total+=(r-l)*(fq-fp)**2
    return total

def main():
    began=time.monotonic();OUT.mkdir(exist_ok=False)
    previous=read(OLD/'final_handoff_v1.json');known={r['path']:r for r in previous['artifacts']}
    names=('saved_pair_moment_result_v1.json','completion_readback_v1.json','formula_and_counterexample_v1.json','frozen_plan_v1.json')
    inputs=[bind(Path(__file__)),bind(OLD/'final_handoff_v1.json')]+[known[str(OLD/n)] for n in names]
    save('frozen_plan_v1.json',dict(status='FIXED_SCALAR_FEATURE_DISTRIBUTION_AUDIT',input_bindings=inputs,
        formula='fCRPS2(u1,u2;y)=0.5*(abs(u1-y)+abs(u2-y)-abs(u1-u2)), u=g(X)=physical RMS squared',
        same_condition_and_independent_draws_required=True,
        scope='Same20 previously frozen energy coordinates and40 correlated draw readouts from one Wayne16 pair; per-feature contributions only',
        new_information='Distinguish scalar feature distributions, not merely their means; no claim of identifying full trajectories or joint feature law',
        prior_values_known=True,plan_frozen_before_new_CRPS_computation=True,
        synthetic_cases='Exactly two prior moment examples: constant feature1 vs0/2 mixture; true0/2 law vs deterministic1. Enumerate iid triples and exact CDF-distance integrals.',
        gradient='0.5*(sign(ui-y)-sign(ui-uj))*2*RMS_i, chained with saved cotangent squared norm',
        nonsmooth_rule='Mark unresolved if pair/target energy gap <=1e-10*(1+max energies); do not select a subgradient',
        sign_tolerance='1e-8+1e-7*abs(RMS deviation), reused from prior readout',
        decision='Mixture discrimination alone does not qualify the proposal if the saved problematic straddling pair has zero local feature gradient; preserve both useful and blind coordinates. No model trial queued.',
        general_boundaries=['For distinct M samples, an extreme sample beyond the observed target has zero own fair-CRPS scalar derivative; derive without sampling larger ensembles',
            'Weakening spread coefficient to lambda/2,0<lambda<1: uniform true[0,2], candidate[1-a,1+a] has risk1/2+a^2/6-lambda*a/3. Verify symbolic complete-square, choose no lambda.'],
        primary_sources=[dict(url='https://empslocal.ex.ac.uk/people/staff/ferro/Publications/ferro2013.pdf',scope='Fair iid ensemble scores; published2014'),
            dict(url='https://arxiv.org/html/2412.15832v1',scope='AIFS-CRPS section2.2 eq2-4, known fair-score degeneracy and almost-fair alternative')],
        limits=dict(seconds=30,output_bytes=1<<20),model_calls=0,new_autodiff_calls=0,new_model_VJPs=0,
        new_generated_motion=0,optimizer_updates=0,no_weight_or_seed_search=True,no_queued_actions=True))
    for row in inputs:check(row)
    audit=read(OLD/'completion_readback_v1.json');source=read(OLD/'saved_pair_moment_result_v1.json')
    assert audit['status']=='SAVED_MOMENT_FORMULA_AND_LOCAL_SIGNS_PASS' and audit['saved_cotangent_dot_products']==40
    true_constant=[(F(1),F(1))];mixture=[(F(0),F(1,2)),(F(2),F(1,2))]
    examples=[]
    for name,p,q in [('static_overactive_mixture',true_constant,mixture),('collapsed_feature_variance',mixture,true_constant)]:
        rp=risk(p,p);rq=risk(q,p);integral=cdf_distance(q,p)
        assert rq-rp==integral==F(1,2)
        rows=[dict(draw1=str(a),draw2=str(b),target=str(y),probability=str(w1*w2*wy),score=str(fair(a,b,y)))
              for (a,w1),(b,w2),(y,wy) in itertools.product(q,q,p)]
        assert all(fair(a,b,y)==interval(a,b,y) for (a,w1),(b,w2),(y,wy) in itertools.product(q,q,p))
        examples.append(dict(name=name,true_risk=str(rp),alternative_risk=str(rq),excess_risk=str(integral),iid_alternative_rows=rows))
    # Exact polynomial certificate R(a,lambda) = R_min(lambda)+(a-lambda)^2/6.
    original={(0,0):F(1,2),(2,0):F(1,6),(1,1):-F(1,3)}
    right={(0,0):F(1,2),(0,2):-F(1,6)}
    for k,v in {(2,0):F(1,6),(1,1):-F(1,3),(0,2):F(1,6)}.items():right[k]=right.get(k,F(0))+v
    right={k:v for k,v in right.items() if v};assert original==right
    excess={(0,0):F(2,3)-F(1,2),(0,1):-F(1,3),(0,2):F(1,6)}
    assert excess=={(0,0):F(1,6),(0,1):-F(1,3),(0,2):F(1,6)}
    symbolic=dict(uniform_true_support=[0,2],candidate_support='[1-a,1+a],0<=a<=1',
        changed_loss='E abs(U-Y) - lambda/2*E abs(U-Uprime)',lambda_domain='0<lambda<1; none selected',
        exact_risk='1/2+a^2/6-lambda*a/3',unique_minimum_over_uniform_family='a=lambda',
        truth_risk_minus_family_minimum='(1-lambda)^2/6 > 0',coefficient_identity_verified=True,
        general_M_extreme_derivative='sign(ui-y)/M - sum_{j!=i}sign(ui-uj)/(M*(M-1)) = 0 for unique maximum above y or unique minimum below y',
        no_larger_sample_generated=True,no_lambda_selected_or_scanned=True)
    prior_physical=read(OLD/'formula_and_counterexample_v1.json')
    physical=[dict(feature=f,true_risk=0.,bad_mixture_risk=g/2)
              for f,g in zip(prior_physical['physical_features'],prior_physical['physical_true_mean'])]
    save('exact_distribution_and_boundary_v1.json',dict(status='SCALAR_DISTRIBUTION_DISCRIMINATION_AND_FAIR_PAIR_BLIND_SPOT',
        exact_cases=examples,previous_physical_mixture_risks=physical,
        two_sample_identity='fCRPS2=distance(y,[min(u1,u2),max(u1,u2)])',
        weakened_spread_symbolic_certificate=symbolic))
    results=[]
    for row in source['rows']:
        a,b=[d['original_RMS'] for d in row['draws']];c=row['draws'][0]['target_RMS']
        values=[a*a,b*b];truth=c*c;eps=1e-10*(1+max(values+[truth]))
        gaps=[abs(values[0]-values[1])]+[abs(u-truth) for u in values]
        smooth=min(gaps)>eps
        score=fair(values[0],values[1],truth);distance=interval(*values,truth)
        assert abs(score-distance)<=1e-10*(1+max(values+[truth]))
        ds=[]
        for i,d in enumerate(row['draws']):
            beta=(sg(values[i]-truth)-sg(values[i]-values[1-i]))/2 if smooth else None
            coefficient=2*d['original_RMS']*beta if smooth else None
            slope=-sg(d['signed_RMS_gap'])*coefficient*d['squared_RMS_gradient_norm'] if smooth else None
            tol=1e-8+1e-7*abs(d['signed_RMS_gap'])
            status=('unresolved_nonsmooth' if not smooth else ('increase' if slope>tol else ('decrease' if slope < -tol else 'numerical_zero')))
            ds.append(dict(draw=i+1,original_RMS=d['original_RMS'],target_RMS=c,energy=values[i],target_energy=truth,
                squared_RMS_gradient_norm=d['squared_RMS_gradient_norm'],signed_RMS_gap=d['signed_RMS_gap'],
                scalar_energy_derivative=beta,RMS_derivative=coefficient,own_absolute_RMS_deviation_slope=slope,own_deviation_sign=status,
                prior_product_own_deviation_sign=d['own_deviation_sign']))
        results.append(dict(kind=row['kind'],arm=row['arm'],scope=row['scope'],fair_pair_score=score,interval_distance=distance,
            strictly_straddles=values[0]<truth<values[1] or values[1]<truth<values[0],smooth=smooth,draws=ds))
    counts={kind:{s:sum(d['own_deviation_sign']==s for r in results if r['kind']==kind for d in r['draws'])
                 for s in ('increase','decrease','numerical_zero','unresolved_nonsmooth')} for kind in ('amplitude_abs_error','own_jerk_RMS')}
    straddles=[r for r in results if r['strictly_straddles']]
    assert len(results)==20 and len(straddles)==1
    assert straddles[0]['kind']=='amplitude_abs_error' and straddles[0]['arm']=='right_arm' and straddles[0]['scope']=='block5'
    assert all(d['RMS_derivative']==0 and d['prior_product_own_deviation_sign']=='increase' for d in straddles[0]['draws'])
    assert abs(straddles[0]['fair_pair_score'])<1e-10
    assert not any(n.split('.')[0] in ('numpy','scipy','torch','models','trainers','datasets') for n in sys.modules)
    for row in inputs:check(row)
    assert time.monotonic()-began<30
    report=dict(status='FEATURE_CRPS_DISTINGUISHES_MIXTURE_BUT_FIXED_PAIR_CORRECTION_INCOMPLETE',
        source_identity=source['source_identity'],pair_seed=source['pair_seed'],feature_coordinates=20,correlated_draw_readouts=40,
        per_feature_own_deviation_counts=counts,problematic_straddling_feature=straddles,
        rows=results,new_real_metrics_computed=0,new_cotangents_computed=0,
        not_a_full_motion_or_joint_feature_score=True,no_joint_direction_or_weights_selected=True,
        original_scientific_inputs_unchanged=True,old_gate_status='REGRESSION_STOP',model_calls=0,new_autodiff_calls=0,new_model_VJPs=0,
        new_generated_motion=0,optimizer_updates=0,wall_seconds=time.monotonic()-began,training_admission=False,queued_actions=[])
    save('saved_pair_feature_crps_v1.json',report)
    assert sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<1<<20
    print(json.dumps({k:report[k] for k in ('status','per_feature_own_deviation_counts','wall_seconds')},indent=2))

if __name__=='__main__':main()
