"""Closed-form target and signal tradeoff, no coefficient selection.

Pure stdlib. Reuse accepted scalar values and cotangent norms, not arrays,
models, motion metrics, new derivatives or optimization.
"""
from pathlib import Path
from fractions import Fraction as F
import hashlib
import json
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'logs/c010_physical_feature_crps_20261025'
OUT=ROOT/'logs/c010_weakened_crps_target_20261025'
def read(p):return json.loads(Path(p).read_text('utf8'))
def binding(p):
    p=Path(p);raw=p.read_bytes()
    return dict(path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def check(row):assert binding(row['path'])==row,'Changed input '+row['path']
def save(n,x):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def add(*ps):
    out={}
    for p in ps:
        for k,v in p.items():out[k]=out.get(k,F(0))+v
    return {k:v for k,v in out.items() if v}
def mul(p,q):
    out={}
    for k,v in p.items():
        for j,w in q.items():
            key=tuple(a+b for a,b in zip(k,j));out[key]=out.get(key,F(0))+v*w
    return {k:v for k,v in out.items() if v}
def scale(p,a):return {k:v*a for k,v in p.items() if v*a}
def serialized(p):return {','.join(map(str,k)):str(v) for k,v in sorted(p.items())}

def main():
    began=time.monotonic();OUT.mkdir(exist_ok=False)
    old=read(OLD/'final_handoff_v1.json');known={r['path']:r for r in old['artifacts']}
    names=['frozen_plan_v1.json','saved_pair_feature_crps_v1.json','exact_distribution_and_boundary_v1.json','completion_readback_v1.json']
    trade=ROOT/'logs/c010_arm_screen_tradeoff_20261025/descriptive_result_v1.json'
    inputs=[binding(Path(__file__)),binding(OLD/'final_handoff_v1.json')]+[known[str(OLD/n)] for n in names]+[binding(trade)]
    save('frozen_plan_v1.json',dict(status='GENERAL_TARGET_AND_SYMBOLIC_SIGNAL_AUDIT',input_bindings=inputs,
        family='R_lambda(Q,P)=E abs(U-Y)-lambda/2*E abs(U-Uprime), 0<lambda<1',
        question='Identify the exact target law and restored local signal without selecting lambda or treating finite scalar signs as quality proof',
        hypotheses='Conditional scalar laws have finite first moments; same-C iid U,Uprime independent of Y. Continuous/atomless assumptions explicitly limited to quantile/TV equalities.',
        intended_certificate='Risk CDF integrand p+(1-lambda-2p)q+lambda*q^2 has unique clipped minimum q=clip((p-(1-lambda)/2)/lambda,0,1)',
        actual_readout='For the same20 physical energy features and40 saved draw readouts, keep each own-absolute-RMS-deviation slope as an affine expression in lambda, no joint weighting',
        prior_values_known=True,plan_frozen_before_new_target_and_affine_coefficients=True,
        develop_context='Reuse 8-step screen summary only; no new case aggregation or source quality measurement',
        no_lambda_value_evaluated=True,no_lambda_or_seed_search=True,no_new_motion_or_derivatives=True,
        decision='Without a justified tail-discard objective, do not promote this family as a calibration-preserving fix. Keep local signal benefits and population target change separate.',
        limits=dict(seconds=30,output_bytes=1<<20),model_calls=0,new_autodiff_calls=0,new_model_VJPs=0,new_generated_motion=0,optimizer_updates=0,
        primary_source=dict(url='https://arxiv.org/html/2412.15832v1',location='section2.2 eq2-4: fair/ almost-fair family and known degeneracy; general optimal-CDF derivation below is this audit, not an attributed result'),
        queued_actions=[]))
    for row in inputs:check(row)
    # Polynomials in (p,q,lambda), exact coefficient arithmetic.
    one={(0,0,0):F(1)};p={(1,0,0):F(1)};q={(0,1,0):F(1)};lam={(0,0,1):F(1)}
    linear=add(one,scale(lam,-1),scale(p,-2))
    risk=add(p,mul(linear,q),mul(lam,mul(q,q)))
    center_numerator=add(scale(p,2),lam,scale(one,-1))
    square_center=add(scale(mul(lam,q),2),scale(center_numerator,-1))
    lhs=scale(mul(lam,risk),4)
    rhs=add(mul(square_center,square_center),scale(mul(lam,p),4),scale(mul(center_numerator,center_numerator),-1))
    assert lhs==rhs
    # Derivative at q=0 and q=1: conditions select the clipping branches.
    at_zero=linear;at_one=add(linear,scale(lam,2))
    assert at_zero=={(0,0,0):F(1),(0,0,1):-F(1),(1,0,0):-F(2)}
    assert at_one=={(0,0,0):F(1),(0,0,1):F(1),(1,0,0):-F(2)}
    target=dict(status='CLIPPED_CDF_POPULATION_TARGET_DERIVED',
        risk_integrand='p+(1-lambda-2p)q+lambda*q^2',
        exact_polynomial_variables=['p','q','lambda'],risk_polynomial=serialized(risk),
        completed_square_times_4lambda_identity_verified=True,
        optimum_CDF='F_Qstar(t)=clip((F_P(t)-delta)/lambda,0,1), delta=(1-lambda)/2',
        CDF_feasible='Monotone composition with original right-continuous CDF; has0/1 limits. Strict convexity forlambda>0 gives the unique CDF target up to null sets.',
        optimum_quantile='Qstar(r)=P_inverse(delta+lambda*r), 0<r<1, generalized quantile interpretation',
        general_Kolmogorov_bound='sup_t abs(F_Qstar-F_P) <= delta; equality for continuous CDFs',
        atomless_law_interpretation='Qstar is P conditioned on central probability masslambda; delta removed at each tail, central density divided bylambda',
        atomless_total_variation='TV(Qstar,P)=1-lambda=2*delta',
        atomic_boundary='For atoms, CDF clipping still valid but TV equality and literal event conditioning need not hold; constant P remains unchanged for everylambda.',
        signal_probability_tradeoff='For a strict straddling two-sample feature: abs(d L/d u_i)=(1-lambda)/2=delta. Restored minimum scalar pull equals continuous-law Kolmogorov displacement; atomless TV is twice that pull.',
        no_loss_weight_selected=True,no_real_conditional_distribution_estimated=True)
    save('population_target_certificate_v1.json',target)
    accepted=read(OLD/'completion_readback_v1.json');assert accepted['scalar_piecewise_derivatives_checked']==40
    previous=read(OLD/'saved_pair_feature_crps_v1.json')
    rows=[];restored=0;already=0
    for row in previous['rows']:
        assert row['smooth']
        values=[x['energy'] for x in row['draws']]
        for i,d in enumerate(row['draws']):
            a=d['original_RMS'];gap=d['signed_RMS_gap'];s=1 if gap>0 else -1
            order=1 if values[i]>values[1-i] else -1
            # beta=0.5*s-0.5*lambda*order; da-chain=2*a*beta.
            k=a*d['squared_RMS_gradient_norm'];assert k>0
            const=-k;linear=k*s*order
            fair=const+linear
            assert abs(fair-d['own_absolute_RMS_deviation_slope'])<=1e-10+1e-12*abs(fair)
            form='-K*(1-lambda)' if s==order else '-K*(1+lambda)'
            was_zero=d['scalar_energy_derivative']==0
            assert was_zero==(s==order)
            restored+=was_zero;already+=not was_zero
            rows.append(dict(kind=row['kind'],arm=row['arm'],scope=row['scope'],draw=i+1,
                original_RMS=a,target_RMS=d['target_RMS'],signed_RMS_gap=gap,
                K=k,own_deviation_slope_form=form,constant=const,lambda_coefficient=linear,
                strictly_improves_own_feature_for_all_0_lt_lambda_lt_1=True,
                previously_zero=was_zero,zero_at_lambda_1=fair==0,
                no_claim_about_other_features_or_parameter_update=True))
    assert len(rows)==40 and restored==21 and already==19
    context=read(trade)['summary']
    assert context['left_arm']['under_GT_and_decreased_cases']==12 and context['right_arm']['under_GT_and_decreased_cases']==11
    for row in inputs:check(row)
    assert time.monotonic()-began<30
    assert not any(n.split('.')[0] in ('numpy','scipy','torch','models','trainers','datasets') for n in sys.modules)
    result=dict(status='RESTORED_SIGNAL_HAS_EXPLICIT_TAIL_TRIMMING_TARGET_NOT_PROMOTED',
        source_identity=previous['source_identity'],pair_seed=previous['pair_seed'],correlated_feature_draw_rows=40,
        restored_own_feature_signals_symbolically=restored,previous_own_feature_signals_retained_symbolically=already,
        lambda_values_evaluated=0,rows=rows,
        existing_screen_context=dict(source='Distinct8-source development screen, not the one-source two-draw formula audit',
            left_arm_under_and_further_shrunk_cases=context['left_arm']['under_GT_and_decreased_cases'],
            right_arm_under_and_further_shrunk_cases=context['right_arm']['under_GT_and_decreased_cases'],
            no_tail_validity_labels_or_acceptable_trimming_budget_established=True),
        admissibility='No calibration-preserving claim or real quality trial justified by local signs alone. Current data cannot label discarded conditional tails as invalid jitter.',
        not_all_outputs_or_all_means_must_shrink=True,no_joint_direction_or_weights_selected=True,
        old_gate_status='REGRESSION_STOP',original_bound_inputs_unchanged=True,
        model_calls=0,new_autodiff_calls=0,new_model_VJPs=0,new_generated_motion=0,optimizer_updates=0,
        wall_seconds=time.monotonic()-began,training_admission=False,queued_actions=[])
    save('symbolic_signal_and_decision_v1.json',result)
    assert sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<1<<20
    print(json.dumps({k:result[k] for k in ('status','correlated_feature_draw_rows','restored_own_feature_signals_symbolically','previous_own_feature_signals_retained_symbolically','lambda_values_evaluated','wall_seconds')},indent=2))

if __name__=='__main__':main()
