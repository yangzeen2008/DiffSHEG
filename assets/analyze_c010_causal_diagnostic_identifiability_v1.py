"""Exact current-field identifiability counterexamples, no model or sampling."""
from fractions import Fraction as F
from pathlib import Path
import datetime
import hashlib
import json
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_causal_diagnostic_identifiability_CPU_20261108_v1'
PREV=ROOT/'logs/c010_full_nine_weak_compatibility_CPU_20261108_v1'
GAUSS=ROOT/'logs/c010_triangular_gaussian_screen_CPU_20261108_v1'
START=time.perf_counter()

def tr(a):return list(map(list,zip(*a)))
def mm(a,b):return [[sum(x*y for x,y in zip(r,c)) for c in zip(*b)] for r in a]
def ma(a,b):return [[x+y for x,y in zip(r,s)] for r,s in zip(a,b)]
def ms(a,s):return [[s*x for x in r] for r in a]
def trace(a):return sum(a[i][i] for i in range(len(a)))
def decode(v):
    if isinstance(v,dict) and set(v)=={'exact','float'}:return F(v['exact'])
    if isinstance(v,dict):return {k:decode(x) for k,x in v.items()}
    if isinstance(v,list):return [decode(x) for x in v]
    return v
def encode(v):
    if isinstance(v,F):return dict(exact=str(v),approximate=float(v))
    if isinstance(v,dict):return {k:encode(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [encode(x) for x in v]
    return v
def binding(p):
    b=p.read_bytes();return dict(path=str(p.relative_to(ROOT)),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def bound(p,final):
    b=next(b for b in final['files'] if b['path'].replace('\\','/')==str(p.relative_to(ROOT)).replace('\\','/'))
    assert binding(p)==b
    return json.loads(p.read_text(encoding='utf-8'))

def main():
    OUT.mkdir(exist_ok=False)
    pf=json.loads((PREV/'final_state.json').read_text(encoding='utf-8'))
    question=PREV/'next_diagnostic_identifiability_question.json';bound(question,pf)
    gf=json.loads((GAUSS/'final_state.json').read_text(encoding='utf-8'))
    gp=GAUSS/'result.json';data=decode(bound(gp,gf))
    old=next(x for x in data['cases'] if x['rho']==F(1,2) and x['t']==F(1,2))
    c=old['covariance'];a=old['bayes_velocity_matrix'];b=old['triangular_risk_minimizer'];t=old['compatible_triangular_transport']
    k=[[F(0),F(-1,4)],[F(-1,4),F(0)]];cov_u=[[F(2),F(1,2)],[F(1,2),F(2)]]
    def risk(v):return trace(ma(ma(mm(mm(v,c),tr(v)),ms(ma(mm(v,tr(k)),mm(k,tr(v))),-1)),cov_u))
    def gap(v,w):
        d=ma(v,ms(w,-1));return trace(mm(mm(d,c),tr(d)))
    def gradient(v):return ms(ma(mm(v,c),ms(k,-1)),2)
    noise=risk(a);information=gap(a,b)
    rows=[]
    for label,v in [('B',b),('T',t)]:
        fit=gap(v,b);total=risk(v)
        assert total==noise+information+fit
        rows.append(dict(field=label,FM_coordinate_sum_risk=total,irreducible_noise=noise,
            information_gap=information,available_information_FM_fit_gap=fit,full_matrix_function_gradient=gradient(v)))
    assert noise==F(56,15) and information==F(2,15)
    assert rows[0]['available_information_FM_fit_gap']==0 and rows[1]['available_information_FM_fit_gap']==F(2,15)
    assert gradient(b)==[[0,F(1,2)],[0,0]]
    # Residualize forbidden G input against the available E input in the SAME joint law.
    beta=c[1][0]/c[0][0]
    variance_r=c[1][1]-c[1][0]**2/c[0][0]
    cov_target_r=k[0][1]-beta*k[0][0]
    forbidden_grad=-2*cov_target_r;hessian=2*variance_r
    optimum=cov_target_r/variance_r;improvement=cov_target_r**2/variance_r
    assert beta==F(1,4) and variance_r==F(15,32)
    assert forbidden_grad==F(1,2) and optimum==F(-8,15) and improvement==information
    assert [-beta*optimum,optimum]==a[0]
    # A stationary neural parameter vector need not be a stationary field.
    # Reparameterize the existing T b-coordinate as b(lambda)=T_b+lambda^3.
    lambda_value=F(1,2);q=lambda_value**3
    change=gradient(t)[1][0]*q+c[0][0]*q*q
    assert gradient(t)[1][0]==F(-1,2) and change==F(-7,128)
    moved=[list(r) for r in t];moved[1][0]+=q
    assert risk(moved)-risk(t)==change
    result=dict(status='COMPLETE_CURRENT_FIELD_DIAGNOSTIC_NONATTRIBUTION_AND_RISK_DECOMPOSITION',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        risk_decomposition=dict(general_identity='R(v)=E Var(U|S_full)+E||m_full-m_available||^2+E||v-m_available||^2 for an available-information measurable field; blockwise sum.',
            orthogonality='Tower property and conditional-mean projection; requires square integrability. This is an FM squared-risk identity, not a decomposition of Huber, SO3 losses or quality costs.',
            rows=rows,unrestricted_A_risk=noise),
        same_current_field_counterexample=dict(
            world_restricted='Known Gaussian law, triangular information class, FM-only optimum B.',
            world_richer='Same bridge law and same current field B in unrestricted linear class, before reaching A.',
            equality='All measurable diagnostics of (C,t,Y,Z,X,B(X)), input derivatives of B and deterministic sampling of the same field have the same law.',
            scope='The worlds differ in available class/source. The claim is field-observation nonattribution, NOT indistinguishability after inspecting source and certifying the population conditional law/class.',
            source_restriction='Actual source already shows an absent G-to-E edge; positivity and size of the actual full-C information gap, or actual constrained full-nine optimality, remain unmeasured.'),
        information_intervention=dict(residualized_feature='r=X_G-X_E/4',feature_variance=variance_r,
            gradient_at_B=forbidden_grad,curvature=hessian,optimal_new_coefficient=optimum,
            exact_FM_risk_improvement=improvement,
            causal_limit='Revealing a direction can reduce point FM risk under certified Gaussian assumptions; it does not prove improved transport or motion quality, nor authorize an actual reverse-edge ablation.'),
        parameter_stationarity_counterexample=dict(current_field='T',parameterization='b(lambda)=T_b+lambda^3; other field coefficients fixed',
            first_parameter_derivative_at_zero=0,second_parameter_derivative_at_zero=0,
            field_gradient_b_at_zero=gradient(t)[1][0],lambda_example=lambda_value,exact_risk_change=change,
            meaning='Zero parameter gradient and semidefinite Hessian do not certify population optimality, even inside the same field class.'),
        diagnosis_limits=[
            'Weak defect detection does not distinguish information gap, FM fit gap, auxiliary-objective displacement or finite optimizer effects.',
            'In principle the known information class plus fully identified conditional law can identify an FM information gap; no universal impossibility claim.',
            'FM fit gap is distance to the FM Bayes predictor, not proof of optimization failure under the actual complete nine-term objective.',
            'For gesture availability through a learned clean-expression map, hold that map fixed when defining its sigma-field; do not assume actual invertibility.',
            'Finite diagnostics can miss defects or cancel across C. Repeated endpoint noise around one GT does not supply independent conditional clean draws.',
            'Current and altered fields must ultimately face all original quality costs; scalar FM improvements are not motion-quality admission.'
        ],model_calls=0,array_reads=0,random_draws=0,VJP=0,updates=0,remote_roles=0,quality_measurements_added=0,
        input_bindings=[binding(question),binding(gp)],source_binding=binding(Path(__file__)),
        scalar_elapsed_seconds=time.perf_counter()-START)
    with (OUT/'result.json').open('x',encoding='utf-8',newline='\n') as f:json.dump(encode(result),f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps(dict(status=result['status'],noise=str(noise),information=str(information),
        B_fit='0',T_fit=str(rows[1]['available_information_FM_fit_gap']),cubic_parameter_counterexample=str(change),elapsed=result['scalar_elapsed_seconds'])))

if __name__=='__main__':
    try:main()
    except BaseException:
        if OUT.exists():
            with (OUT/'STOP.txt').open('x',encoding='utf-8') as f:f.write(traceback.format_exc())
        raise
