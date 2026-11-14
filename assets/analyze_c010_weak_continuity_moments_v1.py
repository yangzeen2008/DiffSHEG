"""Exact weak-moment feasibility and estimator counterexamples; no arrays/models."""
from fractions import Fraction as F
import datetime
import hashlib
import json
from pathlib import Path
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs/c010_weak_continuity_moments_CPU_20261108_v1'
PREVIOUS = ROOT / 'logs/c010_triangular_target_screen_CPU_20261108_v1'
GAUSSIAN = ROOT / 'logs/c010_triangular_gaussian_screen_CPU_20261108_v1'


def transpose(a):
    return [list(r) for r in zip(*a)]


def mul(a,b):
    return [[sum(x*y for x,y in zip(row,col)) for col in zip(*b)] for row in a]


def add(a,b):
    return [[x+y for x,y in zip(ra,rb)] for ra,rb in zip(a,b)]


def scale(a,s):
    return [[s*x for x in row] for row in a]


def tr(a):
    return sum(a[i][i] for i in range(len(a)))


def solve(a,b):
    n=len(b);m=[list(row)+[b[i]] for i,row in enumerate(a)]
    for col in range(n):
        p=next(i for i in range(col,n) if m[i][col])
        m[col],m[p]=m[p],m[col]
        s=m[col][col];m[col]=[x/s for x in m[col]]
        for i in range(n):
            if i==col:continue
            s=m[i][col];m[i]=[x-s*y for x,y in zip(m[i],m[col])]
    return [m[i][-1] for i in range(n)]


def decode(v):
    if isinstance(v,dict) and set(v)=={'exact','float'}:return F(v['exact'])
    if isinstance(v,dict):return {k:decode(x) for k,x in v.items()}
    if isinstance(v,list):return [decode(x) for x in v]
    return v


def encode(v):
    if isinstance(v,F):return dict(exact=str(v),approximate=float(v))
    if isinstance(v,dict):return {k:encode(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [encode(x) for x in v]
    return v


def read_authenticated(path,terminal):
    raw=path.read_bytes()
    b=next(b for b in terminal['files'] if b['path'].replace('\\','/')==str(path.relative_to(ROOT)).replace('\\','/'))
    assert len(raw)==b['bytes'] and hashlib.sha256(raw).hexdigest()==b['sha256']
    return json.loads(raw)


def quadratic_mean(h,c):
    return tr(mul(h,c))


def quadratic_product(h,j,c):
    return quadratic_mean(h,c)*quadratic_mean(j,c)+2*tr(mul(mul(mul(h,c),j),c))


def symmetric(a):
    return scale(add(a,transpose(a)),F(1,2))


def residual_forms(v,t,phis):
    m=[[1-t,0,t,0],[0,1-t,0,t]]
    n=[[-1,0,1,0],[0,-1,0,1]]
    error=add(mul(v,m),scale(n,-1))
    return [symmetric(mul(mul(transpose(m),p),error)) for p in phis]


def means(v,s,c,b,k):
    a,g,d=v[0][0],v[1][0],v[1][1]
    return [a*s-b,a*c+g*s+d*c-2*k,g*c+d*s-b]


def main():
    started=time.perf_counter();OUT.mkdir(exist_ok=False)
    terminal=json.loads((PREVIOUS/'final_state.json').read_text(encoding='utf-8'))
    question_path=PREVIOUS/'next_weak_continuity_screen.json'
    question=read_authenticated(question_path,terminal)
    assert question['frozen_toy']['test_functions']==['E^2/2','E*G','G^2/2']
    old_terminal=json.loads((GAUSSIAN/'final_state.json').read_text(encoding='utf-8'))
    old=decode(read_authenticated(GAUSSIAN/'result.json',old_terminal))
    rho=F(1,2)
    covariance_w=[[1,rho,0,0],[rho,1,0,0],[0,0,1,0],[0,0,0,1]]
    shared_y_cross=[[1,rho,0,0],[rho,1,0,0],[0,0,0,0],[0,0,0,0]]
    phis=[[[1,0],[0,0]],[[0,1],[1,0]],[[0,0],[0,1]]]
    basis=[[[1,0],[0,0]],[[0,0],[1,0]],[[0,0],[0,1]]]
    rows=[]
    for t in (F(1,4),F(1,2),F(3,4)):
        retained=next(r for r in old['cases'] if r['rho']==rho and r['t']==t)
        s=retained['covariance'][0][0];c=retained['covariance'][0][1]
        b=2*t-1;k=-rho*(1-t)
        l=[[s,0,0],[c,s,c],[0,c,s]]
        theta=solve(l,[b,2*k,b])
        v=[[theta[0],F(0)],[theta[1],theta[2]]]
        target=retained['compatible_triangular_transport']
        projected=retained['triangular_risk_minimizer']
        assert v==target and means(v,s,c,b,k)==[0,0,0]
        b_means=means(projected,s,c,b,k)
        assert b_means==[0,rho*t*(1-t)/s,0]
        forms=residual_forms(v,t,phis)
        assert [quadratic_mean(h,covariance_w) for h in forms]==[0,0,0]
        true_independent_pair=[quadratic_mean(h,covariance_w)**2 for h in forms]
        shared_gt_pair=[quadratic_mean(h,covariance_w)**2+
                       2*tr(mul(mul(mul(h,shared_y_cross),h),transpose(shared_y_cross))) for h in forms]
        assert true_independent_pair==[0,0,0] and all(x>0 for x in shared_gt_pair)
        point_squares=[quadratic_product(h,h,covariance_w) for h in forms]
        # Construct the exact quadratic risk for the WRONG per-sample-squared objective.
        zero=[[F(0),F(0)],[F(0),F(0)]]
        h0=residual_forms(zero,t,phis)
        derivative_forms=[]
        for direction in basis:
            hj=residual_forms(direction,t,phis)
            derivative_forms.append([add(x,scale(y,-1)) for x,y in zip(hj,h0)])
        q=[[sum(quadratic_product(derivative_forms[i][j],derivative_forms[k2][j],covariance_w)
                for j in range(3)) for k2 in range(3)] for i in range(3)]
        linear=[sum(quadratic_product(derivative_forms[i][j],h0[j],covariance_w) for j in range(3)) for i in range(3)]
        wrong_theta=solve(q,[-x for x in linear])
        wrong_field=[[wrong_theta[0],F(0)],[wrong_theta[1],wrong_theta[2]]]
        gradient_at_target=[2*(sum(q[i][j]*theta[j] for j in range(3))+linear[i]) for i in range(3)]
        assert any(gradient_at_target) and wrong_field!=target
        wrong_means=means(wrong_field,s,c,b,k)
        assert any(wrong_means)
        wrong_value=sum(quadratic_product(h,h,covariance_w) for h in residual_forms(wrong_field,t,phis))
        assert wrong_value<sum(point_squares)
        a=1-t
        non_gaussian_fourth=a**4+6*a*a*t*t+3*t**4
        gaussian_fourth=3*s*s
        assert non_gaussian_fourth-gaussian_fourth==-2*a**4
        clean_proxy_displacement=t*t*retained['compatible_triangular_excess_FM_coordinate_sum']
        rows.append(dict(t=t,moment_coefficient_matrix=l,determinant=s*(s*s-c*c),
            solved_triangular_field=v,retained_T_matches=True,B_mean_residuals=b_means,
            moment_loss_at_B=sum(x*x for x in b_means),moment_loss_at_T=F(0),
            true_independent_pair_expectations_at_T=true_independent_pair,
            shared_GT_pair_expectations_at_T=shared_gt_pair,
            per_sample_squared_residuals_at_T=point_squares,
            wrong_per_sample_loss_gradient_at_T=gradient_at_target,
            wrong_per_sample_objective_minimizer=wrong_field,
            wrong_objective_minimizer_moment_residuals=wrong_means,
            wrong_objective_minimum=wrong_value,
            wrong_objective_value_at_T=sum(point_squares),
            non_gaussian_same_covariance_fourth_moment=non_gaussian_fourth,
            gaussian_fourth_moment=gaussian_fourth,
            clean_proxy_squared_distance_from_joint_Bayes_proxy=clean_proxy_displacement))
    middle=rows[1]
    assert middle['shared_GT_pair_expectations_at_T'][0]==F(1,2)
    assert middle['clean_proxy_squared_distance_from_joint_Bayes_proxy']==F(1,15)
    result=dict(status='COMPLETE_WEAK_MOMENT_GAUSSIAN_FEASIBILITY_WITH_ESTIMATOR_AND_IDENTIFICATION_LIMITS',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),rows=rows,
        result='Three quadratic weak moments uniquely recover retained compatible T in the centered Gaussian/linear-triangular class.',
        weak_equation='E[grad phi(X_t) dot (v(X_t)-U)]=0, from differentiating the bridge expectation and integration by parts.',
        assumptions=['Finite required moments; boundary flux vanishes or cutoff approximation is justified.',
            'Fixed external C and t for the toy; linear homogeneous field and centered Gaussian law.',
            'Only a complete test-function class and time constraints identify general density continuity.'],
        estimator='For independent endpoint/noise pairs, the off-diagonal U-statistic of residual products is unbiased for squared mean residual.',
        estimator_limit='Two noises sharing one GT estimate E_Y[(E_Z residual|Y)^2], not (E_YZ residual)^2; finite-batch diagonal terms also add variance.',
        conditional_limit='Unconditional mean zero may cancel opposite violations across C; sufficiently rich C-dependent tests are needed.',
        auxiliary_limit='Compatible transport need not retain the joint posterior meaning of X-t*v. Adding zero-gradient weak penalty to unchanged pointwise FM does not automatically make T stationary.',
        model_calls=0,array_reads=0,random_draws=0,updates=0,remote_roles=0,quality_measurements_added=0,
        input_bindings=[dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size)
                        for p in (question_path,GAUSSIAN/'result.json')],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        primary_reference=dict(url='https://arxiv.org/html/2404.04240v2',section='5, continuity equation (7)',
            scope='Weak continuity definition, not a source claim for this new moment-loss proposal.'),
        admission='No project repair, neural experiment, loss change, old budget reuse or quality certification.',
        elapsed_seconds=time.perf_counter()-started)
    with (OUT/'result.json').open('x',encoding='utf-8',newline='\n') as f:
        json.dump(encode(result),f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps(dict(status=result['status'],exact_times=3,matches_T=True,
        middle=encode(middle),elapsed_seconds=result['elapsed_seconds']),ensure_ascii=False))


if __name__=='__main__':
    try:
        main()
    except BaseException as exc:
        if OUT.is_dir():
            with (OUT/'STOP.json').open('x',encoding='utf-8') as f:json.dump(dict(error=repr(exc),traceback=traceback.format_exc(),model_calls=0,updates=0),f,indent=2)
        raise
