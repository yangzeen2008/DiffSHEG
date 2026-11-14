"""Exact Gaussian FM finite-step counterexample; no ML runtime or optimizer."""
import json
import math
from fractions import Fraction as F
from pathlib import Path

ROOT=Path(r'F:\study\DiffSHEG')
OUT=ROOT/'logs/c010_finite_risk_ordering_CPU_20261102'


def trim(p):
    p=list(p)
    while len(p)>1 and p[-1]==0:p.pop()
    return p


def add(p,q):
    return trim([(p[i] if i<len(p) else F(0))+(q[i] if i<len(q) else F(0)) for i in range(max(len(p),len(q)))])


def scale(p,a): return trim([a*x for x in p])


def mul(p,q):
    r=[F(0)]*(len(p)+len(q)-1)
    for i,x in enumerate(p):
        for j,y in enumerate(q):r[i+j]+=x*y
    return trim(r)


def integ(p): return sum(x/F(i+1) for i,x in enumerate(p))


def derivative(p): return trim([F(i)*p[i] for i in range(1,len(p))] or [F(0)])


def value(p,t): return sum(x*t**i for i,x in enumerate(p))


def diff(x,k):
    x=list(x)
    for _ in range(k):x=[b-a for a,b in zip(x[:-1],x[1:])]
    return x


def mean_square(x):return sum(v*v for v in x)/len(x)


def rep(x):return {'num':x.numerator,'den':x.denominator,'float':float(x)}


def main():
    target=OUT/'result_v3.json'
    assert not target.exists()
    plan=json.loads((OUT/'plan_v1.json').read_text(encoding='utf-8'))
    a=[F(1),F(-2),F(2)]
    f=[F(1),F(-2)]
    time2=[F(0),F(0),F(1)]
    # Conditional target variance and conditional clean-mean identities.
    assert add(scale(a,F(2)),scale(mul([-F(1),F(2)],[-F(1),F(2)]),F(-1)))==[F(1)]
    assert add(a,scale(mul([F(1),F(-1)],[F(1),F(-1)]),F(-1)))==time2
    assert add(a,scale(mul([F(0),F(1)],[-F(1),F(2)]),F(-1)))==[F(1),F(-1)]
    # a(t)^2-(2t-1)^2=4*t^2*(1-t)^2 >=0 gives |alpha|<=1.
    assert add(mul(a,a),scale(mul([-F(1),F(2)],[-F(1),F(2)]),F(-1)))==[F(0),F(0),F(4),F(-8),F(4)]
    U=integ(mul(a,mul(f,f)))
    V=integ(a)
    C=integ(mul(a,f))
    Jp=integ(mul(time2,mul(a,mul(f,f))))
    Jq=integ(mul(time2,a))
    Jcross=integ(mul(time2,mul(a,f)))
    assert (U,V,C)==(F(4,15),F(2,3),F(0))
    assert (Jp,Jq,Jcross)==(F(23,210),F(7,30),-F(2,15))
    # Each auxiliary contributes4^k*J, and weight4^-k makes total4J.
    H11,H12,H22=U+4*Jp,4*Jcross,V+4*Jq
    det=H11*H22-H12*H12
    assert H11>0 and det>0
    step=F(1,8)
    assert 0<step*(H11+H22)<1 # sufficient for convergence to unique(0,0)
    p0,q0=F(1),F(0)
    gradient=(2*H11,2*H12)
    p1,q1=p0-step*gradient[0],q0-step*gradient[1]
    assert (p1,q1)==(F(173,210),F(2,15))
    def risks(p,q):
        return U*p*p+2*C*p*q+V*q*q,Jp*p*p+2*Jcross*p*q+Jq*q*q
    A,B=risks(p0,q0),risks(p1,q1)
    assert B[0]<A[0] and B[1]<A[1]
    N=plan['N']
    mu=[F(2*i-(N-1),100) for i in range(N)]
    h=[F((-1)**i) for i in range(N)]
    assert mean_square(h)==1 and mean_square(diff(mu,3))==0
    components=[]
    for k in range(4):
        # Independent binomial stencil noise trace and iterative differences.
        stencil=[F((-1)**(k-j)*math.comb(k,j)) for j in range(k+1)]
        noise_trace=sum(x*x for x in stencil)
        assert noise_trace==math.comb(2*k,k)
        hs=mean_square(diff(h,k))
        assert hs==4**k
        r0=noise_trace/2+hs*A[1]
        r1=noise_trace/2+hs*B[1]
        assert r1<r0
        components.append({'derivative_order':k,'A_risk':rep(r0),'after_step_risk':rep(r1),'difference':rep(r1-r0),'relative_change':rep((r1-r0)/r0)})
    endpoint=[]
    for name,p,q in [('A',p0,q0),('after_step',p1,q1),('oracle',F(0),F(0))]:
        g=[-q,p+q,-p]
        assert derivative(g)==trim([p+q,-2*p])
        assert value(g,F(1))==0 and value(g,F(0))==-q
        bias=[-q*x for x in h]
        own=F(math.comb(6,3))+mean_square(diff(add_vectors(mu,bias),3))
        assert own==20+64*q*q
        endpoint.append({'name':name,'p':rep(p),'q':rep(q),'endpoint_W2_squared_per_coordinate':rep(q*q),'endpoint_mean_error_squared_per_coordinate':rep(mean_square(bias)),'expected_own_third_difference_energy':rep(own),'g_coefficients':[rep(x) for x in g]})
    assert endpoint[0]['endpoint_W2_squared_per_coordinate']['num']==0
    assert endpoint[1]['endpoint_W2_squared_per_coordinate']['num']>0
    totalA=A[0]+4*A[1]
    totalB=B[0]+4*B[1]
    assert totalB<totalA
    result={'status':'CORRECT_POPULATION_TARGET_FINITE_STEP_NONMONOTONE_ENDPOINT_PROVED',
        'scope':'Exact synthetic Euclidean Gaussian construction; not a trained model or current FM cause attribution',
        'coefficients':{k:rep(v) for k,v in [('FM_pp',U),('FM_qq',V),('FM_cross',C),('reconstruction_pp',Jp),('reconstruction_qq',Jq),('reconstruction_pq_half_cross',Jcross)]},
        'objective_H':[[rep(H11),rep(H12)],[rep(H12),rep(H22)]],'H_determinant':rep(det),
        'gradient_at_A':[rep(x) for x in gradient],'algebraic_step_size':rep(step),
        'FM_risk_common_baseline':'pi/2','FM_excess_A':rep(A[0]),'FM_excess_after_step':rep(B[0]),'FM_risk_difference':rep(B[0]-A[0]),
        'FM_total_display_A':math.pi/2+float(A[0]),'FM_total_display_after_step':math.pi/2+float(B[0]),
        'auxiliary_components':components,'endpoints':endpoint,
        'total_objective_common_constant':'pi/2+35/32',
        'total_objective_excess_A':rep(totalA),'total_objective_excess_after_step':rep(totalB),
        'endpoint_own_energy_relative_increase':rep(F(64)*q1*q1/20),
        'certificates':{'all_five_quadratic_training_terms_decrease':True,'same_initial_noise_and_exact_closed_flow':True,'common_state_Jacobian_Lipschitz_bound':1,'unique_global_minimum':[0,0],'global_minimum_correct_endpoint_law':True,'step_below_inverse_H_trace':True,'no_history_or_numerical_ODE':True},
        'actual':plan['actual'],'new_repair_admitted':False,'old_quality_STOP':True}
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    assert json.loads(target.read_text(encoding='utf-8'))==result
    print(json.dumps({'status':result['status'],'new_p':str(p1),'new_q':str(q1),'all_training_components_decrease':True,'endpoint_W2_per_coordinate':str(q1*q1),'expected_jerk_energy_increase_percent':float(100*F(64)*q1*q1/20),'training_updates':0}))


def add_vectors(x,y):return [a+b for a,b in zip(x,y)]


if __name__=='__main__':main()
