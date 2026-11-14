"""Independent exact quadrature and finite-difference readback of the toy proof."""
import json
from fractions import Fraction as F
from pathlib import Path

ROOT=Path(r'F:\study\DiffSHEG')
OUT=ROOT/'logs/c010_finite_risk_ordering_CPU_20261102'


def frac(x):return F(x['num'],x['den'])


def quad(fun):
    weights=[41,216,27,272,27,216,41]
    return sum(F(w,840)*fun(F(i,6)) for i,w in enumerate(weights))


def forward_difference(v,order):
    for _ in range(order):v=[v[i+1]-v[i] for i in range(len(v)-1)]
    return v


def mse(v):return sum(x*x for x in v)/len(v)


def main():
    target=OUT/'independent_readback_v1.json'
    assert not target.exists()
    d=json.loads((OUT/'result_v3.json').read_text(encoding='utf-8'))
    # Seven-node closed Newton-Cotes integrates all polynomials used here exactly.
    for power in range(8): assert quad(lambda t:t**power)==F(1,power+1)
    def excess(p,q):
        fm=quad(lambda t:(t*t+(1-t)*(1-t))*(p*(1-2*t)+q)**2)
        rec=quad(lambda t:t*t*(t*t+(1-t)*(1-t))*(p*(1-2*t)+q)**2)
        return fm,rec
    def total(p,q):
        fm,rec=excess(p,q)
        return fm+4*rec
    eps=F(1,16)
    dp=(total(1+eps,F(0))-total(1-eps,F(0)))/(2*eps)
    dq=(total(F(1),eps)-total(F(1),-eps))/(2*eps)
    assert [dp,dq]==[frac(x) for x in d['gradient_at_A']]
    p=1-F(1,8)*dp
    q=-F(1,8)*dq
    assert p==frac(d['endpoints'][1]['p']) and q==frac(d['endpoints'][1]['q'])
    before=excess(F(1),F(0))
    after=excess(p,q)
    assert before[0]==frac(d['FM_excess_A']) and after[0]==frac(d['FM_excess_after_step'])
    N=60
    h=[F((-1)**i) for i in range(N)]
    impulse_traces=[]
    for k in range(4):
        trace=F(0)
        for coordinate in range(N):
            impulse=[F(int(i==coordinate)) for i in range(N)]
            trace+=mse(forward_difference(impulse,k))
        impulse_traces.append(trace)
        gain=mse(forward_difference(h,k))
        b=trace/2+gain*before[1]
        a=trace/2+gain*after[1]
        assert b==frac(d['auxiliary_components'][k]['A_risk'])
        assert a==frac(d['auxiliary_components'][k]['after_step_risk'])
        assert a<b
    bias=[-q*x for x in h]
    assert mse(bias)==frac(d['endpoints'][1]['endpoint_W2_squared_per_coordinate'])
    end_energy=impulse_traces[3]+mse(forward_difference(bias,3))
    assert end_energy==frac(d['endpoints'][1]['expected_own_third_difference_energy'])
    assert d['certificates']['unique_global_minimum']==[0,0]
    H=[[frac(x) for x in row] for row in d['objective_H']]
    assert H[0][0]>0 and H[0][0]*H[1][1]-H[0][1]*H[1][0]>0
    assert F(1,8)*(H[0][0]+H[1][1])<1
    result={'status':'PASS_EXACT_NEWTON_COTES_AND_IMPULSE_READBACK','quadrature_moments_exact':8,'gradient_from_symmetric_exact_difference':[str(dp),str(dq)],'impulse_derivative_noise_traces':[str(x) for x in impulse_traces],'all_risks_and_endpoint_values_match':True,'parameter_step':'Closed formula only; no optimizer instantiated or model training run','model_calls':0,'training_updates':0}
    target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':main()
