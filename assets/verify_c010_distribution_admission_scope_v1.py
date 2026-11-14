"""Independent finite-risk and scalar witness verification; no actual models."""
from pathlib import Path
from fractions import Fraction as F
import hashlib
import itertools
import json
import math
import sys

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_distribution_admission_scope_20261025'
def read(p):return json.loads(p.read_text('utf8'))
def main():
    plan=read(OUT/'frozen_plan_v1.json');w=read(OUT/'finite_law_scope_witness_v1.json')
    for row in plan['input_bindings']:
        f=Path(row['path']);assert f.stat().st_size==row['bytes'] and hashlib.sha256(f.read_bytes()).hexdigest()==row['sha256']
    events=w['events']
    assert {(r['draw1'],r['draw2'],r['target']) for r in events}==set(itertools.product((1,2,3),repeat=3))
    assert sum(F(r['probability']) for r in events)==1 and len(events)==27
    def kernel(a,b):return math.exp(-((a-b)/math.sqrt(2))**2)
    def value(a,b,y):return (1+kernel(a,b)-kernel(a,y)-kernel(b,y))/2
    def risk(theta):
        return math.fsum(value(theta[i],theta[j],y) for i,j,y in itertools.product(range(3),range(3),(1,2,3)))/27
    baseline=[1.,2.,3.];base=risk(baseline);step=1e-5;fds=[]
    assert abs(base-w['true_risk'])<1e-14
    for i in range(3):
        plus=baseline.copy();minus=baseline.copy();plus[i]+=step;minus[i]-=step
        rp,rm=risk(plus),risk(minus)
        fd=(rp-rm)/(2*step);fds.append(fd)
        assert abs(fd)<1e-9 and min(rp,rm)>=base-1e-12
    event=next(r for r in events if (r['draw1'],r['draw2'],r['target'])==(1,2,3))
    expected=event['draws'][0]['derivative_value']
    scalar_fd=(value(1+step,2,3)-value(1-step,2,3))/(2*step)
    assert expected>0 and abs(scalar_fd-expected)<1e-9
    error=lambda t:.2*abs(math.sqrt(1-t*expected)-math.sqrt(3))
    error_fd=(error(step)-error(-step))/(2*step)
    assert error_fd>0 and abs(error_fd-event['draws'][0]['own_amplitude_error_slope_under_negative_energy_gradient'])<1e-9
    assert w['expected_shared_mode_gradient_symbolic']==[{},{},{}]
    assert len(w['positive_per_draw_error_slopes'])==4
    # Exact Gram determinant polynomial: (1-t^4)*(1-t^2)^2.
    factor1=[F(1),F(0),F(0),F(0),-F(1)]
    factor2=[F(1),F(0),-F(2),F(0),F(1)]
    product=[F(0)]*9
    for i,a in enumerate(factor1):
        for j,b in enumerate(factor2):product[i+j]+=a*b
    assert product==[F(1),F(0),-F(2),F(0),F(0),F(0),F(2),F(0),-F(1)]
    # Direct alternative expectation, not the saved symbolic score expansion.
    collapse=math.fsum(value(2,2,y) for y in (1,2,3))/3
    assert abs(collapse-w['collapsed_risk'])<1e-14 and collapse>base
    protected={
        'article/thesis_draft.md':'35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a',
        'article/experiment_results.md':'b9f0f6141b2a0f67d5c7e5645df718cee95cb4817d47dc1fcb2e4daef7b5048f',
        'logs/c010_arm_eight_update_screen_20261025/actual_run/gate_result_inclusive_timing_v2.json':'b7e9e6dc116014a9838b3526fb5c3a29568efa97f437c3ec1c38e3e7739edbcf'}
    for p,h in protected.items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h
    assert not any(n.split('.')[0] in ('numpy','scipy','torch','models','trainers','datasets') for n in sys.modules)
    result=dict(status='ADMISSION_SCOPE_FALSE_REJECTION_WITNESS_VERIFIED',iid_triples=27,
        exact_expected_mode_gradient_zero=True,finite_difference_expected_mode_gradients=fds,
        sample_energy_derivative=expected,sample_energy_derivative_FD=scalar_fd,
        sample_amplitude_error_slope_FD=error_fd,true_risk=base,collapsed_risk=collapse,
        gaussian_Gram_positive_definite_certificate='principal minor1-t^2>0; determinant(1-t^4)*(1-t^2)^2>0,0<t<1',
        original_inputs_articles_and_actual_quality_gate_unchanged=True,
        no_new_actual_quality_measurement=True,new_model_calls=0,new_autodiff_calls=0,new_model_VJPs=0,
        new_model_generated_motion=0,optimizer_updates=0,training_admission=False)
    with (OUT/'completion_readback_v1.json').open('x',encoding='utf8') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
