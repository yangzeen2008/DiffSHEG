"""Closed-form state-kernel resolution reference; no high-dimensional arrays."""
from fractions import Fraction as F
import datetime
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_kernel_finite_resolution_CPU_20261108_v1'
PRIOR=ROOT/'logs/c010_rich_weak_norm_screen_CPU_20261108_v1'
GAUSSIAN=ROOT/'logs/c010_triangular_gaussian_screen_CPU_20261108_v1'


def mul(a,b):return [[sum(x*y for x,y in zip(row,col)) for col in zip(*b)] for row in a]
def transpose(a):return [list(row) for row in zip(*a)]
def add(a,b):return [[x+y for x,y in zip(ra,rb)] for ra,rb in zip(a,b)]
def scale(a,s):return [[s*x for x in row] for row in a]
def trace(a):return sum(a[i][i] for i in range(len(a)))


def inverse(a):
    det=a[0][0]*a[1][1]-a[0][1]*a[1][0]
    assert det>0
    return [[a[1][1]/det,-a[0][1]/det],[-a[1][0]/det,a[0][0]/det]]


def read_bound(path,terminal):
    raw=path.read_bytes()
    b=next(b for b in terminal['files'] if b['path'].replace('\\','/')==str(path.relative_to(ROOT)).replace('\\','/'))
    assert len(raw)==b['bytes'] and hashlib.sha256(raw).hexdigest()==b['sha256']
    return json.loads(raw)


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


def positive_log(log_value):
    assert math.isfinite(log_value)
    return dict(log_e=log_value,log10=log_value/math.log(10),
                value=math.exp(log_value) if log_value>=math.log(sys.float_info.min) else None,
                strictly_positive=True,
                below_normal_float_range=log_value<math.log(sys.float_info.min))


def signed_difference(log_pos,log_neg):
    if log_pos==log_neg:return dict(sign=0,exact_zero_by_log_comparison=True)
    sign=1 if log_pos>log_neg else -1
    hi,lo=max(log_pos,log_neg),min(log_pos,log_neg)
    return dict(sign=sign,absolute=positive_log(hi+math.log1p(-math.exp(lo-hi))))


def main():
    started=time.perf_counter();OUT.mkdir(exist_ok=False)
    terminal=json.loads((PRIOR/'final_state.json').read_text(encoding='utf-8'))
    question_path=PRIOR/'next_finite_resolution_question.json'
    question=read_bound(question_path,terminal)
    frozen=question['frozen_reference']
    assert frozen['dimensions']==[2,2688,6528] and frozen['bandwidth_squared_rules']==['1','D']
    assert frozen['sample_count_reference']==128
    old_final=json.loads((GAUSSIAN/'final_state.json').read_text(encoding='utf-8'))
    old=decode(read_bound(GAUSSIAN/'result.json',old_final))
    retained=next(r for r in old['cases'] if r['rho']==F(1,2) and r['t']==F(1,2))
    c=retained['covariance'];a=retained['bayes_velocity_matrix']
    b=retained['triangular_risk_minimizer'];compatible=retained['compatible_triangular_transport']
    dc=mul(add(b,scale(a,-1)),c)
    h=scale(add(dc,transpose(dc)),F(1,2))
    k=[[F(0),F(-1,4)],[F(-1,4),F(0)]]
    n=128;rows=[]
    for dimension in frozen['dimensions']:
        m=dimension-2
        for rule in frozen['bandwidth_squared_rules']:
            length2=F(1 if rule=='1' else dimension)
            r=inverse(add([[length2,0],[0,length2]],scale(c,2)))
            factor=trace(mul(h,r))**2+2*trace(mul(mul(mul(h,r),h),r))
            assert factor>0
            log_z=-.5*(math.log1p(float(2/length2+F(15,16)/length2**2))+
                        m*math.log1p(float(1/length2)))
            log_z2=-.5*(math.log1p(float(4/length2+F(15,4)/length2**2))+
                         m*math.log1p(float(2/length2)))
            signal_log=log_z+math.log(float(factor))
            def fm_risk(v):
                return 2*dimension-2*trace(mul(v,transpose(k)))+trace(mul(mul(v,c),transpose(v)))
            raw_T=fm_risk(compatible);raw_B=fm_risk(b)
            assert raw_T==2*dimension and raw_B==2*dimension-F(2,15)
            diagonal_T=raw_T/(n*length2)
            # Expected V_B minus V_T includes its small point-FM preference for B.
            v_difference=signed_difference(signal_log+math.log((n-1)/n),
                                           math.log(float((raw_T-raw_B)/(n*length2))))
            noise_bound=None
            if m:
                # Weighted fourth Gaussian moment, no D-dimensional allocation.
                w=length2/(length2+2)
                unsimplified=F(m)/length2**2-2*m*w/length2**3+F(m*(m+2))*w*w/length2**4
                simplified=F(m)*(length2**2+2*length2+m+2)/(length2**2*(length2+2)**2)
                assert unsimplified==simplified and simplified>0
                variance_log=math.log(float(F(8,n*(n-1))*simplified))+log_z2
                sd_log=variance_log/2
                noise_bound=dict(variance_lower_bound=positive_log(variance_log),
                    standard_deviation_lower_bound=positive_log(sd_log),
                    sd_lower_over_population_signal=positive_log(sd_log-signal_log),
                    signal_over_sd_upper=positive_log(signal_log-sd_log),
                    weighted_nuisance_factor=simplified)
            rows.append(dict(dimension=dimension,nuisance_dimension=m,bandwidth_rule=rule,
                bandwidth_squared=length2,sample_count=n,normalizer=positive_log(log_z),
                squared_kernel_normalizer=positive_log(log_z2),
                population_B_minus_T_signal=positive_log(signal_log),
                signal_over_normalizer=factor,raw_point_FM_T=raw_T,raw_point_FM_B=raw_B,
                expected_V_at_T=diagonal_T,expected_V_B_minus_V_T=v_difference,
                unbiased_U_noise_lower_bound=noise_bound,
                bound_scope='Null-field T squared-error resolution reference; not a hypothesis-testing power lower bound.'))
    result=dict(status='COMPLETE_FULL_STATE_RBF_REFERENCE_FINITE_RESOLUTION_OBSTRUCTION',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),rows=rows,
        analytic_derivation={
            'signal':'Z*[(tr(H R))^2+2tr(H R H R)], R=(L I+2 C_2)^-1, H=sym((B-A)C_2), L=bandwidth^2.',
            'Z':'[(1+5/(4L))*(1+3/(4L))*(1+1/L)^(D-2)]^(-1/2).',
            'Z2':'[(1+5/(2L))*(1+3/(2L))*(1+2/L)^(D-2)]^(-1/2).',
            'noise':'At t=1/2 each nuisance target U has variance 2 independently of X. Its bilinear pair-noise contribution is orthogonal to other conditional-noise terms.',
            'Eh_squared_lower':'4*Z2*m*(L^2+2L+m+2)/(L^2*(L+2)^2), m=D-2.',
            'degenerate_U_variance':'At compatible T the feature mean is zero; pair covariances vanish unless the unordered pair coincides, hence Var(U)=2 E[h^2]/[n(n-1)].',
            'variance_lower':'8*Z2*m*(L^2+2L+m+2)/[n(n-1)*L^2*(L+2)^2].',
            'V_bias':'E[V_T]=2D/(nL); E[V_B-V_T]=(n-1)/n*signal-2/(15nL).'},
        interpretation=['A population zero criterion can have poor finite-batch mean-square signal resolution.',
            'The nuisance-noise bound is vacuous for D=2; it is not a claim that the true variance is zero.',
            'No test-power, optimal sample-complexity or actual-data impossibility theorem follows from a variance-to-signal ratio alone.',
            'No batch or resource expansion is recommended; isotropic reference is not measured DiffSHEG conditional covariance.'],
        model_calls=0,array_reads=0,random_draws=0,updates=0,remote_roles=0,quality_measurements_added=0,
        input_bindings=[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                        for p in (question_path,GAUSSIAN/'result.json')],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        elapsed_seconds=time.perf_counter()-started)
    with (OUT/'result.json').open('x',encoding='utf-8',newline='\n') as f:
        json.dump(encode(result),f,ensure_ascii=False,indent=2);f.write('\n')
    compact=[]
    for r in rows:
        noise=r['unbiased_U_noise_lower_bound']
        compact.append(dict(D=r['dimension'],L=r['bandwidth_squared'].__str__(),
            signal_log10=r['population_B_minus_T_signal']['log10'],
            V_T=float(r['expected_V_at_T']),V_prefers_B=r['expected_V_B_minus_V_T']['sign']<0,
            sd_lower_over_signal_log10=noise['sd_lower_over_population_signal']['log10'] if noise else None,
            sd_lower=noise['standard_deviation_lower_bound']['value'] if noise else None,
            signal=r['population_B_minus_T_signal']['value']))
    print(json.dumps(dict(status=result['status'],reference_cells=compact,elapsed_seconds=result['elapsed_seconds'])))


if __name__=='__main__':main()
