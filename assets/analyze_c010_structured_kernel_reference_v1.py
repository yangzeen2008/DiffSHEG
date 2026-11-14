"""Exact fixed local/global Gaussian-kernel second moments, no sampling."""
from fractions import Fraction as F
from functools import lru_cache
import datetime
import hashlib
import json
import math
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_structured_kernel_reference_CPU_20261108_v1'
PRIOR=ROOT/'logs/c010_kernel_finite_resolution_CPU_20261108_v1'
GAUSSIAN=ROOT/'logs/c010_triangular_gaussian_screen_CPU_20261108_v1'


def trans(a):return [list(r) for r in zip(*a)]
def mul(a,b):return [[sum(x*y for x,y in zip(row,col)) for col in zip(*b)] for row in a]
def add(a,b):return [[x+y for x,y in zip(ra,rb)] for ra,rb in zip(a,b)]
def scale(a,s):return [[s*x for x in row] for row in a]
def trace(a):return sum(a[i][i] for i in range(len(a)))


def inverse2(a):
    d=a[0][0]*a[1][1]-a[0][1]*a[1][0];assert d>0
    return [[a[1][1]/d,-a[0][1]/d],[-a[1][0]/d,a[0][0]/d]],d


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
    if isinstance(v,(tuple,list)):return [encode(x) for x in v]
    return v


def p_add(a,b):
    c=dict(a)
    for key,value in b.items():c[key]=c.get(key,F(0))+value
    return {k:v for k,v in c.items() if v}


def p_scale(a,s):return {k:v*s for k,v in a.items() if v*s}


def p_mul(a,b):
    c={}
    for ka,va in a.items():
        for kb,vb in b.items():
            key=tuple(sorted(ka+kb));c[key]=c.get(key,F(0))+va*vb
    return {k:v for k,v in c.items() if v}


def var(i):return {(i,):F(1)}


def main():
    started=time.perf_counter();OUT.mkdir(exist_ok=False)
    terminal=json.loads((PRIOR/'final_state.json').read_text(encoding='utf-8'))
    question_path=PRIOR/'next_structured_kernel_question.json'
    question=read_bound(question_path,terminal)
    assert question['frozen_kernel']['weights']==[1,1]
    assert question['frozen_kernel']['dimensions']==[2,2688,6528]
    prior=read_bound(PRIOR/'result.json',terminal)
    old_final=json.loads((GAUSSIAN/'final_state.json').read_text(encoding='utf-8'))
    old=decode(read_bound(GAUSSIAN/'result.json',old_final))
    retained=next(r for r in old['cases'] if r['rho']==F(1,2) and r['t']==F(1,2))
    c=retained['covariance'];v=retained['compatible_triangular_transport']
    k=[[F(0),F(-1,4)],[F(-1,4),F(0)]]
    j=add(mul(v,c),scale(k,-1))
    ecov=add(add(mul(mul(v,c),trans(v)),scale(add(mul(v,trans(k)),mul(k,trans(v))),-1)),[[F(2),F(1,2)],[F(1,2),F(2)]])
    assert j==[[0,F(1,4)],[F(-1,4),0]] and ecov==[[2,F(17,30)],[F(17,30),2]]
    sigma4=[c[i]+trans(j)[i] for i in range(2)]+[j[i]+ecov[i] for i in range(2)]
    sigma=[[sigma4[i%4][j2%4] if i//4==j2//4 else F(0) for j2 in range(8)] for i in range(8)]
    qmap=[[F(1),0,0,0,F(-1),0,0,0],[0,F(1),0,0,0,F(-1),0,0]]
    assert mul(mul(qmap,sigma),trans(qmap))==scale(c,2)
    w=mul(sigma,trans(qmap))
    @lru_cache(None)
    def tilted(beta):
        inv,unused=inverse2(add(scale([[F(1),0],[0,F(1)]],1/(2*beta)),scale(c,2)))
        covariance=add(sigma,scale(mul(mul(w,inv),trans(w)),-1))
        unused,det=inverse2(add([[F(1),0],[0,F(1)]],scale(c,4*beta)))
        @lru_cache(None)
        def moment(indices):
            if not indices:return F(1)
            if len(indices)%2:return F(0)
            i=indices[0]
            return sum(covariance[i][indices[a]]*moment(indices[1:a]+indices[a+1:]) for a in range(1,len(indices)))
        def expectation(poly):return sum(value*moment(indices) for indices,value in poly.items())
        return expectation,det
    xq=[p_add(var(0),p_scale(var(4),-1)),p_add(var(1),p_scale(var(5),-1))]
    e=[var(2),var(3)];ep=[var(6),var(7)]
    dot={};left={};right={}
    for i in range(2):
        dot=p_add(dot,p_mul(e[i],ep[i]))
        left=p_add(left,p_mul(e[i],xq[i]));right=p_add(right,p_mul(ep[i],xq[i]))
    product=p_mul(left,right)
    radial_square=p_add(p_mul(left,left),p_mul(right,right))
    def field_poly(length2):return p_add(p_scale(dot,1/length2),p_scale(product,-1/length2**2))
    local_poly=field_poly(F(1));expect_local,local_det=tilted(F(1))
    local_moment=expect_local(p_mul(local_poly,local_poly));assert local_moment>0
    local_eh2=float(local_moment)/math.sqrt(float(local_det))
    local_signal=next(r for r in prior['rows'] if r['dimension']==2 and r['bandwidth_rule']=='1')['population_B_minus_T_signal']['value']
    rows=[];n=128
    for dimension in question['frozen_kernel']['dimensions']:
        m=dimension-2;length2=F(dimension)
        global_poly=field_poly(length2)
        ex,det=tilted(1/length2)
        coupled_second=ex(p_mul(global_poly,global_poly))
        b2c2=ex(radial_square)
        variance_noise=F(4*m)*(length2**2+2*length2+m+2)/(length2**2*(length2+2)**2)
        mixed_noise=2*b2c2*m*(length2/(length2+2))/length2**4
        global_factor=coupled_second+variance_noise+mixed_noise
        assert global_factor>0
        log_global_z2=-.5*math.log(float(det))-.5*m*math.log1p(float(2/length2))
        global_eh2=math.exp(log_global_z2)*float(global_factor)
        cross_ex,cross_det=tilted((1+1/length2)/2)
        cross_factor=cross_ex(p_mul(local_poly,global_poly));assert cross_factor>=0
        log_cross_z=-.5*math.log(float(cross_det))-.5*m*math.log1p(float(1/length2))
        cross=math.exp(log_cross_z)*float(cross_factor)
        assert cross<=math.sqrt(local_eh2*global_eh2)*(1+1e-12)
        total_eh2=local_eh2+global_eh2+2*cross
        variance=2*total_eh2/(n*(n-1));sd=math.sqrt(variance)
        bound_sd=math.sqrt(2/(n*(n-1)))*(math.sqrt(local_eh2)+2)
        assert sd<=bound_sd*(1+1e-12)
        old_row=next(r for r in prior['rows'] if r['dimension']==dimension and r['bandwidth_rule']=='D')
        global_signal=old_row['population_B_minus_T_signal']['value']
        signal=local_signal+global_signal
        v_at_T=F(4,n)+F(2,n)
        v_B_minus_T=(n-1)/n*signal-float(F(2,15*n)*(1+1/length2))
        rows.append(dict(dimension=dimension,local_signal=local_signal,global_signal=global_signal,
            sum_signal=signal,local_pair_second_moment=local_eh2,global_pair_second_moment=global_eh2,
            cross_pair_moment=cross,pair_second_moment=total_eh2,
            unbiased_U_variance_at_T=variance,unbiased_U_sd_at_T=sd,
            exact_local_pair_second_over_normalizer=local_moment,
            exact_global_pair_second_over_normalizer=global_factor,
            exact_cross_pair_over_normalizer=cross_factor,
            signal_over_null_sd=signal/sd,valid_U_sd_upper_bound=bound_sd,
            expected_V_at_T=v_at_T,expected_V_B_minus_T=v_B_minus_T,
            reference_limit='Exact Gaussian value-statistic variance up to displayed square-root/log rounding; not gradient variance or testing power.'))
    result=dict(status='COMPLETE_FIXED_LOCAL_GLOBAL_WEAK_KERNEL_REFERENCE_SIGNAL_AND_VARIANCE',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),rows=rows,
        zero_identification='For positive fixed kernel weights L_sum=L_local+L_global; global zero-identification conditions are retained. A finite local-only family cannot claim full joint conditional identification.',
        exact_variance_derivation={
            'local':'Use jointly Gaussian (X,e,X_prime,e_prime), tilt by exp(-||q_local||^2), and exact Wick moments through degree eight.',
            'global':'Integrate independent nuisance residual noises first: P0^2+4||I/L-qq^T/L^2||_F^2+2(b^2+c^2)||q||^2/L^4; then Gaussian radial moments.',
            'cross':'Nuisance residual means are zero; only the coupled-block polynomial survives, tilted by exp[-(1+1/L)||q_local||^2/2].',
            'U':'Both component kernel feature means vanish at T; Var(U_sum)=2 E[(h_local+h_global)^2]/[n(n-1)].',
            'upper':'||mixed_global_derivative_kernel||op<=1/L, E||e||^2=2D, so E[h_global^2]<=4 at L=D; Minkowski provides the displayed independent upper bound.'},
        limitations=['Known privileged two-coordinate block only in this reference, not a discovered physical/audio-conditioned block.',
            'Condition factor one; original full C, BN, masks, clean proxy and eight auxiliary objectives remain unadmitted.',
            'No parameter/bandwidth/block search, no sampling, no data fitting, no quality improvement conclusion.'],
        model_calls=0,array_reads=0,random_draws=0,updates=0,remote_roles=0,quality_measurements_added=0,
        input_bindings=[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                        for p in (question_path,PRIOR/'result.json',GAUSSIAN/'result.json')],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        elapsed_seconds=time.perf_counter()-started)
    with (OUT/'result.json').open('x',encoding='utf-8',newline='\n') as f:json.dump(encode(result),f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps(dict(status=result['status'],local_pair_second_moment=local_eh2,
        rows=[{k:r[k] for k in ('dimension','sum_signal','unbiased_U_sd_at_T','signal_over_null_sd','expected_V_B_minus_T')} for r in rows],
        elapsed_seconds=result['elapsed_seconds'])))


if __name__=='__main__':main()
