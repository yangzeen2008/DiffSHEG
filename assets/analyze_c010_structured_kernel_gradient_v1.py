"""Frozen Gaussian reference gradient moments; stdlib only, no sampling."""
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import datetime
import hashlib
import json
import math
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_structured_kernel_gradient_CPU_20261108_v1'
PRIOR=ROOT/'logs/c010_structured_kernel_reference_CPU_20261108_v1'
START=time.perf_counter()

def tr(a):return list(map(list,zip(*a)))
def mm(a,b):return [[sum(x*y for x,y in zip(r,c)) for c in zip(*b)] for r in a]
def ma(a,b):return [[x+y for x,y in zip(r,s)] for r,s in zip(a,b)]
def ms(a,s):return [[s*x for x in r] for r in a]
def ident(n):return [[F(i==j) for j in range(n)] for i in range(n)]
def invdet(a):
    n=len(a);b=[list(r)+s for r,s in zip(a,ident(n))];det=F(1)
    for i in range(n):
        if not b[i][i]:
            j=next(j for j in range(i+1,n) if b[j][i]);b[i],b[j]=b[j],b[i];det=-det
        p=b[i][i];det*=p;b[i]=[x/p for x in b[i]]
        for j in range(n):
            if j!=i:
                q=b[j][i];b[j]=[x-q*y for x,y in zip(b[j],b[i])]
    return [r[n:] for r in b],det

def pa(a,b):
    c=dict(a)
    for k,v in b.items():c[k]=c.get(k,F(0))+v
    return {k:v for k,v in c.items() if v}
def ps(a,s):return {k:v*s for k,v in a.items() if v*s}
def pm(a,b):
    c={}
    for i,x in a.items():
        for j,y in b.items():
            k=tuple(sorted(i+j));c[k]=c.get(k,F(0))+x*y
    return {k:v for k,v in c.items() if v}
def pv(i):return {(i,):F(1)}
def dot(a,b):
    p={}
    for x,y in zip(a,b):p=pa(p,pm(x,y))
    return p
def encode(v):
    if isinstance(v,F):return dict(exact=str(v),approximate=float(v))
    if isinstance(v,dict):return {k:encode(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [encode(x) for x in v]
    return v
def bind(p):
    raw=p.read_bytes();return dict(path=str(p.relative_to(ROOT)),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def bound(p,final):
    b=next(x for x in final['files'] if x['path'].replace('\\','/')==str(p.relative_to(ROOT)).replace('\\','/'))
    assert bind(p)==b
    return json.loads(p.read_text(encoding='utf-8'))
def numeric(a,s=1.):return [[float(x)*s for x in r] for r in a]
def quad(a,v):return sum(v[i]*a[i][j]*v[j] for i in range(3) for j in range(3))
def psd(a):
    assert max(abs(a[i][j]-a[j][i]) for i in range(3) for j in range(3))<1e-10
    for i in range(3):assert a[i][i]>=-1e-12
    for i in range(3):
        for j in range(i):assert a[i][i]*a[j][j]-a[i][j]**2>=-1e-12
    assert float(invdet([[F(x) for x in r] for r in a])[1])>=-1e-12

def main():
    OUT.mkdir(exist_ok=False)
    final=json.loads((PRIOR/'final_state.json').read_text(encoding='utf-8'))
    qpath=PRIOR/'next_gradient_resolution_question.json'
    question=bound(qpath,final);previous=bound(PRIOR/'result.json',final)
    assert question['reference']['dimensions']==[2,2688,6528]
    assert question['reference']['weights']==[1,1] and question['reference']['sample_count']==128
    c=[[F(1,2),F(1,8)],[F(1,8),F(1,2)]]
    j=[[F(0),F(1,4)],[F(-1,4),F(0)]]
    e=[[F(2),F(17,30)],[F(17,30),F(2)]]
    sigma4=[c[i]+tr(j)[i] for i in range(2)]+[j[i]+e[i] for i in range(2)]

    @lru_cache(None)
    def tilt(copies,edges):
        size=4*copies
        sigma=[[sigma4[i%4][j2%4] if i//4==j2//4 else F(0) for j2 in range(size)] for i in range(size)]
        maps=[];weights=[]
        for left,right,weight in edges:
            for d in range(2):
                row=[F(0)]*size;row[4*left+d]=1;row[4*right+d]=-1
                maps.append(row);weights.append(weight)
        w=mm(sigma,tr(maps));qcov=mm(maps,w)
        precision=ma(qcov,[[1/weights[i] if i==j2 else F(0) for j2 in range(len(weights))] for i in range(len(weights))])
        inverse,unused=invdet(precision)
        tilted=ma(sigma,ms(mm(mm(w,inverse),tr(w)),-1))
        unused,det=invdet(ma(ident(len(weights)),[[weights[i]*x for x in row] for i,row in enumerate(qcov)]))
        assert det>0
        @lru_cache(None)
        def wick(indices):
            if not indices:return F(1)
            if len(indices)%2:return F(0)
            i=indices[0]
            return sum(tilted[i][indices[a]]*wick(indices[1:a]+indices[a+1:]) for a in range(1,len(indices)))
        def expect(poly):return sum(value*wick(indices) for indices,value in poly.items())
        return expect,det

    def features(copy):
        x,y=pv(4*copy),pv(4*copy+1)
        return [[x,{}],[{},x],[{},y]]
    def terms(left,right,length):
        ji,jj=features(left),features(right)
        ei=[pv(4*left+2),pv(4*left+3)];ej=[pv(4*right+2),pv(4*right+3)]
        q=[pa(pv(4*left+d),ps(pv(4*right+d),-1)) for d in range(2)]
        aa=[dot(v,q) for v in ji];bb=[dot(v,q) for v in jj]
        pq=[]
        for r in range(3):
            pq.append(pa(ps(pa(dot(ji[r],ej),dot(jj[r],ei)),1/length),
                         ps(pa(pm(aa[r],dot(ej,q)),pm(bb[r],dot(ei,q))),-1/length**2)))
        hh=[]
        for r in range(3):
            hh.append([pa(ps(pa(dot(ji[r],jj[s]),dot(ji[s],jj[r])),1/length),
                ps(pa(pm(aa[r],bb[s]),pm(aa[s],bb[r])),-1/length**2)) for s in range(3)])
        return pq,aa,bb,hh

    def expectation_matrix(ex,polys):return [[ex(p) for p in row] for row in polys]
    def outer_polys(a,b):return [[pm(x,y) for y in b] for x in a]
    def normalize(matrix,det,nuisance_log=0.):
        factor=math.exp(-.5*math.log(float(det))+nuisance_log)
        return numeric(matrix,factor)
    rows=[];n=128;delta=[F(0),F(8,15),F(-2,15)]
    for dimension in question['reference']['dimensions']:
        m=dimension-2;length=F(dimension)
        pl,al,bl,hl=terms(0,1,F(1));pg,ag,bg,hg=terms(0,1,length)
        # Population Hessian and zero mean gradient.
        ex,det=tilt(2,((0,1,F(1)),));hlocal=normalize(expectation_matrix(ex,hl),det)
        assert all(ex(p)==0 for p in pl)
        ex,det=tilt(2,((0,1,1/length),));hglobal=normalize(expectation_matrix(ex,hg),det,-.5*m*math.log1p(float(1/length)))
        assert all(ex(p)==0 for p in pg)
        hessian=ma(hlocal,hglobal);psd(hessian)
        _,hdet=invdet([[F(x) for x in r] for r in hessian]);assert hdet>0
        # Pair second moment B=E[g12 g12^T].
        ex,det=tilt(2,((0,1,F(2)),));bll=normalize(expectation_matrix(ex,outer_polys(pl,pl)),det)
        ex,det=tilt(2,((0,1,1+1/length),));blg=normalize(expectation_matrix(ex,outer_polys(pl,pg)),det,-.5*m*math.log1p(float(1/length)))
        ex,det=tilt(2,((0,1,2/length),));bgg=expectation_matrix(ex,outer_polys(pg,pg))
        w=length/(length+2)
        for r in range(3):
            for s in range(3):
                bgg[r][s]+=2*m*w/length**4*ex(pa(pm(ag[r],ag[s]),pm(bg[r],bg[s])))
        bgg=normalize(bgg,det,-.5*m*math.log1p(float(2/length)))
        btotal=ma(ma(bll,ma(blg,tr(blg))),bgg)
        # Shared-copy projection A=E[g12 g13^T]=Cov(E[g12|Z1]).
        p13l,a13l,b13l,unused=terms(0,2,F(1))
        p13g,a13g,b13g,unused=terms(0,2,length)
        ex,det=tilt(3,((0,1,F(1)),(0,2,F(1))))
        allocal=normalize(expectation_matrix(ex,outer_polys(pl,p13l)),det)
        ex,det=tilt(3,((0,1,F(1)),(0,2,1/length)))
        alg=normalize(expectation_matrix(ex,outer_polys(pl,p13g)),det,-.5*m*math.log1p(float(1/length)))
        ex,det=tilt(3,((0,1,1/length),(0,2,1/length)))
        agg=expectation_matrix(ex,outer_polys(pg,p13g))
        nuisance_det=(1+1/length)**2-1/(4*length**2)
        cross_q=F(1,2)/nuisance_det
        for r in range(3):
            for s in range(3):agg[r][s]+=2*m*cross_q/length**4*ex(pm(bg[r],b13g[s]))
        agg=normalize(agg,det,-.5*m*math.log(float(nuisance_det)))
        atotal=ma(ma(allocal,ma(alg,tr(alg))),agg)
        remainder=ma(btotal,ms(atotal,-2))
        leading=ms(atotal,4/n);degenerate=ms(remainder,2/(n*(n-1)))
        covariance=ma(leading,degenerate)
        for mat in (atotal,btotal,remainder,covariance):psd(mat)
        signal=.5*float(quad(hessian,delta));old=next(r for r in previous['rows'] if r['dimension']==dimension)
        assert math.isclose(signal,old['sum_signal'],rel_tol=2e-12,abs_tol=1e-14)
        grad_B=[float(sum(hessian[r][s]*delta[s] for s in range(3))) for r in range(3)]
        directional_sd=math.sqrt(float(quad(covariance,delta)))
        rows.append(dict(dimension=dimension,theta_order=['a','b','d'],population_gradient_at_T=[0,0,0],
            population_hessian=hessian,population_hessian_determinant=float(hdet),
            first_projection_covariance=atotal,pair_gradient_second_moment=btotal,degenerate_remainder_covariance=remainder,
            gradient_covariance_at_n128=covariance,gradient_sd_at_n128=[math.sqrt(covariance[i][i]) for i in range(3)],
            leading_covariance_4A_over_n=leading,remaining_covariance_2R_over_n_nminus1=degenerate,
            leading_trace_fraction=sum(leading[i][i] for i in range(3))/sum(covariance[i][i] for i in range(3)),
            population_gradient_at_B=grad_B,population_B_minus_T_signal=signal,
            fixed_B_minus_T_direction=list(delta),directional_gradient_mean_at_B=2*signal,
            directional_gradient_sd_at_T=directional_sd,directional_mean_B_over_null_sd=2*signal/directional_sd,
            expected_V_gradient_at_T=[F(0),-F(1,2*n)*(1+1/length),F(0)],
            exact_coupled_tilt_note='All polynomial Wick moments and tilt determinants are rational before final normalization; matrices displayed as floats.'))
    result=dict(status='COMPLETE_FIXED_WEAK_KERNEL_GRADIENT_PROJECTION_AND_COVARIANCE',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),rows=rows,
        formula='Cov(grad U)=4 A/n + 2(B-2A)/[n(n-1)], A=E[g12 g13^T], B=E[g12 g12^T], mean at T zero.',
        nuisance_integration='For pair g12 the only extra term is 2*m*w/L^4 E[a_r*a_s+b_r*b_s]; for shared-pair g12*g13 it is 2*m*cross_q/L^4 E[b12_r*b13_s].',
        exact_math='Independent centered Gaussian replicas, exponent-tilted covariance via Woodbury, rational Wick moments through degree eight; no numerical quadrature or sampling.',
        limitations=['Fixed affine 3-parameter reference only; not actual neural gradients, BatchNorm batches or Adam.',
            'Directional B mean divided by T noise is a resolution scale, not a hypothesis test power or optimizer success probability.',
            'Known local block and condition factor one; full C, masks, clean readout and eight auxiliary losses not admitted.'],
        model_calls=0,array_reads=0,random_draws=0,updates=0,remote_roles=0,quality_measurements_added=0,
        input_bindings=[bind(qpath),bind(PRIOR/'result.json')],source_binding=bind(Path(__file__)),
        scalar_elapsed_seconds=time.perf_counter()-START)
    with (OUT/'result.json').open('x',encoding='utf-8',newline='\n') as f:json.dump(encode(result),f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps(dict(status=result['status'],elapsed=result['scalar_elapsed_seconds'],
        rows=[{k:r[k] for k in ('dimension','gradient_sd_at_n128','leading_trace_fraction','directional_mean_B_over_null_sd')} for r in rows])))

if __name__=='__main__':
    try:main()
    except BaseException:
        if OUT.exists():
            with (OUT/'STOP.txt').open('x',encoding='utf-8') as f:f.write(traceback.format_exc())
        raise
