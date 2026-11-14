"""Kernel weak-flux identification notes and scalar Gaussian algebra only."""
from fractions import Fraction as F
import datetime
import hashlib
import json
import math
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_rich_weak_norm_screen_CPU_20261108_v1'
PRIOR=ROOT/'logs/c010_weak_continuity_moments_CPU_20261108_v1'
GAUSSIAN=ROOT/'logs/c010_triangular_gaussian_screen_CPU_20261108_v1'


def transpose(a):return [list(row) for row in zip(*a)]
def mul(a,b):return [[sum(x*y for x,y in zip(row,col)) for col in zip(*b)] for row in a]
def add(a,b):return [[x+y for x,y in zip(ra,rb)] for ra,rb in zip(a,b)]
def scale(a,s):return [[s*x for x in row] for row in a]
def trace(a):return sum(a[i][i] for i in range(len(a)))
def sym(a):return scale(add(a,transpose(a)),F(1,2))


def inverse(a):
    d=a[0][0]*a[1][1]-a[0][1]*a[1][0]
    assert d>0
    return [[a[1][1]/d,-a[0][1]/d],[-a[1][0]/d,a[0][0]/d]],d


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


def read_bound(path,terminal):
    raw=path.read_bytes()
    b=next(b for b in terminal['files'] if b['path'].replace('\\','/')==str(path.relative_to(ROOT)).replace('\\','/'))
    assert len(raw)==b['bytes'] and hashlib.sha256(raw).hexdigest()==b['sha256']
    return json.loads(raw)


def main():
    started=time.perf_counter();OUT.mkdir(exist_ok=False)
    prior_final=json.loads((PRIOR/'final_state.json').read_text(encoding='utf-8'))
    question_path=PRIOR/'next_rich_weak_norm_screen.json'
    question=read_bound(question_path,prior_final)
    old_final=json.loads((GAUSSIAN/'final_state.json').read_text(encoding='utf-8'))
    old=decode(read_bound(GAUSSIAN/'result.json',old_final))
    rows=[]
    for row in old['cases']:
        if row['rho']!=F(1,2):continue
        c=row['covariance'];a=row['bayes_velocity_matrix']
        r,det=inverse(add([[F(1),F(0)],[F(0),F(1)]],scale(c,2)))
        checks={}
        for name,velocity in [('A',a),('B',row['triangular_risk_minimizer']),('T',row['compatible_triangular_transport'])]:
            d=add(velocity,scale(a,-1));dc=mul(d,c);h=sym(dc)
            weak_factor=trace(mul(h,r))**2+2*trace(mul(mul(mul(h,r),h),r))
            vector_factor=trace(mul(mul(dc,r),transpose(dc)))
            assert weak_factor>=0 and vector_factor>=0
            checks[name]=dict(weak_norm_over_normalizer=weak_factor,
                              plain_vector_norm_over_normalizer=vector_factor)
        assert checks['A']['weak_norm_over_normalizer']==checks['T']['weak_norm_over_normalizer']==0
        assert checks['B']['weak_norm_over_normalizer']>0
        assert checks['T']['plain_vector_norm_over_normalizer']>0
        rows.append(dict(t=row['t'],bandwidth_squared=1,
            spectral_tilt_covariance=r,normalizer_determinant=det,
            normalizer_formula='1/sqrt(normalizer_determinant)',checks=checks))
    mid=next(r for r in rows if r['t']==F(1,2))
    assert mid['checks']['B']['weak_norm_over_normalizer']==F(22,1323)
    assert mid['checks']['T']['plain_vector_norm_over_normalizer']==F(4,63)
    # Constructed two-point scalar residuals: kernel block can have a negative cross entry.
    cross=-3*math.exp(-2)
    u_stat=cross
    v_stat=(1+cross)/2
    assert cross<0 and v_stat>0 and 1+cross>0 and 1-cross>0
    assert abs(v_stat-(u_stat/2+F(1,2)))<1e-15
    result=dict(status='COMPLETE_RICH_GRADIENT_TEST_WEAK_NORM_IDENTIFICATION_SCREEN_NOT_TRAINING_ADMISSION',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),gaussian_kernel_checks=rows,
        kernel_definition='k(z,z_prime)=Gaussian(C,C_prime)*Gaussian(t,t_prime)*exp(-||x-x_prime||^2/(2*l_x^2)); z=(C,t,x).',
        operator='K_xx_prime=k*(I/l_x^2-(x-x_prime)(x-x_prime)^T/l_x^4).',
        pair_criterion='h_ij=e_i^T K_xx_prime(z_i,z_j) e_j, e=v_theta(X,C,t)-U.',
        population_norm='L=||E[e dot grad_x k(z,.)]||_H^2=E_independent[h_12].',
        fourier_identification={
            'flux':'Finite signed vector measure F(dz)=E[e 1_{z in dz}].',
            'formula':'L=integral |omega_x dot F_hat(omega)|^2 rho_k(omega) d omega, with fixed Fourier normalization.',
            'zero_equivalence':'For positive Gaussian spectral density on all finite-dimensional coordinates and finite flux, L=0 iff div_x F=0 distributionally.',
            'path_conditions':'Full external C and positive time-design support; reference bridge is valid; suitable boundary/integrability and unique well-posed conditional ODE.',
            'scope':'Population zero identifies weak continuity, not a unique velocity or quantitative small-loss endpoint quality.'},
        rejected_shortcuts=['Plain vector KCM conditioned on (X,C,t) requires E[e|X,C,t]=0, hence Bayes A; this excludes compatible T.',
            'Off-the-shelf KSD requires target density score; bridge U is not a density score.',
            'A coarsened C kernel or finitely sampled times does not certify the full original conditional path.'],
        finite_statistics={
            'unbiased_U':'1/[n(n-1)] sum_i_not_j h_ij, for genuinely independent sample tuples and a fixed pointwise field.',
            'PSD_V':'1/n^2 sum_all_i_j h_ij=(n-1)/n*U+sum_i ||e_i||^2/(n^2*l_x^2).',
            'expected_V':'(n-1)/n*L+E||e||^2/(n*l_x^2): an added pointwise-FM component.',
            'two_point_example':dict(x=[0,2],residuals=[1,1],bandwidth=1,mixed_cross=cross,U=u_stat,V=v_stat),
            'independence':'Independent draws may coincide in endpoint value; this differs from deliberately sharing one random GT across two noise branches.',
            'batch_limit':'Train-mode BatchNorm, clustered data and without-replacement schedules need a separate estimand/independence argument.'},
        gaussian_formula='For X~N(0,C), conditional mean residual D X: R=(I+2C)^-1, Z=det(I+2C)^-1/2, H=sym(D C); L_weak/Z=tr(HR)^2+2tr(HRHR), L_vector/Z=tr(D C R C D^T).',
        sources=[dict(title='Kernel Conditional Moment Test via Maximum Moment Restriction',authors='Muandet, Jitkrittum, Kuebler',
            venue='UAI 2020, PMLR 124',version='arXiv 2002.09225v3, 2020-06-19',
            url='https://arxiv.org/html/2002.09225v3',sections=['3.1 Theorem 3.2','3.2 Theorem 3.3','4 equation 10']),
            dict(title='A Kernelized Stein Discrepancy for Goodness-of-fit Tests',authors='Liu, Lee, Jordan',
            venue='ICML 2016, PMLR 48',url='https://proceedings.mlr.press/v48/liub16.pdf',
            sections=['2.2 score operator','3.6/3.8 RKHS construction','4 U/V statistics'])],
        limitations=['New operator derivation, not a claim of paper novelty or an already established DiffSHEG training method.',
            'Original clean proxy/eight auxiliary losses and full quality remain unresolved.',
            'Bandwidth, state/condition dimension and finite-sample resolution may make the zero-identification result practically weak.'],
        model_calls=0,array_reads=0,random_draws=0,updates=0,remote_roles=0,quality_measurements_added=0,
        input_bindings=[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                        for p in (question_path,GAUSSIAN/'result.json')],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        elapsed_seconds=time.perf_counter()-started)
    with (OUT/'result.json').open('x',encoding='utf-8',newline='\n') as f:
        json.dump(encode(result),f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps(dict(status=result['status'],exact_gaussian_cells=len(rows),middle=encode(mid),
        finite_pair=result['finite_statistics']['two_point_example'],elapsed_seconds=result['elapsed_seconds'])))


if __name__=='__main__':main()
