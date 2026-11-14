"""Analytic conditional-mean information screen, stdlib scalar witnesses only."""
import ast
import datetime
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_denoiser_information_CPU_20261108_v1'
PREV=ROOT/'logs/c010_support_statistics_provenance_CPU_20261108_v1'
START=time.perf_counter()

def binding(p):
    b=p.read_bytes();return dict(path=str(p.relative_to(ROOT)),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def bound(p,final):
    b=next(x for x in final['files'] if x['path'].replace('\\','/')==str(p.relative_to(ROOT)).replace('\\','/'))
    assert binding(p)==b
    return json.loads(p.read_text(encoding='utf-8'))
def enc(v):
    if isinstance(v,F):return dict(exact=str(v),approximate=float(v))
    if isinstance(v,dict):return {k:enc(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [enc(x) for x in v]
    return v
def write(name,value):
    with (OUT/name).open('x',encoding='utf-8',newline='\n') as f:json.dump(enc(value),f,ensure_ascii=False,indent=2);f.write('\n')

def main():
    OUT.mkdir(exist_ok=False)
    pf=json.loads((PREV/'final_state.json').read_text(encoding='utf-8'))
    qp=PREV/'next_denoiser_information_question.json';bound(qp,pf)
    scope=ROOT/'logs/c010_full_nine_weak_compatibility_CPU_20261108_v1'
    sf=json.loads((scope/'final_state.json').read_text(encoding='utf-8'))
    source_path=scope/'source_functions.json';sources=bound(source_path,sf)
    transformer=next(m for m in sources['members'] if m['member']=='models/transformer.py')
    fn=next(f for f in transformer['functions'] if f['name']=='_forward_impl')
    assert '(expression - t_expand * exp_noise_t).detach()' in fn['source']
    assert "audio_emb = torch.cat((audio_emb, expr_cond), dim=-1)" in fn['source']
    assert transformer['sha256']=='71523cfd8e7fcfdb2ca9331a5b4905f3598cf76ff33fdcddd14974a07a50f0df'
    # New non-Gaussian binary prior, not a repeat of the old Gaussian time grid.
    t=F(1,2);a=1-t;b=t;kappa=a/(b*b)
    assert kappa==2
    x=F(1,4);mean=math.tanh(float(kappa*x));variance=1-mean*mean
    direct_derivative=float(kappa)/math.cosh(float(kappa*x))**2
    covariance_derivative=float(a/(b*b))*variance
    assert math.isclose(direct_derivative,covariance_derivative,rel_tol=1e-14)
    posterior_plus=(1+mean)/2
    assert math.isclose(posterior_plus,1/(1+math.exp(-4*float(x))),rel_tol=1e-14)
    eps=F(1,100);freq=1000
    def ideal(s):return math.tanh(2*s)
    def approximate(s):return ideal(s)-float(eps)*math.sin(freq*s)
    def derivative(s):return 2/math.cosh(2*s)**2-float(eps)*freq*math.cos(freq*s)
    left=math.pi/(2*freq);right=math.pi/freq
    assert approximate(0)==0 and approximate(left)<0<approximate(right)
    assert derivative(0)==-8 and derivative(right)>0
    # The sign proof uses tanh(u)<u and pi<4, not these rounded numbers.
    assert F(4,freq)<eps
    write('primary_source_note.json',dict(
        work='Dytso, Poor, Shamai: A General Derivative Identity for the Conditional Mean Estimator in Gaussian Noise and Some Applications',
        arxiv_url='https://arxiv.org/abs/2104.01883',arxiv_version_checked='v1, submitted 2021-04-05; no later arxiv version shown',
        author_pdf_url='https://www.princeton.edu/~adytso/papers/EB.pdf',author_pdf_pages=6,
        verified_sections=['Section II: independent full-rank Gaussian noise','Theorem 1, equation 4','Proposition 1, equation 7'],
        verified_claim='Jacobian of a conditional mean is a conditional covariance times inverse Gaussian noise covariance, with output-row/input-column convention.',
        failed_alternate_fulltext='NSF 10444847 fetch timed out; no published full-version verification claimed.',
        own_extension='Scaled bridge, conditional fixed-C affine-support injectivity/sufficiency and learned-readout counterexamples are derived in the companion record, not attributed as project results from the paper.'))
    result=dict(status='COMPLETE_IDEAL_DENOISER_INFORMATION_PRESERVATION_WITH_LEARNED_COUNTEREXAMPLE',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        source_binding=dict(member=transformer['member'],sha256=transformer['sha256'],function=fn['name'],line=fn['line']),
        analytic_result=dict(assumptions='Fixed external C, 0<t<1, finite second moments, independent isotropic Gaussian source noise, essential affine support of Y_E.',
            scaled_identity='D_x m_E(x)=((1-t)/t^2) Cov(Y_E|X_E=x,C)',
            injectivity='Positive definite restricted covariance makes m_E strictly monotone and injective on the effective affine-support coordinates.',
            sufficiency='Dropped orthogonal Gaussian noise is independent of target and gesture noise; m_E preserves the effective X_E statistic, including after observing X_G.',
            scope='Not a theorem about actual learned X_E-t*v_E, global inverse stability or finite precision.'),
        nonGaussian_binary_witness=dict(prior='Y_E=S in {-1,+1} equally likely, Y_G=S; independent Gaussian corruption in both blocks',
            time=t,ideal_mean='m_E(x)=tanh(2x)',derivative='2 sech^2(2x)',
            input_x=x,posterior_mean=mean,posterior_variance=variance,
            derivative_direct=direct_derivative,derivative_covariance=covariance_derivative,
            posterior_G_given_both='P(Y_G=+1|X_E=x_E,X_G=x_G)=logistic(4*(x_E+x_G))',
            rank_deficient_extension='Y_E=(S,0), m_E=(tanh(2x_1),0): ambient noninjectivity drops only independent x_2 nuisance and preserves gesture-relevant information.'),
        learned_counterexample=dict(readout='m_hat(x)=tanh(2x)-epsilon*sin(1000*x)',epsilon=eps,
            uniform_mean_error_bound=eps,mean_squared_error_bound=eps*eps,
            induced_field='v_hat=(x-m_hat)/t',expression_FM_excess_bound=eps*eps/(t*t),
            derivative_at_zero=F(-8),left_input=left,right_input=right,
            readout_at_left=approximate(left),readout_at_right=approximate(right),derivative_at_right=derivative(right),
            proof='m_hat(0)=0, m_hat(pi/2000)<0, m_hat(pi/1000)>0. Every output between the negative value and zero has two distinct positive inverse branches. Positive Gaussian-mixture input density makes this an a.s. sufficiency failure, not merely a zero-probability collision.',
            scope='A fixed analytic witness, not a fitted model; frequency is along a scalar noisy-state coordinate, not motion Hz or generated jerk.'),
        local_global_caution='The map (u,v)->(exp(u)*cos(v),exp(u)*sin(v)) has everywhere nonzero Jacobian determinant but is periodic in v; local nonsingularity alone does not imply global injectivity.',
        model_calls=0,array_reads=0,random_draws=0,VJP=0,updates=0,remote_roles=0,quality_measurements_added=0,
        general_proof_kind='Written conditional-probability/affine-support proof; the program only checks source bindings and fixed scalar algebra, not a formal proof assistant.',
        input_bindings=[binding(qp),binding(source_path)],script_binding=binding(Path(__file__)),
        scalar_elapsed_seconds=time.perf_counter()-START)
    write('result.json',result)
    print(json.dumps(dict(status=result['status'],binary_derivative=direct_derivative,
        learned_derivative_zero=-8,uniform_error=float(eps),remote_roles=0,model_calls=0,elapsed=result['scalar_elapsed_seconds'])))

if __name__=='__main__':
    try:main()
    except BaseException:
        if OUT.exists():
            with (OUT/'STOP.txt').open('x',encoding='utf-8') as f:f.write(traceback.format_exc())
        raise
