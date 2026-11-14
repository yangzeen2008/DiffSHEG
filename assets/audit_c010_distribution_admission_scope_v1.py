"""Check whether per-draw GT-gradient monotonicity is a necessary admission rule.

Fixed finite-support mathematical witness, pure stdlib. No real trajectories,
models, derivatives, weights, training, scoring-formula search or holdout.
"""
from pathlib import Path
from fractions import Fraction as F
import hashlib
import itertools
import json
import math
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_distribution_admission_scope_20261025'
def read(p):return json.loads(Path(p).read_text('utf8'))
def bind(p):
    p=Path(p);data=p.read_bytes()
    return dict(path=str(p),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
def check(x):assert bind(x['path'])==x,'Changed source '+x['path']
def save(n,x):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def term(a,b):return F((a-b)**2,2)
def add_exp(poly,exponent,coefficient):
    poly[exponent]=poly.get(exponent,F(0))+coefficient
    if not poly[exponent]:del poly[exponent]
def derivative(a,b,y):
    p={};add_exp(p,term(a,y),F(a-y,2));add_exp(p,term(a,b),-F(a-b,2));return p
def evaluate(poly):return math.fsum(float(v)*math.exp(-float(e)) for e,v in poly.items())
def serialize(poly):return {str(e):str(v) for e,v in sorted(poly.items())}
def kernel(a,b):return math.exp(-(a-b)**2/2)
def score(a,b,y):return .5*(1+kernel(a,b)-kernel(a,y)-kernel(b,y))

def main():
    start=time.monotonic();OUT.mkdir(exist_ok=False)
    sources=[ROOT/'logs/c010_joint_feature_kernel_20261025/final_handoff_v1.json',
        ROOT/'logs/c010_joint_feature_kernel_20261025/joint_kernel_admission_v1.json',
        ROOT/'logs/c010_weakened_crps_target_20261025/final_handoff_v1.json',
        ROOT/'logs/c010_e095_fixed_risk_20261025/final_handoff_v1.json',
        ROOT/'paper-workbench/records/2026-10-25-c010-conditional-distributional-objective.md',
        ROOT/'paper-workbench/records/2026-10-14-centered-motion-direction-and-amplitude-conflict.md']
    bindings=[bind(Path(__file__))]+[bind(p) for p in sources]
    save('frozen_plan_v1.json',dict(status='CHECK_ADMISSION_INFERENCE_NOT_ANOTHER_OBJECTIVE',input_bindings=bindings,
        logical_question='Does one positive per-draw GT-error output slope disprove a correctly specified conditional distribution objective?',
        fixed_law='P=Q: uniform modes with normalized physical amplitude energies1,2,3 under one fixed condition',
        fixed_score='Existing Gaussian kernel pair score, h=1 in this mathematical energy coordinate; not a bandwidth chosen for real data',
        realization='A_t=0.2*sin(2*pi*t/60), rotations with scale sqrt(mode); normalized full amplitude energy=mode. Entire20D energy feature vector lies on a ray; h=norm(ray) gives this same kernel. No motion arrays constructed.',
        physical_domain='2*0.2*sqrt(3)<pi, so same-axis pairwise principal angles remain valid',
        expectation='Enumerate all27 independent draw1/draw2/target mode triples, probability1/27; do not force different modes',
        output_checks='Exact symbolic sums of exp(-0),exp(-1/2),exp(-2) coefficients for shared generator-mode gradients; report per-draw amplitude-error slopes only away from target ties',
        alternative='Fixed collapsed prediction at mode2 only, for an independent risk comparison',
        expected_discriminator='A calibrated true law with some positive local GT-error slope falsifies the alleged necessity of universal per-draw monotonicity. It does not show any current real candidate is good.',
        no_real_quality_gate_changed=True,no_new_candidate_or_hyperparameter_selected=True,
        primary_sources=[dict(url='https://empslocal.ex.ac.uk/people/staff/ferro/Publications/ferro2013.pdf',location='Definition1: fairness is an expectation over random ensemble and observation'),
            dict(url='https://jmlr.org/papers/volume13/gretton12a/gretton12a.pdf',location='characteristic Gaussian kernel and Lemma6 MMD expansion')],
        limits=dict(seconds=30,output_bytes=1<<20),model_calls=0,new_model_VJPs=0,new_autodiff_calls=0,
        new_model_generated_motion=0,optimizer_updates=0,queued_actions=[]))
    for b in bindings:check(b)
    assert 2*.2*math.sqrt(3)<math.pi
    modes=(1,2,3);expected=[{}, {}, {}];events=[];risk_poly={};bad=[]
    for a,b,y in itertools.product(modes,repeat=3):
        grad1=derivative(a,b,y);grad2=derivative(b,a,y)
        for mode,grad in [(a,grad1),(b,grad2)]:
            for exponent,coefficient in grad.items():add_exp(expected[mode-1],exponent,coefficient/F(27))
        for e,v in [(F(0),F(1,2)),(term(a,b),F(1,2)),(term(a,y),-F(1,2)),(term(b,y),-F(1,2))]:add_exp(risk_poly,e,v/F(27))
        ds=[]
        for i,(u,v,grad) in enumerate([(a,b,grad1),(b,a,grad2)]):
            d=evaluate(grad)
            amp_error=.2*abs(math.sqrt(u)-math.sqrt(y))
            slope=None if u==y else -.2*math.copysign(1,u-y)*d/(2*math.sqrt(u))
            item=dict(draw=i+1,mode=u,other_mode=v,target_mode=y,energy_derivative=serialize(grad),
                derivative_value=d,physical_amplitude_error_radians=amp_error,
                own_amplitude_error_slope_under_negative_energy_gradient=slope,
                sign='target_tie_not_used' if slope is None else ('increase' if slope>1e-12 else ('decrease' if slope < -1e-12 else 'zero')))
            ds.append(item)
            if item['sign']=='increase':bad.append(dict(draw1=a,draw2=b,target=y,draw=i+1,slope=slope,event_probability='1/27'))
        events.append(dict(draw1=a,draw2=b,target=y,probability='1/27',score=score(a,b,y),draws=ds))
    assert all(not p for p in expected),'Expected generator-mode gradient must cancel exactly at true distribution'
    assert len(events)==27 and any(x['draw1']==1 and x['draw2']==2 and x['target']==3 and x['draw']==1 for x in bad)
    collapsed={}
    for y in modes:
        for e,v in [(F(0),F(1)),(term(2,y),-F(1))]:add_exp(collapsed,e,v/F(3))
    excess=dict(collapsed)
    for e,v in risk_poly.items():add_exp(excess,e,-v)
    assert excess=={F(0):F(1,3),F(1,2):-F(4,9),F(2):F(1,9)}
    assert evaluate(excess)>0
    protected={
        'article/thesis_draft.md':'35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a',
        'article/experiment_results.md':'b9f0f6141b2a0f67d5c7e5645df718cee95cb4817d47dc1fcb2e4daef7b5048f',
        'logs/c010_arm_eight_update_screen_20261025/actual_run/gate_result_inclusive_timing_v2.json':'b7e9e6dc116014a9838b3526fb5c3a29568efa97f437c3ec1c38e3e7739edbcf'}
    for p,h in protected.items():assert bind(ROOT/p)['sha256']==h
    for b in bindings:check(b)
    assert time.monotonic()-start<30
    assert not any(n.split('.')[0] in ('numpy','scipy','torch','models','trainers','datasets') for n in sys.modules)
    witness=dict(status='PER_DRAW_MONOTONICITY_IS_NOT_NECESSARY_FOR_CORRECT_DISTRIBUTION_LEARNING',
        true_prediction_law_equals_target_law=True,exact_iid_triples=27,expected_shared_mode_gradient_symbolic=[serialize(p) for p in expected],
        exact_true_risk=serialize(risk_poly),true_risk=evaluate(risk_poly),exact_collapsed_risk=serialize(collapsed),collapsed_risk=evaluate(collapsed),
        collapsed_excess_risk=evaluate(excess),collapsed_excess_factorization='(t-1)^2*(t^2+2*t+3)/9>0, t=exp(-1/2)',
        positive_per_draw_error_slopes=bad,events=events,
        old_joint_kernel_local_witness_remains_valid=True,real_joint_kernel_quality_passed=False,
        no_real_FM_root_cause_inference=True,original_inputs_articles_and_gate_unchanged=True,
        toy_bandwidth=1,real_candidate_bandwidths_evaluated=0,new_model_calls=0,new_autodiff_calls=0,new_model_VJPs=0,
        new_model_generated_motion=0,optimizer_updates=0,wall_seconds=time.monotonic()-start)
    save('finite_law_scope_witness_v1.json',witness)
    scope=dict(status='LOCAL_GUARANTEE_AND_DISTRIBUTIONAL_ADMISSION_SEPARATED',
        correction='The recent local counterexamples refute universal per-draw protection claims, not population propriety or the possibility of useful stochastic learning. Do not use that single test alone as a rejection rule for statistical objectives.',
        evidence_roles=[
            dict(evidence='Actual8-update and retrieval quality regressions',role='Observed finite quality failure under old gate',decision='Keep original REGRESSION_STOP; no promotion'),
            dict(evidence='RawFM residual prefers static controls',role='Counterexample to standalone physical-quality judgment',decision='Keep rejection of that use'),
            dict(evidence='Asymmetric selective repulsion or weakened-CRPS target changes',role='Original calibration claim fails or changes',decision='Keep mathematical boundaries; biased objectives require explicit different goals'),
            dict(evidence='FairCRPS per-pair zero gradients and joint Gaussian positive local slopes',role='No universal per-draw protection guarantee',decision='Statistical score remains mathematically valid where already established; real quality unvalidated'),
            dict(evidence='E095 original risk lower but joint deployment quality not better',role='Observed optimization/deployment disconnect',decision='Stronger than single-draw gradient anecdotes; still not proof of a unique FM root cause')],
        future_admission='Separate data/condition integrity, actual promised invariants, population objective, and observed finite quality. A single local slope must not stand in for a real learning comparison.',
        current_action='Close the automatic one-pair score-substitution loop; do not invent another scoring variant or projection from this witness.',
        next_research_question='Can one uniquely frozen statistical objective improve actual rollout joint quality against a matched-budget original-objective control?',
        execution_ready=False,missing_before_any_future_trial=['one uniquely justified candidate configuration independent of current-pair tuning','matched finite budget and fixed monitoring/quality protocol','authorization for any actual learning updates'],
        standing_user_constraint='No additional training; no model run, new sampling or training queued in this turn',
        old_gate_status='REGRESSION_STOP',training_admission=False,queued_actions=[],new_model_calls=0,new_model_generated_motion=0,optimizer_updates=0)
    save('research_admission_scope_v1.json',scope)
    assert sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<1<<20
    print(json.dumps(dict(status=scope['status'],exact_iid_triples=27,positive_per_draw_error_slopes=len(bad),
        expected_mode_gradients_exactly_zero=True,true_risk=witness['true_risk'],collapsed_risk=witness['collapsed_risk'],
        real_quality_passed=False,training_admission=False,wall_seconds=witness['wall_seconds']),indent=2))

if __name__=='__main__':main()
