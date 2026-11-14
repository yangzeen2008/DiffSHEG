"""CPU-only audit of one cross-product conditional physical-moment proposal.

Reuses saved metric values/cotangents; never imports models or autodiff.
No joint weights, model derivatives, new trajectories or parameter updates.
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
OLD=ROOT/'logs/c010_real_pair_endpoint_directions_20261025'
PAIR=ROOT/'logs/c010_conditional_endpoint_real_pair_20261025'
OUT=ROOT/'logs/c010_conditional_energy_moments_20261025'
def read(p):return json.loads(Path(p).read_text('utf8'))
def bind(p):
    p=Path(p);raw=p.read_bytes()
    return dict(path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def check(row):
    assert bind(row['path'])==row,'Changed input '+row['path']
def save(n,x):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def sign(x,tol):return 'increase' if x>tol else ('decrease' if x < -tol else 'numerical_zero')

def main():
    start=time.monotonic();OUT.mkdir(exist_ok=False)
    old=read(OLD/'final_handoff_v1.json');prior=read(OLD/'corrected_v2/frozen_plan_v1.json')
    protected={x['path']:x for x in old['artifacts']}
    paths=[OLD/'corrected_v2/directional_result_v1.json',OLD/'corrected_v2/endpoint_directions_and_metric_gradients_v1.npz',OLD/'corrected_v2/numpy_readback_v1.json']
    inputs=[bind(Path(__file__)),bind(OLD/'final_handoff_v1.json'),bind(OLD/'corrected_v2/frozen_plan_v1.json')]+[protected[str(p)] for p in paths]
    inputs+=[x for x in prior['input_bindings'] if x['path'].endswith('.json') and 'scoring' in x['path']]
    assert len(inputs)==7
    plan=dict(status='FIXED_ONE_MOMENT_FORMULA_SAVED_PAIR_AUDIT',
        formula='L_g=(g(X1)-g(Y))*(g(X2)-g(Y)), X1 and X2 conditionally independent given C',
        population_target='E L_g=(E_Q g-E_P g)^2+Var_P(g); only the conditional feature mean is elicited',
        difference_from_E291='Conditional mean of physical energy, not relative per-realization energy regression',
        difference_from_full_ES='No full-trajectory separation: a cross-product of scalar physical feature residuals',
        selected_features='Each existing left/right arm full60 and six10-frame amplitude energies (14), and existing full/first/later interior jerk energies (6). No mixing or weight selection.',
        units='g=existing physical RMS squared, per feature separately; no division by the observed GT',
        fixed_source='Reuse one already exposed Wayne16 pair, not a new test set or independent confirmation',
        prior_results_known=True,plan_frozen_before_new_score_computation=True,
        local_readout='For each scalar feature contribution, compute its negative-output-gradient effect on its own absolute RMS deviation from GT using saved cotangent squared norm. Not a combined update or parameter guarantee.',
        sign_tolerance='1e-8+1e-7*abs(original RMS deviation); no coefficient or source search',
        synthetic='Exact finite-support energy distributions: P={0:1/2,2:1/2}, Q={1:1}; enumerate iid, compare fair cross-product and squared2-sample mean; physical smooth +/-A vs static/sqrt2 A mixture',
        decision='Do not promote as standalone repair if conditional-moment equivalence permits static mixtures or any current per-feature local error grows. Population propriety and sampled-gradient conflicts remain separate.',
        limits=dict(seconds=60,RSS_bytes=1<<30,output_bytes=2<<20),
        model_calls=0,new_autodiff_calls=0,new_model_VJPs=0,new_generated_motion=0,optimizer_updates=0,
        no_joint_loss_selected=True,no_training_or_sampling_queue=True,
        primary_sources=[dict(url='https://repository.library.noaa.gov/view/noaa/22327/noaa_22327_DS1.pdf',location='section2,eq3 and transformed-SE generalization,pp1323-1324'),
            dict(url='https://ascmo.copernicus.org/articles/11/23/2025/index.html',location='Proposition1 and SE transformation/power-variation discussion')],input_bindings=inputs)
    save('frozen_plan_v1.json',plan)
    for row in inputs:check(row)
    # Exact finite-distribution identity, conditional on the same C.
    P=[(F(0),F(1,2)),(F(2),F(1,2))];Q=[(F(1),F(1))]
    def risk(q,p,f):return sum(w1*w2*wy*f(a,b,y) for (a,w1),(b,w2),(y,wy) in itertools.product(q,q,p))
    fair=lambda a,b,y:(a-y)*(b-y)
    plugin=lambda a,b,y:((a+b)/2-y)**2
    exact={}
    for name,q in [('P',P),('deterministic_mean_feature',Q),('static',[(F(0),F(1))])]:
        mean=sum(a*w for a,w in q);var=sum(w*(a-mean)**2 for a,w in q)
        rf= risk(q,P,fair);rp=risk(q,P,plugin)
        assert rf==(mean-1)**2+1 and rp==rf+var/2
        exact[name]=dict(fair_risk=str(rf),two_sample_mean_squared_risk=str(rp),mean_feature=str(mean),feature_variance=str(var))
    import numpy as np
    from scipy.spatial.transform import Rotation
    import psutil
    # Smooth fixed-axis rotations: maximum pairwise angular difference <pi.
    dt=1/15;t=np.arange(60);A=.2*np.sin(2*math.pi*t/60)
    def feature(theta):
        velocity=np.diff(theta)/dt;jerk=np.diff(velocity,n=2)/dt**2
        return np.array([np.square(theta[:,None]-theta[None,:]).mean(),np.square(jerk).mean()])
    ga=feature(A);mix=(feature(np.zeros(60))+feature(math.sqrt(2)*A))/2
    assert 2*math.sqrt(2)*.2<math.pi and np.max(np.abs(mix-ga)/(1+ga))<1e-13
    synthetic=dict(exact_energy_distribution_risks=exact,
        physical_true_law='P: equal +/- smooth A; g(A)=g(-A)',
        physical_bad_law='Q: 1/2 static,1/4 sqrt(2)A,1/4 -sqrt(2)A',
        physical_features=['SO3 all-ordered-pair amplitude squared','interior angular jerk RMS squared'],
        physical_true_mean=ga.tolist(),physical_static_mixture_mean=mix.tolist(),
        physical_mean_max_scaled_difference=float(np.max(np.abs(mix-ga)/(1+ga))),
        static_probability_bad_law=.5,static_probability_true_law=0,
        static_energy_output_gradient_zero='Quadratic physical energies have zero first derivative at a fully static trajectory; both product factors retain this zero. Other loss/noise/second-order effects are not tested.')
    save('formula_and_counterexample_v1.json',synthetic)
    result=read(paths[0]);rows=result['rows'];lookup={(r['draw'],r['arm'],r['kind'],r['scope']):(j,r) for j,r in enumerate(rows)}
    label=read(inputs[-1]['path']);target=np.array(label['target'],dtype=np.float64)
    stats=label['statistics'];aa=(target[:,:141]*np.maximum(np.array(stats['aa_std']),.01)+np.array(stats['aa_mean'])).reshape(60,47,3)
    rotations=Rotation.from_rotvec(aa.reshape(-1,3)).as_matrix().reshape(60,47,3,3)
    relative=np.swapaxes(rotations[:-1],-1,-2)@rotations[1:]
    vel=Rotation.from_matrix(relative.reshape(-1,3,3)).as_rotvec().reshape(59,47,3)/dt
    gtjerk=np.diff(vel,n=2,axis=0)/dt**2
    ends=np.arange(3,60);interior=np.ones(57,dtype=bool)
    for seam in (30,40,50):interior &= ~((ends-3<seam)&(ends>=seam))
    masks={'interior_all':interior,'first30_interior':interior&(ends<30),'later30_interior':interior&(ends>=30)}
    assert [int(v.sum()) for v in masks.values()]==[48,27,21]
    arms={'left_arm':[25,26,27,28],'right_arm':[3,4,5,6]}
    comparisons=[]
    with np.load(paths[1],allow_pickle=False) as archive:
        for kind,scopes in [('amplitude_abs_error',['full']+['block'+str(k) for k in range(1,7)]),('own_jerk_RMS',list(masks))]:
            for arm,scope in itertools.product(arms,scopes):
                jr=[lookup[d,arm,kind,scope] for d in (1,2)]
                v=[r['prediction_amplitude'] if kind=='amplitude_abs_error' else r['value'] for j,r in jr]
                gt=jr[0][1]['GT_amplitude'] if kind=='amplitude_abs_error' else float(np.sqrt(np.square(gtjerk[masks[scope]][:,arms[arm]]).sum(-1).mean()))
                if kind=='amplitude_abs_error':assert gt==jr[1][1]['GT_amplitude']
                drawrows=[];objective_slope=0.
                for d,(j,r) in enumerate(jr):
                    grads=[archive[f'metric_gradient_{j:03}_{k}'] for k in (1,2)]
                    norm2=math.fsum(float(np.square(g).sum()) for g in grads)
                    gap=v[d]-gt;coefficient=2*v[d]*(v[1-d]**2-gt**2)
                    slope= -math.copysign(1,gap)*coefficient*norm2
                    objective_slope-=coefficient**2*norm2
                    tol=1e-8+1e-7*abs(gap)
                    drawrows.append(dict(draw=d+1,original_RMS=v[d],target_RMS=gt,signed_RMS_gap=gap,
                        squared_RMS_gradient_norm=norm2,product_gradient_coefficient=coefficient,
                        own_absolute_RMS_deviation_slope=slope,own_deviation_sign=sign(slope,tol)))
                score=(v[0]**2-gt**2)*(v[1]**2-gt**2)
                comparisons.append(dict(kind=kind,arm=arm,scope=scope,cross_product_value=score,
                    product_negative_output_gradient_objective_slope=objective_slope,draws=drawrows))
    assert len(comparisons)==20
    counts={kind:{s:sum(x['own_deviation_sign']==s for r in comparisons if r['kind']==kind for x in r['draws']) for s in ('increase','decrease','numerical_zero')} for kind in ('amplitude_abs_error','own_jerk_RMS')}
    assert all(r['product_negative_output_gradient_objective_slope']<0 for r in comparisons)
    for row in inputs:check(row)
    for p,h in old['article_sha256_preserved'].items():assert bind(ROOT/p)['sha256']==h
    gate=ROOT/'logs/c010_arm_eight_update_screen_20261025/actual_run/gate_result_inclusive_timing_v2.json'
    assert bind(gate)['sha256']==old['original_gate_sha256']
    rss=psutil.Process().memory_info().rss
    assert time.monotonic()-start<60 and rss<1<<30
    assert not any(n.split('.')[0] in ('torch','models','trainers','datasets') for n in sys.modules)
    report=dict(status='MOMENT_ESTIMATOR_VALID_NOT_STANDALONE_MOTION_REPAIR',
        conditional_mean_propriety_identity_verified=True,two_sample_plugin_variance_penalty_verified=True,
        physical_static_mixture_indistinguishable=True,static_first_order_startup_not_supplied=True,
        source_identity=result['source_identity'],pair_seed=result['pair_seed'],feature_coordinates=20,correlated_draw_metric_readouts=40,
        per_feature_contribution_own_deviation_counts=counts,rows=comparisons,
        no_joint_direction_or_weights_selected=True,no_full_quality_improvement_claim=True,
        original_inputs_articles_and_gate_unchanged=True,old_gate_status='REGRESSION_STOP',
        model_calls=0,new_autodiff_calls=0,new_model_VJPs=0,new_generated_motion=0,optimizer_updates=0,
        wall_seconds=time.monotonic()-start,RSS_bytes=rss,training_admission=False,queued_actions=[])
    save('saved_pair_moment_result_v1.json',report)
    assert sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<2<<20
    print(json.dumps({k:report[k] for k in ('status','feature_coordinates','per_feature_contribution_own_deviation_counts','wall_seconds','RSS_bytes')},indent=2))

if __name__=='__main__':main()
