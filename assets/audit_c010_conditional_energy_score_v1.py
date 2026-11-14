"""Fixed population examples for an endpoint distributional objective design.

Pure standard-library synthetic rotations. No models, real data, AD, optimization,
new scoring gate, teacher selection or replacement of prior quality results.
Energy score here means a proper probabilistic score, not motion energy matching.
"""
from pathlib import Path
import hashlib
import json
import math
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_conditional_energy_score_20261025'
T,J,AMPLITUDE,DT=60,8,.2,1/15


def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)


def matrix(angle,axis):
    c,s=math.cos(angle),math.sin(angle)
    if axis==0:
        return (1.,0.,0.,0.,c,-s,0.,s,c)
    if axis==1:
        return (c,0.,s,0.,1.,0.,-s,0.,c)
    return (c,-s,0.,s,c,0.,0.,0.,1.)


def embedding(angles):
    denominator=math.sqrt(2*T*J)
    return tuple(v/denominator for angle in angles for joint in range(J)
                 for v in matrix(angle,joint%3))


def difference(values):
    return tuple((b-a)/DT for a,b in zip(values,values[1:]))


def main():
    began=time.monotonic()
    if OUT.exists():
        raise ValueError('Exclusive conditional-score math audit directory required')
    OUT.mkdir()
    sources=[dict(title='Strictly Proper Scoring Rules, Prediction, and Estimation',
        authors='Tilmann Gneiting; Adrian E. Raftery',year=2007,
        url='https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf',
        locator='Section4.3, equations22-23; reward sign reversed for minimization'),
        dict(title='A Spectral Energy Distance for Parallel Speech Synthesis',
        authors='Alexey A. Gritsenko; Tim Salimans; Rianne van den Berg; Jasper Snoek; Nal Kalchbrenner',year=2020,
        url='https://papers.nips.cc/paper_files/paper/2020/file/9873eaad153c6c960616c89e54fe155a-Paper.pdf',
        locator='Sections3-4, equations7-8; independent samples under the same condition'),
        dict(title='ESP: Energy-Score Policy for One-Step Multimodal Action Generation',
        authors='Lilika Makabe; Heecheol Kim; Yasuyuki Matsushita',year=2026,
        url='https://arxiv.org/abs/2610.07696',locator='Abstract; preprint v1 submitted2026-10-06, not a DiffSHEG result')]
    plan=dict(status='FROZEN_SYNTHETIC_CONDITIONAL_SCORE_DESIGN',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),primary_sources=sources,
        frozen_inputs=dict(frames=T,arm_joints=J,angle_amplitude_radians=AMPLITUDE,dt_seconds=DT,
            A='a*sin(2*pi*t/(T-1))',B='negativeA',C='(-1)^t timesA',D='negativeC',S='allzero',
            true_law=dict(A=.5,B=.5),wrong_temporal_law=dict(A=.25,B=.25,C=.25,D=.25)),
        embedding='Ordered physical rotation matrices flattened and divided by sqrt(2*T*J); injective physical trajectory representation',
        candidate_loss='0.5*(norm(phi(x1)-phi(y))+norm(phi(x2)-phi(y)))-0.5*norm(phi(x1)-phi(x2))',
        diagnostics=['Correct law vs collapsed static vs wrong joint temporal law',
            'Squared-distance variant loses temporal-distribution identification',
            'Two independent draws vs forced opposite-phase pairs',
            'Old per-realization pose/velocity/acceleration/jerk squared matching prefers collapse in this ambiguous-condition toy'],
        numerical_atol=1e-12,budget_seconds=15,no_real_motions=True,no_models=True,
        no_gradients=True,no_parameter_updates=True,no_original_gate_changes=True,
        population_toy_only=True,no_novelty_or_real_quality_claim=True)
    save('objective_plan_v1.json',plan)
    angles={'A':tuple(AMPLITUDE*math.sin(2*math.pi*t/(T-1)) for t in range(T))}
    angles.update(B=tuple(-x for x in angles['A']),
                  C=tuple((-1)**t*x for t,x in enumerate(angles['A'])),S=(0.,)*T)
    angles['D']=tuple(-x for x in angles['C'])
    vectors={name:embedding(value) for name,value in angles.items()}
    dist={(a,b):math.dist(x,y) for a,x in vectors.items() for b,y in vectors.items()}
    true={'A':.5,'B':.5}
    laws={'correct_distribution':true,'collapsed_static':{'S':1.},
          'wrong_temporal_distribution':{'A':.25,'B':.25,'C':.25,'D':.25},
          'one_fixed_valid_mode':{'A':1.}}

    def estimator(x1,x2,y,beta):
        return .5*(dist[x1,y]**beta+dist[x2,y]**beta)-.5*dist[x1,x2]**beta

    def expected(law,beta):
        return math.fsum(px*pu*py*estimator(x,u,y,beta)
            for x,px in law.items() for u,pu in law.items() for y,py in true.items())

    scores={name:dict(energy_score_beta1=expected(law,1),squared_variant_beta2=expected(law,2))
            for name,law in laws.items()}
    assert scores['correct_distribution']['energy_score_beta1'] < scores['collapsed_static']['energy_score_beta1']
    assert scores['correct_distribution']['energy_score_beta1'] < scores['wrong_temporal_distribution']['energy_score_beta1']
    assert scores['correct_distribution']['energy_score_beta1'] < scores['one_fixed_valid_mode']['energy_score_beta1']
    mean=lambda law:tuple(math.fsum(p*vectors[n][i] for n,p in law.items()) for i in range(len(vectors['A'])))
    mean_diff=max(abs(a-b) for a,b in zip(mean(true),mean(laws['wrong_temporal_distribution'])))
    squared_difference=abs(scores['correct_distribution']['squared_variant_beta2']-
                           scores['wrong_temporal_distribution']['squared_variant_beta2'])
    assert mean_diff<1e-12 and squared_difference<1e-12
    D=dist['A','B']
    assert abs(scores['correct_distribution']['energy_score_beta1']-.25*D)<1e-12
    forced_opposites=math.fsum(.5*py*estimator(x,u,y,1) for x,u in (('A','B'),('B','A')) for y,py in true.items())
    assert abs(forced_opposites)<1e-12 and forced_opposites<scores['correct_distribution']['energy_score_beta1']
    matching=[]
    derivatives={name:[list(value)] for name,value in angles.items()}
    for name in angles:
        for _ in range(3):
            derivatives[name].append(difference(derivatives[name][-1]))
    for order in range(4):
        def matching_risk(law):
            return math.fsum(px*py*math.fsum((a-b)**2 for a,b in zip(derivatives[x][order],derivatives[y][order]))/
                len(derivatives[x][order]) for x,px in law.items() for y,py in true.items())
        good=matching_risk(true)
        static=matching_risk({'S':1.})
        assert good>0 and abs(good/static-2)<1e-12
        matching.append(dict(order=order,correct_distribution_squared_matching_risk=good,
            collapsed_static_squared_matching_risk=static,correct_over_static=good/static,
            scope='SO3 angles/preceding-body differences on fixed axes, no principal wrap'))
    own_jerk={name:math.sqrt(math.fsum(p*math.fsum(v*v for v in derivatives[x][3])/len(derivatives[x][3])
        for x,p in law.items())) for name,law in laws.items()}
    assert own_jerk['wrong_temporal_distribution']>own_jerk['correct_distribution']
    if time.monotonic()-began>15:
        raise TimeoutError('Fixed scalar score examples expired')
    if any(n.split('.')[0] in ('torch','numpy','scipy','models','trainers') for n in sys.modules):
        raise ValueError('Standard-library-only synthetic proof boundary violated')
    result=dict(status='CONDITIONAL_ENERGY_SCORE_DESIGN_WORTH_RETAINING_NOT_TRAINING_READY',
        synthetic_expected_scores=scores,old_squared_matching_population_toy=matching,
        own_jerk_RMS_radians_per_second3=own_jerk,
        equal_embedding_means_max_difference=mean_diff,beta2_score_difference=squared_difference,
        true_distribution_iid_pair_expected_score=scores['correct_distribution']['energy_score_beta1'],
        forced_opposite_pair_estimator=forced_opposites,
        estimator_requires_conditional_iid_draws=True,
        is_physical_activity_energy_loss=False,
        current_FM_jitter_cause_proven=False,finite_optimization_or_quality_proven=False,
        nonzero_startup_gradient_guaranteed=False,
        original_quality_gate_preserved=True,old_eight_update_status='REGRESSION_STOP',
        illustrative_call_accounting=dict(original_single_sample_screen_calls=64000,
            same8update_two_sample_training=8*4800,same0_4_8_monitors=3*4*3200,
            same16_quality_outputs=16*1600,total=8*4800+3*4*3200+16*1600,
            exceeds_old64000_cap=True,new_budget_not_authorized=True),
        model_calls=0,real_motion_reads=0,optimizer_updates=0,new_model_motions=0,
        new_actual_quality_scores=0,only_synthetic_objective_values=True,
        no_rollout_or_training_implementation=True,queued_actions=[],wall_seconds=time.monotonic()-began)
    save('objective_result_v1.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
