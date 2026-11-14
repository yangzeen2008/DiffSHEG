"""Fixed necessary-condition audit of low-mode-only ES repulsion.

Pure standard-library synthetic physical rotations, exact finite-law sums.
No real motion, frequency scan, AD, models, training or loss implementation.
"""
from pathlib import Path
import hashlib
import json
import math
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_selective_repulsion_score_20261025'
T,J,A=60,8,.2


def binding(path):
    path=Path(path);raw=path.read_bytes()
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)


def matrix(angle):
    c,s=math.cos(angle),math.sin(angle)
    return (c,-s,0.,s,c,0.,0.,0.,1.)


def main():
    start=time.monotonic();OUT.mkdir(exist_ok=False)
    dedup_files=[
        '2026-09-25-v5-window-frequency-identifiability.md',
        '2026-09-25-v5-seed-frequency-separability.md',
        '2026-09-25-v5-seam-free-highband-noise.md',
        '2026-09-25-v5-fixed-lowband-weight-feasibility.md',
        '2026-09-25-v5-legacy-time-weight-lowband-gate.md',
        '2026-10-14-physical-activity-projection-and-parameter-boundary.md',
        '2026-10-24-c010-automatic-self-motion-report.md',
        '2026-10-25-c010-conditional-distributional-objective.md',
        '2026-10-25-c010-real-pair-endpoint-direction-conflicts.md']
    plan=dict(status='FROZEN_SELECTIVE_REPULSION_NECESSARY_CONDITION',
        input_bindings=[binding(Path(__file__))]+[binding(ROOT/'paper-workbench/records'/name) for name in dedup_files],
        primary_reference=dict(url='https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf',
            location='Section4.3 equation22 and Section5.1 theorem4; reverse sign for minimization'),
        candidate='Full-trajectory attraction, only DC+first harmonic repulsion',
        synthetic_geometry=dict(frames=T,joints=J,angle_radians=A,
            first_joint='l*0.2*sin(2*pi*t/60)',second_joint='h*0.2*(-1)^t',
            remaining_six_joints='identity',embedding='vec(physical rotations)/sqrt(2*T*J)',
            projection='orthonormal temporal DC,sin1,cos1 on every rotation-matrix entry; no cutoff search'),
        true_law='four independent l,h in{-1,+1}, each probability1/4',
        collapsed_alternative='l in{-1,+1}, h=0, each1/2',
        reordered_alternative='same l,h law, second-joint signs repeat+,+,-,- rather than+,-',
        scores=dict(full='E d_full(X,Y)-0.5 E d_full(X,Xprime)',
                    asymmetric='E d_full(X,Y)-0.5 E d_low(X,Xprime)',
                    projected='E d_low(X,Y)-0.5 E d_low(X,Xprime)'),
        expectations='Enumerate independent model X,Xprime and independent target Y; no antithetic pairing',
        checks=['Physical-rotation counterexample: asymmetric score favors a law missing true high-mode randomness',
                'Symmetric projected score cannot identify different temporal laws with identical projected features',
                'Closed-form distance decomposition independently matches enumeration',
                'All projection bases orthonormal and projection idempotent on fixed vectors'],
        invertible_filter_boundary='F_e=P+e*(I-P), e>0: injective but high-mode repulsion remains; e=0 loses full-law identification. Algebra only; no e chosen/tested.',
        numerical_atol=1e-12,seconds=30,real_motion_reads=0,model_calls=0,AD_calls=0,optimizer_updates=0,
        no_new_metric_or_training_recipe=True,no_quality_gate_changes=True)
    save('frozen_plan_v1.json',plan)
    basis=[tuple(1/math.sqrt(T) for _ in range(T)),
           tuple(math.sqrt(2/T)*math.sin(2*math.pi*t/T) for t in range(T)),
           tuple(math.sqrt(2/T)*math.cos(2*math.pi*t/T) for t in range(T))]
    ortho_error=max(abs(math.fsum(a*b for a,b in zip(v,w))-float(i==j))
                    for i,v in enumerate(basis) for j,w in enumerate(basis))
    assert ortho_error<1e-12
    def trajectory(l,h,pattern):
        return tuple(tuple(value/math.sqrt(2*T*J)
            for joint in range(J)
            for value in matrix(l*A*math.sin(2*math.pi*t/T) if joint==0 else
                                h*A*((-1)**t if pattern=='alternating' else (-1)**(t//2)) if joint==1 else 0.))
            for t in range(T))
    def project(rows):
        return tuple(math.fsum(v[t]*rows[t][k] for t in range(T))
                     for v in basis for k in range(9*J))
    def name(l,h,pattern='alternating'):return f'{l}:{h}:{pattern}'
    full={name(l,h,pattern):trajectory(l,h,pattern) for l in (-1,1) for h in (-1,1) for pattern in ('alternating','reordered')}
    full.update({name(l,0):trajectory(l,0,'alternating') for l in (-1,1)})
    low={key:project(rows) for key,rows in full.items()}
    flatten={key:tuple(v for row in rows for v in row) for key,rows in full.items()}
    distances={kind:{(a,b):math.dist(x,y) for a,x in vectors.items() for b,y in vectors.items()}
               for kind,vectors in (('full',flatten),('low',low))}
    truth={name(l,h):.25 for l in (-1,1) for h in (-1,1)}
    collapsed={name(l,0):.5 for l in (-1,1)}
    reordered={name(l,h,'reordered'):.25 for l in (-1,1) for h in (-1,1)}
    laws={'true_physical_law':truth,'missing_high_mode_law':collapsed,'different_high_order_law':reordered}
    def expected(law,attraction_kind,repulsion_kind):
        d=distances[attraction_kind];rep=distances[repulsion_kind]
        return math.fsum(px*pu*py*(.5*(d[x,y]+d[u,y])-.5*rep[x,u])
            for x,px in law.items() for u,pu in law.items() for y,py in truth.items())
    scores={key:dict(full=expected(law,'full','full'),asymmetric=expected(law,'full','low'),
                     projected=expected(law,'low','low')) for key,law in laws.items()}
    assert scores['missing_high_mode_law']['asymmetric'] < scores['true_physical_law']['asymmetric']-1e-8
    assert scores['true_physical_law']['full'] < scores['missing_high_mode_law']['full']
    assert scores['true_physical_law']['full'] < scores['different_high_order_law']['full']
    assert abs(scores['true_physical_law']['projected']-scores['different_high_order_law']['projected'])<1e-12
    a=name(1,1);b=name(-1,1);c=name(1,-1);z=name(1,0)
    dl=distances['full'][a,b];dh=distances['full'][a,c];d0=distances['full'][a,z];lp=distances['low'][a,b]
    analytical_true=(dl+dh+math.hypot(dl,dh)-lp)/4
    analytical_collapsed=(d0+math.hypot(dl,d0))/2-lp/4
    closed_form_error=max(abs(analytical_true-scores['true_physical_law']['asymmetric']),
                          abs(analytical_collapsed-scores['missing_high_mode_law']['asymmetric']))
    assert closed_form_error<1e-12
    projected_law_difference=max(abs(v-w) for l in (-1,1) for h in (-1,1)
        for v,w in zip(low[name(l,h)],low[name(l,h,'reordered')]))
    assert projected_law_difference<1e-12
    full_path_difference=distances['full'][name(1,1),name(1,1,'reordered')]
    assert full_path_difference>0
    # A coefficient projection followed by reconstruction/reprojection is the
    # same P; no physical trajectory is filtered or proposed for model output.
    sample=full[a]
    reconstructed=tuple(tuple(math.fsum(basis[i][t]*low[a][i*J*9+k] for i in range(3))
                              for k in range(J*9)) for t in range(T))
    idempotent_error=max(abs(x-y) for x,y in zip(project(reconstructed),low[a]))
    assert idempotent_error<1e-12
    assert time.monotonic()-start<30
    assert not any(n.split('.')[0] in ('numpy','scipy','torch','models','trainers','datasets') for n in sys.modules)
    for item in plan['input_bindings']:assert binding(item['path'])==item
    result=dict(status='REJECT_ASYMMETRIC_LOW_MODE_REPULSION_AND_FULL_LAW_CLAIM_BEFORE_MODEL_TEST',
        synthetic_expected_scores=scores,
        asymmetric_truth_minus_missing_high_risk=scores['true_physical_law']['asymmetric']-scores['missing_high_mode_law']['asymmetric'],
        closed_form=dict(low_mode_distance=dl,high_mode_distance=dh,high_zero_to_true_distance=d0,
            projected_low_distance=lp,true_asymmetric_risk=analytical_true,collapsed_asymmetric_risk=analytical_collapsed,
            maximum_enumeration_difference=closed_form_error),
        projection_basis_orthogonality_error=ortho_error,projection_idempotence_error=idempotent_error,
        different_temporal_laws_projected_max_difference=projected_law_difference,
        example_full_temporal_path_distance=full_path_difference,
        asymmetric_score_not_proper_on_this_physical_support=True,
        symmetric_projected_score_only_identifies_projected_feature_law=True,
        invertible_filter_formula='For e>0, (P+e^-1 H)(P+e H)=I, H=I-P. On a pure high residual ru, d_e(ru,-ru)=2e*r*||u||, so repulsion still rewards its scale.',
        new_epsilon_selected=False,new_real_motion_reads=0,new_model_calls=0,new_model_VJPs=0,
        new_AD_calls=0,optimizer_updates=0,new_quality_scores=0,new_training_recipe_selected=False,
        real_quality_improvement_proven=False,old_quality_gates_preserved=True,queued_actions=[],
        wall_seconds=time.monotonic()-start)
    save('necessary_condition_result_v1.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
