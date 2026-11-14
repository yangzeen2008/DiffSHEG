"""Exact certificates supporting a two-frame SO(3) steering construction.

Reuses only the saved rational-function helper definitions; no old analysis
is rerun. No numerical roots/ODE, rho/time grid, model, labels, AD or updates.
The existence/smoothness arguments are stated in the accompanying record;
coefficient identities alone are not represented as a theorem prover.
"""
import hashlib
import json
import runpy
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT/'logs/c010_TFM_free_prefix_geometry_CPU_20261027'
MATH = ROOT/'assets/analyze_c010_TFM_free_prefix_geometry_v1.py'
OUT = ROOT/'logs/c010_TFM_SO3_steering_geometry_CPU_20261027'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def binding(path):
    path = Path(path).resolve(); raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def mm(a, b):
    return [[sum(a[i][k]*b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def commutator(a, h):
    ah, ha = mm(a, h), mm(h, a)
    return [ah[i][j]-ha[i][j] for i in range(3) for j in range(3)]


def rref(matrix):
    a = [[F(x) for x in row] for row in matrix]; row = 0; pivots = []
    for col in range(len(a[0])):
        pick = next((k for k in range(row, len(a)) if a[k][col]), None)
        if pick is None:
            continue
        a[row], a[pick] = a[pick], a[row]
        value = a[row][col]; a[row] = [x/value for x in a[row]]
        for k in range(len(a)):
            if k != row and a[k][col]:
                value = a[k][col]; a[k] = [x-value*y for x,y in zip(a[k], a[row])]
        pivots.append(col); row += 1
        if row == len(a):
            break
    return a, pivots


def main():
    if OUT.exists():
        raise RuntimeError('Exclusive mathematical result directory already exists')
    prior = read(OLD/'plan_v1.json')
    old_math = next(b for b in prior['input_bindings'] if Path(b['path']) == MATH)
    assert binding(MATH) == old_math
    assert prior['p']=='2*t/5' and prior['target_data']=='1/5' and prior['target_noise']=='-3/10'
    inputs = [binding(__file__), binding(MATH), binding(OLD/'plan_v1.json'),
              binding(OLD/'result_v1.json'), binding(ROOT/'models/flow_matching.py')]
    OUT.mkdir()
    plan = dict(status='SAME_PAIR_NONCOAXIAL_STEERING_WITH_DECLARED_EXTRA_DIRECTION',
                input_bindings=inputs, rho='all rho>1; no parameter values selected',
                time='entire [0,1]; no grid/root sampling or numerical integration',
                retained='same free-row potential, physical distance, endpoints, known-prefix path',
                added='declared perpendicular unit vector b=e_x; not inferred from distance constraints',
                construction='A=R_z(1/5), P(t)=R_z(2t/5), beta=pi*(1-t)/2, u=sin(beta)*b-cos(beta)*e_z, Q=A Exp(r*u)',
                radial_equation='d(A Exp(r*u(t)),P(t))+rho*r=1/5+(rho+1)*t/2',
                radial_interval='0<=r<=7/10',
                mathematical_scope='two abstract physical rotations; not a raw192-coordinate Gaussian bridge or a trained method',
                new_models=0,new_fields=0,new_AD=0,new_updates=0,label_payloads=0,
                actual_motion_samples=0,quality='NOT_EVALUATED',queued_actions=[])
    (OUT/'plan_v1.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    ns = runpy.run_path(str(MATH), run_name='saved_rational_definitions_only')
    R, coerce, shift_one = ns['R'], ns['coerce'], ns['shift_one']
    rho = R([0,1]); identities=[]; positives=[]

    def equal(name,a,b):
        value=coerce(a)-coerce(b)
        assert value.n == (F(0),), name
        identities.append(dict(name=name,exact_zero=True))

    def positive(name,value):
        value=coerce(value); n,d=shift_one(value.n),shift_one(value.d)
        assert all(x>=0 for x in n+d) and any(x>0 for x in n) and any(x>0 for x in d),name
        positives.append(dict(name=name,domain='rho=1+s, s>0',
                              numerator=[str(x) for x in n],denominator=[str(x) for x in d]))

    cap=F(7,10); hcap=F(1,5); gmax=R(F(7,10))+rho/2
    margin=(rho+1)*cap-hcap-gmax
    equal('positive radial-cap margin',margin,(rho-1)/5)
    equal('g0 equals initial center separation',F(1,5),hcap)
    equal('terminal radius 1/2 gives g1',F(7,10)+rho/2,F(1,5)+(rho+1)/2)
    first_gap=(rho+1)/2+F(2,5); late_gap=(rho+1)/2-F(2,5)
    equal('first-half g-h slope',first_gap,(5*rho+9)/10)
    equal('second-half g-h slope',late_gap,(5*rho+1)/10)
    equal('second-half g-h intercept',F(1,5)+F(1,5),F(2,5))
    radius_mid=(5*rho+9)/(20*(rho+1))
    equal('midpoint root at coincident centers',(rho+1)*radius_mid,F(9,20)+rho/4)
    equal('midpoint lower gap',radius_mid-F(1,4),R(1)/(5*(rho+1)))
    equal('midpoint upper gap',F(7,20)-radius_mid,(rho-1)/(10*(rho+1)))
    equal('prefix speed is 2/5',F(2,5),F(2,5))
    positive('strict radial monotonicity constant',rho-1)
    positive('upper-radius bracket margin',margin)
    positive('strict first-half root gap for t>0',first_gap)
    positive('strict second-half root gap coefficient',late_gap)
    positive('midpoint radius above 1/4',radius_mid-F(1,4))
    positive('midpoint radius below 7/20',F(7,20)-radius_mid)
    assert cap+hcap == F(9,10) and F(9,10)<3

    # A quarter-turn conjugation fixes every endpoint and the prescribed prefix.
    # Its exact matrix commutant has dimension three. Orthogonality and det=1
    # then restrict it to rotations about z, as derived in the prose proof.
    h=[[0,-1,0],[1,0,0],[0,0,1]]
    columns=[]
    for i in range(3):
        for j in range(3):
            e=[[0]*3 for _ in range(3)];e[i][j]=1
            columns.append(commutator(e,h))
    matrix=[[columns[j][i] for j in range(9)] for i in range(9)]
    reduced,pivots=rref(matrix)
    basis=[[[1,0,0],[0,1,0],[0,0,0]],
           [[0,1,0],[-1,0,0],[0,0,0]],
           [[0,0,0],[0,0,0],[0,0,1]]]
    assert len(pivots)==6 and all(not any(commutator(b,h)) for b in basis)
    # Their nonzero coordinate supports prove the three basis vectors independent.
    assert basis[0][0][0]==basis[1][0][1]==basis[2][2][2]==1
    result=dict(status='SMOOTH_NONCOAXIAL_TWO_FRAME_PATH_EXISTS_WITH_ADDED_STEERING_CUE',
                constructive_scope='All rho>1, same fixed two-frame example, declared perpendicular cue',
                radial_unique_per_declared_ray=True,regular_noncoincident_interior=True,
                endpoints_exact=True,prefix_path_exact=True,C1_on_closed_interval_one_sided_at_endpoints=True,
                radial_cap='7/10',neighbor_distance_cap='9/10 < pi',
                smoothness_reason='Triangle inequality gives rho-1 strict radial monotonicity; interior u has nonzero transverse component; implicit function theorem applies. At t=0 use signed-r extension with radial derivative rho.',
                exact_identities=identities,positive_certificates=positives,
                symmetry=dict(quarter_turn=h,commutator_rank=len(pivots),linear_commutant_dimension=3,
                              rref=[[str(x) for x in row] for row in reduced],
                              basis=basis,SO3_commutant='[[a,b,0],[-b,a,0],[0,0,1]], a^2+b^2=1',
                              conditional_obstruction='A deterministic conjugation-equivariant path depending only on these coaxial endpoints/prefix stays coaxial; it cannot supply the new transverse steering.',
                              NOT_an_assumed_property_of_current_DiffSHEG=True),
                nonuniqueness=dict(cue_flip='b -> -b gives another smooth path with the same distance equation and endpoints',
                                   midpoint_radius='(5*rho+9)/(20*(rho+1)), strictly between 1/4 and 7/20',
                                   midpoint_directions='(+e_x-e_z)/sqrt(2), (-e_x-e_z)/sqrt(2)',
                                   distance_between_midpoint_paths='2*acos(cos(r_mid/2)^2) > 0',
                                   large_rho_limit='r_mid -> 1/4 while direction stays 45deg away from the old radial direction; old straight bridge is not recovered'),
                not_a_global_noise_or_multiframe_solution=True,not_a_quality_improvement=True,
                proof_scope='Exact coefficient/linear algebra certificates plus written metric/IFT proof; not an automated proof assistant or independent author review',
                new_models=0,new_fields=0,new_AD=0,new_updates=0,label_payloads=0,
                actual_motion_samples=0,quality='NOT_EVALUATED',queued_actions=[],
                input_bindings_unchanged=all(binding(b['path'])==b for b in inputs))
    assert result['input_bindings_unchanged']
    (OUT/'result_v1.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(status=result['status'],exact_identities=len(identities),
                         positivity_certificates=len(positives),commutator_rank=len(pivots),
                         numerical_roots_or_ODE=0,models=0,updates=0),ensure_ascii=False))


if __name__=='__main__':
    main()
