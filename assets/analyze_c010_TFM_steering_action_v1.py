"""Exact flow-action certificates for the already fixed steering family.

No root/ODE/action integration, time/parameter scan, model, AD or labels.
Sparse polynomial algebra checks the quaternion speed decomposition; exact
rationals check the conservative midpoint detour bound. Written geometric
inequalities remain explicit assumptions/arguments, not automated proofs.
"""
import hashlib
import json
from fractions import Fraction as F
from math import comb
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'logs/c010_TFM_SO3_steering_geometry_CPU_20261027'
OUT=ROOT/'logs/c010_TFM_steering_action_CPU_20261027'
NVAR=6  # sin(r/2), cos(r/2), r_dot, beta_dot, phi_dot, sin(beta)


def read(p):return json.loads(Path(p).read_text(encoding='utf8'))


def binding(p):
    p=Path(p).resolve();raw=p.read_bytes()
    return dict(path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def constant(c):return {(0,)*NVAR:F(c)} if c else {}


def variable(i):
    e=[0]*NVAR;e[i]=1
    return {tuple(e):F(1)}


def add(*args):
    p={}
    for arg in args:
        for k,v in arg.items():p[k]=p.get(k,F(0))+v
    return {k:v for k,v in p.items() if v}


def mul(a,b):
    p={}
    for x,v in a.items():
        for y,w in b.items():
            k=tuple(i+j for i,j in zip(x,y));p[k]=p.get(k,F(0))+v*w
    return {k:v for k,v in p.items() if v}


def scale(a,c):return {k:v*F(c) for k,v in a.items() if v*F(c)}


def reduce_cos_square(p):
    # Exact quotient relation cos(r/2)^2 = 1-sin(r/2)^2.
    answer={}
    for exponents,v in p.items():
        power=exponents[1]//2
        for j in range(power+1):
            k=list(exponents);k[1]%=2;k[0]+=2*j;k=tuple(k)
            answer[k]=answer.get(k,F(0))+v*comb(power,j)*(-1)**j
    return {k:v for k,v in answer.items() if v}


def serialize_poly(p):
    return [dict(exponents=list(k),coefficient=str(v)) for k,v in sorted(p.items())]


def main():
    if OUT.exists():raise RuntimeError('Exclusive fixed-family action result directory exists')
    prior=read(OLD/'result_v1.json');old_plan=read(OLD/'plan_v1.json')
    assert prior['status']=='SMOOTH_NONCOAXIAL_TWO_FRAME_PATH_EXISTS_WITH_ADDED_STEERING_CUE'
    assert old_plan['construction']=='A=R_z(1/5), P(t)=R_z(2t/5), beta=pi*(1-t)/2, u=sin(beta)*b-cos(beta)*e_z, Q=A Exp(r*u)'
    inputs=[binding(__file__),binding(OLD/'plan_v1.json'),binding(OLD/'result_v1.json'),
            binding(ROOT/'models/flow_matching.py')]
    OUT.mkdir()
    plan=dict(status='FIXED_BETA_AZIMUTH_SELECTION_AND_FLOW_ACTION_COST',input_bindings=inputs,
              retained='same pair, same potential, all rho>1, beta=pi*(1-t)/2; radial proof reused',
              analyzed_family='u=sin(beta)*(cos(phi)*e_x+sin(phi)*e_y)-cos(beta)*e_z, phi C1',
              objective='E_free=integral_0^1 ||omega_flow(t)||^2 dt; known prefix excluded identically in both groups',
              scope='kinetic action in flow time, not animation jerk, naturalness, training time or NFE',
              no_angle_or_schedule_search=True,no_rho_selection=True,no_actual_integration=True,
              kinematic_source='https://arxiv.org/html/1711.02508v1, section4.5 equations201/203/209',
              quality='NOT_EVALUATED',queued_actions=[])
    (OUT/'plan_v1.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    s,c,dr,db,dp,sb=[variable(i) for i in range(NVAR)]
    # In the orthonormal frame (scalar, u, e_beta, e_phi), the derivative of
    # (cos(r/2), sin(r/2)*u) has these four components. Left multiplication
    # by the constant endpoint quaternion A preserves its Euclidean norm.
    components=[scale(mul(s,dr),F(-1,2)),scale(mul(c,dr),F(1,2)),mul(s,db),mul(mul(s,sb),dp)]
    raw_speed=scale(add(*(mul(x,x) for x in components)),4)
    speed=reduce_cos_square(raw_speed)
    radial=mul(dr,dr);polar=scale(mul(mul(s,s),mul(db,db)),4)
    twist=scale(mul(mul(mul(s,s),mul(sb,sb)),mul(dp,dp)),4)
    expected=add(radial,polar,twist)
    assert add(speed,scale(expected,-1))=={}
    residual=add(speed,scale(add(radial,polar),-1))
    assert residual==twist and all(v>0 for v in residual.values())

    # Written proof: d(M,Z)^2 >= 2*sin(1/4)^2, r_mid>1/4;
    # split-time Cauchy-Schwarz gives E >= 2*(r_mid^2+d(M,Z)^2).
    x=F(1,4);sin_lower=x-x**3/F(6)
    delta_squared_lower=2*sin_lower**2
    action_lower=2*(x*x+delta_squared_lower)
    baseline=F(1,2)**2
    ratio=action_lower/baseline;extra_percent=100*(ratio-1)
    assert sin_lower==F(95,384)
    assert action_lower==F(13633,36864) and action_lower>baseline
    assert extra_percent>F(479,10) # conservative display 47.9%, not a quality threshold
    known_action=F(2,5)**2
    pair_base=baseline+known_action;pair_lower=action_lower+known_action
    result=dict(status='MINIMUM_ACTION_AZIMUTH_UNIDENTIFIED_WITH_FIXED_STEERING_DETOUR_BOUND',
                speed_identity='||omega_flow||^2=r_dot^2+4*sin(r/2)^2*(beta_dot^2+sin(beta)^2*phi_dot^2)',
                variable_order=['sin(r/2)','cos(r/2)','r_dot','beta_dot','phi_dot','sin(beta)'],
                exact_speed_polynomial=serialize_poly(speed),exact_twist_residual=serialize_poly(residual),
                twist_nonnegative=True,constant_azimuths_all_minimize_fixed_beta_family=True,
                radial_solution_independent_of_azimuth_by_conjugation=True,
                unique_azimuth_selected=False,
                equality_scope='Within the fixed beta/radial family, C1 phi has zero excess iff constant on the interior; no global beta optimization claim',
                free_frame_lower_bound=dict(sin_quarter_lower=str(sin_lower),midpoint_to_noise_distance_squared_lower=str(delta_squared_lower),
                                           E_lower=str(action_lower),E_lower_decimal=float(action_lower),
                                           straight_bridge_E=str(baseline),ratio_lower=str(ratio),
                                           extra_percent_lower=str(extra_percent),extra_percent_lower_decimal=float(extra_percent)),
                known_prefix_accounting=dict(known_E=str(known_action),pair_baseline=str(pair_base),pair_lower=str(pair_lower),
                                            pair_extra_percent_lower=str(100*(pair_lower/pair_base-1))),
                applies_to='Only previously fixed beta=pi*(1-t)/2 steering family, all rho>1 and C1 azimuths',
                not_a_bound_on_all_possible_SO3_paths=True,
                not_training_cost_NFE_or_animation_quality=True,
                lower_bound_not_a_computed_action_integral=True,
                decision='Do not select an azimuth by invariant smoothness cost or prioritize this fixed detour family for model quality without new conditional evidence; no schedule/angle search or interface work queued.',
                proof_kind='exact polynomial/rational certificates plus written metric inequalities; not an independent author review or formal theorem prover',
                numerical_roots=0,numerical_ODE=0,numerical_action_integrals=0,
                new_models=0,new_fields=0,new_AD=0,new_updates=0,label_payloads=0,actual_motion_samples=0,
                quality='NOT_EVALUATED',queued_actions=[],
                input_bindings_unchanged=all(binding(b['path'])==b for b in inputs))
    assert result['input_bindings_unchanged']
    (OUT/'result_v1.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(status=result['status'],free_E_lower=str(action_lower),free_E_baseline=str(baseline),
                         free_extra_percent_lower=float(extra_percent),azimuth_selected=False,
                         model_calls=0,updates=0,quality='NOT_EVALUATED'),ensure_ascii=False))


if __name__=='__main__':main()
