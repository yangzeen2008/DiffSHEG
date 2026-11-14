"""Exact two-frame metric counterexample to an explicitly defined TFM lift.

Standard-library algebra only. No external code execution, Torch, model,
motion/label payload, numerical path generation, parameter or rho search.
The lift itself is a proposal for analysis, not a claim about official TFM
supporting the local fixed-prefix contract.
"""
import hashlib
import json
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs/c010_TFM_prefix_geometry_CPU_20261027'


def binding(path):
    path = Path(path).resolve()
    data = path.read_bytes()
    return dict(path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def main():
    if OUT.exists():
        raise RuntimeError('Exclusive mathematical result directory already exists')
    OUT.mkdir()
    inputs = [binding(__file__), binding(ROOT / 'models/flow_matching.py')]
    plan = dict(
        status='FIXED_TWO_FRAME_METRIC_CONSTRAINT_EXAMPLE', input_bindings=inputs,
        proposed_lift='F_i(q)=d(q0,q1)+rho*d(q_i,data_i); F(q(t))=(1-t)F(data)+t*F(noise)',
        metric='SO(3) principal geodesic angle; all endpoints on one fixed axis, angle span < pi',
        data_angles=['0', '1/5'], noise_angles=['2/5', '-3/10'], t='1/2',
        known_frame=0, fixed_known_path='q0(t)=(1-t)*data0+t*noise0 in this same-axis example',
        rho='symbolic, every positive real; no selected value or sweep',
        interpretation='Only the all-frame distance-potential lift plus the prescribed known-frame path',
        not_official_TFM_execution=True, new_models=0, new_fields=0,
        new_AD=0, new_updates=0, label_payloads=0, actual_motion_samples=0,
        quality='NOT_EVALUATED', queued_actions=[])
    (OUT / 'plan_v1.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    # For rotations about the same axis, differences < pi give exact metric
    # distances. Since pi > 3, a total range of 7/10 is safely within that domain.
    data = (F(0), F(1, 5)); noise = (F(2, 5), F(-3, 10)); t = F(1, 2)
    span = max(data+noise)-min(data+noise)
    assert span == F(7, 10) and span < 3
    distance_data = abs(data[0]-data[1]); distance_noise = abs(noise[0]-noise[1])
    neighbor_mix = (1-t)*distance_data + t*distance_noise
    prefix = (1-t)*data[0] + t*noise[0]
    prefix_distance = abs(prefix-data[0])
    prefix_target_coefficient = t*abs(noise[0]-data[0])
    free_target_coefficient = t*abs(noise[1]-data[1])
    # First potential is a polynomial in rho. Its rho terms cancel because the
    # prescribed prefix makes exactly its own linearly scheduled target progress.
    required_edge = neighbor_mix
    assert prefix_distance == prefix_target_coefficient
    assert prefix == data[1]
    # Equality of centers means d(prefix,q1) == d(data1,q1) for EVERY SO(3)
    # rotation q1, not merely those on the chosen axis.
    actual_free_potential = (required_edge, required_edge)
    target_free_potential = (neighbor_mix, free_target_coefficient)
    residual = tuple(a-b for a,b in zip(actual_free_potential, target_free_potential))
    assert residual == (F(0), F(1, 5))
    assert required_edge == F(9, 20) and free_target_coefficient == F(1, 4)
    assert residual[0] == 0 and residual[1] > 0
    result = dict(
        status='ALL_FRAME_DISTANCE_POTENTIAL_LIFT_WITH_FIXED_PREFIX_INFEASIBLE',
        exact=dict(endpoint_angle_span=str(span), data_edge=str(distance_data),
                   noise_edge=str(distance_noise), prefix_midpoint=str(prefix),
                   free_target_rotation_center=str(data[1]),
                   edge_forced_by_known_row=str(required_edge),
                   distance_to_same_center_forced_by_free_row=str(free_target_coefficient),
                   residual_coefficients_constant_then_rho=[str(x) for x in residual]),
        certificate='After known-row equality, free-row residual is rho/5 > 0 for every rho>0; identical metric centers cannot have distances 9/20 and 1/4.',
        applies_to_any_free_SO3_rotation=True,
        no_principal_cut_or_zero_distance_needed=True,
        free_only_variant_not_ruled_out='Dropping known row permits radius (9/20+rho/4)/(1+rho) at this midpoint, but changes the constrained path; no whole-path or quality claim.',
        not_a_proof_against_all_TFM_or_SO3_paths=True,
        quality='NOT_EVALUATED', new_models=0, new_fields=0, new_AD=0,
        new_updates=0, label_payloads=0, actual_motion_samples=0,
        input_bindings_unchanged=all(binding(b['path'])==b for b in inputs), queued_actions=[])
    assert result['input_bindings_unchanged']
    (OUT / 'result_v1.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    print(json.dumps(dict(status=result['status'], residual='rho/5 > 0', rho_search=False,
                         quality=result['quality'], models=0, updates=0), ensure_ascii=False))


if __name__ == '__main__':
    main()
