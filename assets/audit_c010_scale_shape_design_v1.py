"""Fixed analytic counterexamples for an amplitude/shape decoder design.

Standard library only. No saved model motions, loss implementation, sampler,
autograd, optimizer, parameter projection or production decoder is called.
"""
from pathlib import Path
import hashlib
import json
import math
import time

ROOT = Path(__file__).resolve().parents[1]
BASE_OUT = ROOT / 'logs/c010_scale_shape_design_20261025'
OUT = BASE_OUT / 'attempt2'


def save(name, value):
    with (OUT / name).open('x', encoding='utf8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def quaternion(v):
    angle = math.sqrt(math.fsum(x*x for x in v))
    factor = math.sin(angle/2)/angle if angle else .5
    return (math.cos(angle/2), *(factor*x for x in v))


def distance(a, b):
    if a == b or all(x == -y for x, y in zip(a, b)):
        return 0.
    inner = abs(math.fsum(x*y for x, y in zip(a, b)))
    return 2*math.acos(min(1., max(0., inner)))


def amplitude(vectors):
    qs = [quaternion(v) for v in vectors]
    # Self-distances are exactly zero, even when roundoff affects q.dot(q).
    energy = math.fsum(2*distance(qs[i], qs[j])**2
                      for i in range(len(qs)) for j in range(i+1, len(qs))) / len(qs)**2
    return math.sqrt(energy)


def scale(shape, value):
    return [tuple(value*x for x in row) for row in shape]


def centered_unit(shape):
    means = [math.fsum(v[k] for v in shape)/len(shape) for k in range(3)]
    norm2 = math.fsum(math.fsum(x*x for x in v) for v in shape)/len(shape)
    return max(map(abs, means)) < 1e-14 and abs(norm2-1) < 1e-14


def safe_scale(shape):
    if not centered_unit(shape):
        raise ValueError('Nonzero centered unit shape required; no epsilon fallback')
    return math.pi/(2*max(math.sqrt(math.fsum(x*x for x in v)) for v in shape))


def invert_free_amplitude(shape, target):
    maximum = safe_scale(shape)
    cap = amplitude(scale(shape, maximum))
    if not 0 <= target < cap:
        raise ValueError('Outside this shape-specific safe amplitude domain')
    if target == 0:
        return 0., 0., cap
    low, high = 0., maximum
    for _ in range(64):
        mid = (low+high)/2
        if amplitude(scale(shape, mid)) < target:
            low = mid
        else:
            high = mid
    value = (low+high)/2
    return value, amplitude(scale(shape, value)), cap


def main():
    started = time.monotonic()
    if OUT.exists():
        raise ValueError('Exclusive math-only evidence directory required')
    OUT.mkdir()
    line = [(-math.sqrt(1.5), 0., 0.), (0., 0., 0.), (math.sqrt(1.5), 0., 0.)]
    triangle = [(1., 0., 0.), (-.5, math.sqrt(3)/2, 0.), (-.5, -math.sqrt(3)/2, 0.)]
    plan = dict(status='FROZEN_MATH_ONLY_DESIGN_REVIEW',
        candidate='Amplitude coordinate plus centered unit tangent shape; assess physical decoding before any model work',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        fixed_inputs=dict(line=line, triangle=triangle, held_coordinate=1., triangle_GT_coordinate=1.2,
                          pinned_angle=.5, free_angles=[0., .25, .5], moving_prefix=[-.5, .5],
                          infeasible_static_target=0.),
        root_iterations=64, physical_readback_atol=1e-12, budget_seconds=10,
        scope='Toy rotations and scalar inverse only, never a generated animation or parameter update',
        no_original_motion_read=True, no_model_calls=True, no_gradients=True, no_training=True,
        no_weight_or_threshold_search=True, no_production_implementation=True)
    save('design_plan_v1.json', plan)
    assert centered_unit(line) and centered_unit(triangle)
    line_A = amplitude(line)
    triangle_A = amplitude(triangle)
    target_A = amplitude(scale(triangle, 1.2))
    # Independent closed forms specify this one fixed construction.
    triangle_formula = math.sqrt(2/3)*2*math.acos(1-1.5*math.sin(.5)**2)
    assert abs(line_A-math.sqrt(2)) < 1e-12 and abs(triangle_A-triangle_formula) < 1e-12
    assert triangle_A < line_A < target_A
    inverse_scale, recovered, cap = invert_free_amplitude(triangle, line_A)
    assert abs(recovered-line_A) < 1e-12
    pinned = [amplitude([(.5, 0., 0.), (x, 0., 0.)]) for x in (0., .25, .5)]
    assert pinned[0] > pinned[1] > pinned[2] == 0
    known_distance = distance(quaternion((-.5, 0., 0.)), quaternion((.5, 0., 0.)))
    prefix_floor = math.sqrt(2*known_distance**2/3**2)
    domain_rejected = False
    try:
        invert_free_amplitude(triangle, cap+.1)
    except ValueError:
        domain_rejected = True
    static_shape_rejected = False
    try:
        invert_free_amplitude([(0., 0., 0.)]*3, 1.)
    except ValueError:
        static_shape_rejected = True
    assert domain_rejected and static_shape_rejected and prefix_floor > 0
    assert time.monotonic()-started < 10
    result = dict(status='DESIGN_NOT_READY_FOR_MODEL_QUALITY_VALIDATION',
        naive_coordinate_counterexample=dict(centered_tangent_RMS_both=1.,
            line_physical_amplitude=line_A, triangle_physical_amplitude=triangle_A,
            triangle_GT_physical_amplitude=target_A,
            absolute_GT_error_before=target_A-line_A, absolute_GT_error_after=target_A-triangle_A,
            all_pair_angles_below_pi=True,
            interpretation='Changing normalized shape at fixed coordinate can further reduce already-deficient physical SO3 amplitude'),
        restricted_free_decoder=dict(status='EXACT_SCALAR_INVERSE_IN_RESTRICTED_FREE_DOMAIN_ONLY',
            desired_physical_amplitude=line_A, required_triangle_scale=inverse_scale,
            recovered_physical_amplitude=recovered, absolute_readback_error=abs(recovered-line_A),
            safe_shape_specific_amplitude_cap=cap, domain_rejected=domain_rejected,
            static_shape_rejected=static_shape_rejected,
            caveat='This inverse is not an implementable causal dual-track decoder or training admission'),
        pinned_history_counterexamples=dict(known_angle=.5, free_coordinates=[0., .25, .5],
            resulting_physical_amplitudes=pinned,
            interpretation='With a fixed history frame, free-coordinate scale can move toward history and decrease total amplitude',
            two_known_frames_distance=known_distance, three_frame_amplitude_known_pair_lower_bound=prefix_floor,
            static_target_unreachable_with_these_fixed_known_frames=True,
            no_claim_current_saved_cases_infeasible=True),
        decision='Reject naive coordinate normalization. Keep exact free-domain inverse as mathematics only; causal history and feasible amplitude/pose jointly remain undefined. No model probe or training queued.',
        original_screen_status='REGRESSION_STOP', new_model_calls=0, new_optimizer_updates=0,
        real_motion_reads=0, generated_model_motions=0, actual_quality_scores=0,
        synthetic_geometry_only=True, new_parameter_proposals=0, default_changed=False,
        queued_actions=[], wall_seconds=time.monotonic()-started)
    save('design_result_v1.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
