"""Fixed constructive/obstruction cases, with independent SO(3) readback.

Synthetic scalar angles only. No real motions, model, AD or training calls.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import math
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'logs/c010_causal_amplitude_same_axis_20261025'
MODULE = ROOT/'assets/c010_causal_amplitude_same_axis_v1.py'


def binding(path):
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def save(name, value):
    with (OUT/name).open('x', encoding='utf8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def physical_energy(angles):
    """Direct quaternion SO(3) pair distances, not the variance helper."""
    qs = [(math.cos(v/2), math.sin(v/2)) for v in angles]
    values = []
    for i in range(len(qs)):
        for j in range(i+1, len(qs)):
            if angles[i] == angles[j]:
                angle = 0.
            else:
                inner = abs(math.fsum(a*b for a, b in zip(qs[i], qs[j])))
                angle = 2*math.acos(min(1., inner))
            values.append(2*angle**2)
    return math.fsum(values)/len(angles)**2


def main():
    began = time.monotonic()
    if OUT.exists():
        raise ValueError('Exclusive fixed-geometry probe directory required')
    OUT.mkdir()
    history = tuple(-.2+.4*i/29 for i in range(30))
    shape = tuple(-1+2*i/9 for i in range(10))
    scale = math.sqrt(math.fsum(v*v for v in shape)/10)
    shape = tuple(v/scale for v in shape)
    plan = dict(status='FROZEN_NEW_CAUSAL_GEOMETRY_PLAN', source_bindings=[binding(Path(__file__)),binding(MODULE)],
        inputs=dict(history=history, free_unit_shape=shape, block_energy=.2**2,
                    requested_prefix_energy=.3**2, reference_means=[0.,-.1,.1],
                    below_floor_request=0., out_of_domain_request=100.),
        cases=['feasible two-amplitude inverse with nearest-reference branch',
               'opposite observable reference means select opposite exact roots',
               'below-floor joint request is rejected',
               'both roots outside no-wrap domain are rejected',
               'boundary with merged roots is finite but inverse derivative is singular',
               'every10-frame block can have correct amplitude while cumulative amplitude differs'],
        readback_atol=1e-12, budget_seconds=10,
        no_real_motion=True, no_models=True, no_gradients=True, no_optimizer=True,
        no_parameter_search=True, old_checks_rerun=False,
        claim_scope='Exact commutative one-joint SO(3) subgroup only; no generic decoder or quality claim')
    save('geometry_plan_v1.json', plan)
    spec = importlib.util.spec_from_file_location('causal_same_axis_geometry', MODULE)
    geo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(geo)
    frozen_history = tuple(history)
    cases = []
    for reference in (0.,-.1,.1):
        result = geo.decode_same_axis(history, shape, block_energy=.2**2,
            requested_prefix_energy=.3**2, reference_free_mean=reference)
        free = result['free_angles']
        block = physical_energy(free)
        full = physical_energy(history+free)
        assert abs(block-.2**2) < 1e-12 and abs(full-.3**2) < 1e-12
        assert history == frozen_history
        result.update(reference_free_mean=reference, direct_SO3_block_energy=block,
                      direct_SO3_prefix_energy=full, history_unchanged=True)
        cases.append(result)
    assert cases[1]['free_mean'] < 0 < cases[2]['free_mean']
    rejected = []
    for request in (0.,100.):
        try:
            geo.decode_same_axis(history, shape, block_energy=.2**2,
                requested_prefix_energy=request, reference_free_mean=0.)
        except geo.InfeasibleGeometry as exc:
            rejected.append(dict(requested_prefix_energy=request, reason=str(exc)))
        else:
            raise AssertionError('Infeasible request accepted')
    floor = cases[0]['theoretical_domain']['minimum_prefix_energy']
    boundary = geo.decode_same_axis(history, shape, block_energy=.2**2,
        requested_prefix_energy=floor, reference_free_mean=0.)
    assert boundary['symmetric_mean_offset'] == 0
    assert abs(physical_energy(history+boundary['free_angles'])-floor) < 1e-12
    # Fixed six-block witness: identical internal shape, differing block means.
    a = .2/math.sqrt(2)
    base = tuple(a*v for v in shape)
    flat = base*6
    means = (-.3,-.18,-.06,.06,.18,.3)
    shifted = tuple(mean+v for mean in means for v in base)
    flat_energy, shifted_energy = physical_energy(flat), physical_energy(shifted)
    assert all(abs(physical_energy(shifted[k:k+10])-.2**2) < 1e-12 for k in range(0,60,10))
    closed_form = .2**2+2*math.fsum(v*v for v in means)/6
    assert abs(flat_energy-.2**2) < 1e-12 and abs(shifted_energy-closed_form) < 1e-12
    assert time.monotonic()-began < 10
    report = dict(status='RESTRICTED_CAUSAL_GEOMETRY_FEASIBLE_NOT_MODEL_READY',
        feasible_cases=cases, rejected_joint_requests=rejected,
        boundary_case=boundary, inverse_mean_derivative='d(mu)/d(prefix_energy) = +/- 1/(2*c*sqrt((prefix_energy-floor)/c)); unbounded at the floor',
        six_block_witness=dict(each_block_amplitude=.2, equal_means_full_amplitude=math.sqrt(flat_energy),
            shifted_means_full_amplitude=math.sqrt(shifted_energy), block_means=means,
            only_mean_offsets_changed=True),
        need_joint_pose_and_entry_checks=True, generic_noncommutative_SO3_not_implemented=True,
        online_amplitude_predictor_not_implemented=True, original_screen_status='REGRESSION_STOP',
        model_calls=0, real_motion_reads=0, optimizer_updates=0, new_model_motions=0,
        actual_quality_scores=0, new_training_recipe_selected=False, queued_actions=[],
        wall_seconds=time.monotonic()-began)
    for b in plan['source_bindings']:
        assert binding(Path(b['path'])) == b
    save('geometry_result_v1.json', report)
    print(json.dumps(dict(status=report['status'], fixed_history_count=30, new_free_count=10,
        block_amplitude=math.sqrt(cases[0]['direct_SO3_block_energy']),
        prefix_amplitude=math.sqrt(cases[0]['direct_SO3_prefix_energy']),
        required_mean_offset_radians=cases[0]['symmetric_mean_offset'],
        minimum_prefix_amplitude=math.sqrt(floor), rejected_requests=rejected,
        six_block_witness=report['six_block_witness'], model_calls=0, optimizer_updates=0,
        wall_seconds=report['wall_seconds']),ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
