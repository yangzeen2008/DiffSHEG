"""Bound the next-window D3 error contrast for a single shared unknown target."""
import os
import time

from assets import c010_e9_full_history_next_target_d3_bounds as prior
from assets import c010_e9_full_history_wrist_centroid_alignment as captures

pair, med, joint = prior.pair, prior.med, prior.joint
admission, oracle = captures.admission, captures.oracle
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = 'fab192a901d514f68a92c5f9b3c085f921e57bcd931f7f22fcd10c35a8d3d0ff'
OUT = ROOT / 'logs/c010_fm_e9_full_history_next_d3_common_target_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_FULL_HISTORY_NEXT_D3_COMMON_TARGET_BOUND'
LIMIT = 45


def analyze(reference, own, stats, anchor, endpoints, wanted, dt, deps):
    np, torch = deps['np'], deps['torch']
    norm = dict(mean_axis_angle=stats[0], std_axis_angle=stats[1], face_mean=np.zeros(51), face_std=np.ones(51))
    ids = list(deps['groups'](deps['names'])[0]['left_arm'])

    def angular_d3(motion):
        rotation, face = deps['physical'](torch.from_numpy(motion[None].astype(np.float64)), **norm)
        gesture, _ = deps['temporal'](rotation, face, dt)
        index = [endpoint-3 for endpoint in endpoints]
        return gesture[2][0, index][:, ids].numpy()

    a, b = map(angular_d3, (reference, own))
    difference = ((b-a)/np.sqrt(len(ids))).ravel()
    subset = np.broadcast_to(np.isin(endpoints, wanted)[:, None, None], a.shape).ravel()
    target_support = np.where(subset, difference, 0.)
    separation_squared = float(difference@difference)
    subset_squared = float(target_support@target_support)
    pair.require(0 < subset_squared < separation_squared, 'Distinct pair on both supports')
    before = anchor['oracle_suffix_interior_sum']
    after = anchor['own_suffix_interior_sum']
    coefficient = (before+separation_squared-after)/(2*separation_squared)
    radius_squared = before-coefficient**2*separation_squared
    pair.require(radius_squared > 0, 'Shared-target distance spheres intersect')
    orthogonal = target_support-(subset_squared/separation_squared)*difference
    pair.require(abs(float(orthogonal@difference)) <= 1e-9, 'Projection orthogonality')
    radius = np.sqrt(radius_squared)
    unit_vector = orthogonal/np.linalg.norm(orthogonal)
    midpoint = (1-2*coefficient)*subset_squared/len(wanted)
    half_width = 2*radius*np.linalg.norm(orthogonal)/len(wanted)
    verified = []
    for sign in (1, -1):
        error = coefficient*difference+sign*radius*unit_vector
        shifted_error = error-difference
        pair.require(np.allclose([error@error, shifted_error@shifted_error], [before, after], atol=1e-8, rtol=1e-12),
                     'Both shared-target squared distances verified')
        verified.append(float(((shifted_error[subset]**2-error[subset]**2).sum())/len(wanted)))
    bounds = [float(midpoint-half_width), float(midpoint+half_width)]
    pair.require(np.allclose(bounds, verified, rtol=0, atol=1e-8), 'Endpoint witnesses attain analytical bounds')
    old = anchor['next_interior_mean_delta_bounds']
    pair.require(old[0] < bounds[0] < bounds[1] < old[1], 'Strict tightening against v929')
    return dict(bounds=bounds, checked_extremal_differences=verified, original_bounds=old,
                width_reduction=1-(bounds[1]-bounds[0])/(old[1]-old[0]),
                prediction_difference_energy=separation_squared, wanted_difference_energy=subset_squared,
                target_residual_radius_squared=float(radius_squared), midpoint=float(midpoint), half_width=float(half_width),
                sign_identified=bounds[0] > 0 or bounds[1] < 0)


def main():
    started = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v929')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    anchor = med.bound_json(state['result'])
    v928 = med.bound_json(state['source_state'])
    v927 = med.bound_json(v928['source_state'])
    v926 = med.bound_json(v927['source_state'])
    v925 = med.bound_json(v926['source_state'])
    v924 = med.bound_json(v925['source_state'])
    scored_state = med.bound_json(med.bound_json(v924['claim'])['scores'])
    v915 = v924
    for _ in range(9):
        v915 = med.bound_json(v915['source_state'])
    evidence = med.bound_json(v915['claim'])['evidence']
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), contract=state['contract'],
        inherited_stops=[state['centroid_preflight_stop'], state['centroid_serialization_stop']],
        implementation=admission.digest(ROOT/'assets/c010_e9_full_history_next_d3_common_target.py'),
        hypothesis='With a shared target constrained by both observed error sums, the relaxed next-window sign becomes identifiable in at least one recording.',
        controls='Fixed predictions and published endpoint-error budgets, with a common unknown D3 vector in Euclidean space.',
        cases=['03000', '04000'], cpu_threads=1, limit_seconds=LIMIT,
        full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, all-group parity or time failure; retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop', 'centroid_serialization_stop'):
            pair.read_bound(state[key])
        states = {875: med.bound_json(evidence['history_tradeoff']['state'])}
        for version in range(874, 832, -1):
            states[version] = med.bound_json(states[version+1]['source_state'])
        deps = metric._dependencies()
        np, torch = deps['np'], deps['torch']
        rng = torch.get_rng_state()
        info = pair.admission()
        audit = med.bound_json(states[845]['partial_target_free'])
        stats = [np.load(pair.read_bound(dict(path=row['path'], sha256=row['sha256'],
                    bytes=(ROOT / row['path']).stat().st_size)), allow_pickle=False).reshape(141) for row in audit['stats']]
        rows = {}
        for name, case, base_root, base_binding, own_root, own_binding in (
            ('03000', oracle.transfer.CASE, oracle.transfer.OUT, states[835]['generation'], med.current_run.OUT,
             states[838]['generation']),
            ('04000', pair.CASE, joint.support.SOURCE, states[833]['new_capture_barrier'], med.current_run.factorial.OUT,
             states[837]['generation']),
        ):
            base, own, _ = oracle.load_pair(info, case, base_root, base_binding, own_root, own_binding, np)
            reference = np.concatenate((own[:30], base[30:]))
            saved = np.load(pair.read_bound(scored_state['diagnostic_capture_bindings'][name]), allow_pickle=False)
            pair.require(np.array_equal(reference, saved) and np.array_equal(reference[:30], own[:30]), 'Exact v839 diagnostic')
            endpoints = sorted(anchor['wanted_endpoints']+anchor['remaining_endpoints'])
            rows[name] = analyze(reference, own, stats, anchor['rows'][name], endpoints, anchor['wanted_endpoints'], metric.DT, deps)
        elapsed = time.monotonic()-started
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()), 'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_FULL_HISTORY_NEXT_D3_COMMON_TARGET_BOUND', rows=rows,
            wanted_endpoints=anchor['wanted_endpoints'], hypothesis_supported=any(row['sign_identified'] for row in rows.values()), seconds=round(elapsed, 3),
            quality_rows=0, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
