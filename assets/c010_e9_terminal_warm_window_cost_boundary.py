"""Score one warm commit while isolating derivatives that cross its fixed-tail seam."""
import os
import time

from assets import c010_e9_terminal_first_warm_window as warm


pair, med, joint = warm.pair, warm.med, warm.joint
ROOT, CURRENT = warm.ROOT, warm.CURRENT
SOURCE = warm.OUT / 'final_state.json'
SOURCE_SHA = '355b1b3f0e8f66c609819b26ad5c9fed5d42f38ee81df6c33ff9127156e828ec'
OUT = ROOT / 'logs/c010_fm_e9_terminal_warm_window_cost_boundary_LOCAL_20261112_v1'
UNIT = 'C010_FM_E9_TERMINAL_WARM_WINDOW_COST_BOUNDARY_CHECK'
LIMIT = 60
WRIST = {side: f'pairwise_RMS_absolute_GT_error_cm/30:40/{side}Hand' for side in ('Left', 'Right')}


def score_motion(motion, *, target, statistics, skeleton, receipt, target_sha256, metric):
    """Return original full costs plus readouts limited to the evaluated warm commit."""
    deps = metric._dependencies()
    np, torch = deps['np'], deps['torch']
    stats = {key: value.copy() for key, value in statistics.items()}
    packet = metric.produce(motion, target, stats, skeleton, conditions_sha256=receipt['conditions_sha256'],
                            noise_sha256=med.C.digest(receipt['draws']))
    costs = med.flatten(packet)
    pair.require(packet['target_sha256'] == target_sha256 and len(costs) == 289 and len(packet['self_motion']) == 72,
                 'Complete costs, self motion and held target')
    norm = dict(mean_axis_angle=stats['aa_mean'], std_axis_angle=stats['aa_std'], face_mean=stats['face_mean'], face_std=stats['face_std'])
    rp, fp = deps['physical'](torch.from_numpy(motion[None].astype(np.float64)), **norm)
    rt, ft = deps['physical'](torch.from_numpy(target[None].astype(np.float64)), **norm)
    ap, fdp = deps['temporal'](rp, fp, metric.DT)
    at, fdt = deps['temporal'](rt, ft, metric.DT)
    groups, face_groups = deps['groups'](deps['names'])
    pose = deps['rotation_log'](rp.transpose(-1, -2) @ rt).square().sum(-1)
    pose_rows = {name: float(pose[0, 30:40, list(ids)].mean()) for name, ids in groups.items()}
    angle = {str(t): {name: float(torch.linalg.vector_norm(ap[0][0, t-1, list(ids)], dim=-1).max() * metric.DT)
                       for name, ids in groups.items()} for t in (30, 40)}

    def derivative_rows(family, order, differences, group_map):
        out = {}
        for name, ids in group_map.items():
            per_endpoint = differences[0, :, list(ids)].mean(-1)
            warm_values = per_endpoint[30-order:40-order]
            tail_seam = per_endpoint[40-order:40]
            rest = per_endpoint[40:60-order]
            old = packet['segment_errors'][f'{family}_{("velocity", "acceleration", "jerk")[order-1]}/later_30:60/{name}']
            sums = [float(values.sum()) for values in (warm_values, tail_seam, rest)]
            joint.support.require_close(sum(sums)/30, old, 'Exact later-segment closure')
            out[name] = dict(warm_mean=float(warm_values.mean()), artificial_seam_sum=sums[1],
                             unaffected_tail_sum=sums[2], original_later_mean=old)
        return out

    derivative = {}
    for order in (1, 2, 3):
        derivative[f'gesture_{order}'] = derivative_rows('gesture', order, (ap[order-1]-at[order-1]).square().sum(-1), groups)
        derivative[f'face_{order}'] = derivative_rows('face', order, (fdp[order]-fdt[order]).square(), face_groups)
    return dict(costs=costs, self_motion=packet['self_motion'], target_sha256=target_sha256,
                warm_pose=pose_rows, derivative=derivative, seam_max_angles=angle,
                warm_wrist_amplitude_error={side: packet['world_hand_errors'][key] for side, key in WRIST.items()})


def score_window(anchor, window, history, *, metric, **source):
    np = metric._dependencies()['np']
    return score_motion(warm.fixed_tail_probe(anchor, window, history, np), metric=metric, **source)


def comparison(candidate, base):
    paired = {key: value-base['costs'][key] for key,value in candidate['costs'].items()}
    derivative = {}
    for key, group_rows in candidate['derivative'].items():
        derivative[key] = {}
        for group, row in group_rows.items():
            control = base['derivative'][key][group]
            pair.require(row['unaffected_tail_sum'] == control['unaffected_tail_sum'], 'Fixed-tail derivative stencils unchanged')
            direct = row['warm_mean'] - control['warm_mean']
            artificial = row['artificial_seam_sum'] - control['artificial_seam_sum']
            aggregate = row['original_later_mean'] - control['original_later_mean']
            joint.support.require_close((10*direct + artificial)/30, aggregate, 'Paired boundary closure')
            denominator = abs(10*direct) + abs(artificial)
            derivative[key][group] = dict(warm_mean_delta=direct, artificial_seam_sum_delta=artificial,
                original_later_mean_delta=aggregate, artificial_absolute_share=abs(artificial)/denominator if denominator else None,
                sign_reversal=direct * aggregate < 0)
    return dict(cost_deltas=paired, derivative=derivative,
                warm_pose={key: value-base['warm_pose'][key] for key,value in candidate['warm_pose'].items()},
                warm_wrist_amplitude_error={key: value-base['warm_wrist_amplitude_error'][key]
                                            for key,value in candidate['warm_wrist_amplitude_error'].items()},
                seam_max_angles={t: {key: value-base['seam_max_angles'][t][key] for key,value in rows.items()}
                                 for t,rows in candidate['seam_max_angles'].items()})


def main():
    started = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Bound v860')
    state = joint.read(SOURCE)
    pair.require(state['next_single_unit'] == UNIT and pair.file_hash(CURRENT) == state['current_sha256']
                 and not warm.view.dual.attention.pending.RUN.exists(), 'Live v860 with no active run')
    pair.read_bound(state['prior_stop'])
    fixture = med.bound_json(state['result'])
    pair.require(med.bound_json(state['claim'])['implementation_sha256'] == pair.file_hash(warm.__file__), 'Bound warm window entry')
    states = {860:state}
    for version in range(859, 832, -1):
        states[version] = med.bound_json(states[version+1]['source_state'])
    info = pair.admission()
    OUT.mkdir(exist_ok=False)
    pair.save(OUT / 'claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, implementation_sha256=pair.file_hash(__file__),
        sample=pair.CASE, probes=['complete_right_history', 'observed_baseline_window', 'observed_own_history_window'],
        warm_endpoints=[30,40], artificial_d3_endpoints=[40,43], unaffected_d3_endpoints=[43,60],
        hypothesis='The artificial seam supplies at least 25 percent of absolute additive D3 error delta or reverses the sign for at least one arm and probe.',
        gate='Use target pose and D3 endpoints 30–39, both wrist errors on 30–39 and right seam max at 30. Publish all 289 original costs, 72 self motion fields and seam 40 independently.',
        limit_seconds=LIMIT, cpu_threads=1, opened_label_packs=1, full_model_calls=0, training_steps=0, transfer_bytes=0,
        stop='Stop on source, boundary, or timing failure. Keep STOP.', recovery='Publish all scored diagnostics or preserve failure.'))
    try:
        from utils import c010_arm_screen_metrics as metric

        deps = metric._dependencies()
        np = deps['np']
        history, _, anchor, _, receipt = warm.verified_inputs(info, states, np)
        pair.require(receipt['file_sha256'] == fixture['anchor_sha256'], 'Carried right-history capture')
        base, own, _ = warm.prior.oracle.load_pair(info, pair.CASE, joint.support.SOURCE, states[833]['new_capture_barrier'],
                                                  med.current_run.factorial.OUT, states[837]['generation'], np)
        target_sha = med.bound_json(states[839]['result'])['results']['04000']['oracle_packet']['target_sha256']
        with np.load(pair.read_bound(info['source_inputs']['loss_labels']), allow_pickle=False) as package:
            labels = {key:package[key] for key in package.files}
        target, statistics = med.C._target(labels, pair.CASE)
        kwargs = dict(target=target, statistics=statistics, skeleton=med.bound_json(info['proposed_contract']['source_binding']),
                      receipt=receipt, target_sha256=target_sha)
        observed = {'right_history':anchor, 'baseline_history':base, 'own_history':own}
        scores = {}
        for key, trajectory in observed.items():
            stub_window = np.zeros(warm.view.SHAPE, dtype=anchor.dtype)
            stub_window[0,:20] = history
            stub_window[0,warm.view.COMMIT] = trajectory[30:40]
            scores[key] = score_window(anchor, stub_window, history, metric=metric, **kwargs)
        deltas = {key:comparison(scores[key], scores['right_history']) for key in ('baseline_history','own_history')}
        arms = [row['derivative']['gesture_3'][name] for row in deltas.values() for name in ('left_arm','right_arm')]
        supports = sum(row['sign_reversal'] or (row['artificial_absolute_share'] or 0) >= .25 for row in arms)
        pair.require(time.monotonic()-started <= LIMIT and not deps['torch'].cuda.is_initialized(), 'Bounded CPU score')
        pair.save(OUT / 'result.json', dict(status='COMPLETE_WARM_WINDOW_COST_BOUNDARY_CHECK', scores=scores, comparisons=deltas,
            cases_meeting_primary=supports, compared_arm_cells=4, cost_fields=289, self_motion_fields=72, label_pack_loads=1,
            seconds=round(time.monotonic()-started,3), full_model_calls=0, training_steps=0, transfer_bytes=0,
            naturalness='UNKNOWN', coordination='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT / 'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started,3), retry=False))
        raise


if __name__ == '__main__':
    main()
