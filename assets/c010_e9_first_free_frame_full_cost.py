"""Score the frozen two-condition seam-frame factorial on its previously opened targets."""
import os
import time

from assets import c010_e9_first_free_frame_cross_condition as previous


pair, med, joint, oracle = previous.pair, previous.med, previous.joint, previous.oracle
ROOT, CURRENT = previous.ROOT, previous.CURRENT
SOURCE = previous.OUT / 'final_state.json'
SOURCE_SHA = 'fbeedb4be55b85e1881a3fff7617f83a43147a3d518b4542ddc2657c896daf94'
OUT = ROOT / 'logs/c010_fm_e9_first_free_frame_full_cost_LOCAL_20261112_v1'
UNIT = 'C010_FM_E9_FIRST_FREE_FRAME_FULL_COST_SCREEN'
LIMIT = 60
POSE = 'segment_errors/gesture_pose/later_30:60/right_arm'
LEFT_D3 = 'segment_errors/gesture_jerk/later_30:60/left_arm'
RIGHT_D3 = 'segment_errors/gesture_jerk/later_30:60/right_arm'
AMPLITUDE = tuple(f'world_hand_errors/pairwise_RMS_absolute_GT_error_cm/30:40/{side}Hand' for side in ('Left', 'Right'))
CRITERIA = (POSE, LEFT_D3, RIGHT_D3, *AMPLITUDE)


def evaluate(case, base, own, arm, source, labels, old, original, physical, metric, deps, check_time):
    np, torch = deps['np'], deps['torch']
    target, stats = med.C._target(labels, case)
    control = np.concatenate((own[:30], base[30:]), axis=0)
    prior_packet = old['oracle_packet']
    original_cost = med.flatten(original)
    groups = deps['groups'](deps['names'])[0]
    options = dict(mean_axis_angle=stats['aa_mean'], std_axis_angle=stats['aa_std'], face_mean=stats['face_mean'], face_std=stats['face_std'])

    def angular_jerk(motion):
        rot, face = deps['physical'](torch.from_numpy(motion[None].astype(np.float64)), **options)
        return deps['temporal'](rot, face, metric.DT)[0][2][0, 27:37]

    true_jerk = angular_jerk(target)
    rows = {}
    for name, frames in previous.frozen.SWAPS.items():
        check_time()
        motion = control.copy()
        motion[list(frames), :141] = own[list(frames), :141]
        pair.require(np.array_equal(motion[:30], own[:30]) and np.array_equal(motion[:, 141:], control[:, 141:]), 'Held prefix and expression')
        packet = metric.produce(motion, target, stats, source, conditions_sha256=arm['conditions_sha256'], noise_sha256=med.C.digest(arm['draws']))
        pair.require(packet['target_sha256'] == prior_packet['target_sha256'] == original['target_sha256'], 'Same previously opened target, stats and skeleton')
        costs = med.flatten(packet)
        pair.require(len(costs) == 289 and costs.keys() == original_cost.keys(), 'All original costs')
        jerk = angular_jerk(motion)
        raw_error = {}
        for group in ('right_arm', 'left_arm'):
            ids = list(groups[group])
            pred = jerk[:, ids]
            np.testing.assert_allclose(pred.square().sum(-1).mean(-1).numpy(), physical['rows'][name][group]['d3'], rtol=1e-10, atol=1e-9)
            raw_error[group] = (pred - true_jerk[:, ids]).square().sum(-1).mean(-1).tolist()
        rows[name] = dict(costs=costs, endpoint_d3_gt_error=raw_error)
    baseline = rows['none']
    for key, value in med.flatten(prior_packet).items():
        joint.support.require_close(baseline['costs'][key], value, 'Reproduce complete v839 baseline-history packet')

    def counts(delta):
        return [sum(v < 0 for v in delta.values()), sum(v > 0 for v in delta.values()), sum(v == 0 for v in delta.values())]

    for name, row in rows.items():
        row['versus_baseline_history'] = {key: value - baseline['costs'][key] for key, value in row['costs'].items()}
        row['versus_original'] = {key: value - original_cost[key] for key, value in row['costs'].items()}
        row['counts_vs_baseline_history'] = counts(row['versus_baseline_history'])
        row['counts_vs_original'] = counts(row['versus_original'])
        pair.require(all(delta == 0 for key, delta in row['versus_baseline_history'].items()
                         if 'face_' in key or 'mouth_jaw' in key or 'other_face' in key), 'All expression cost deltas held')
        endpoint = {group: [v-b for v,b in zip(values,baseline['endpoint_d3_gt_error'][group])]
                    for group,values in row['endpoint_d3_gt_error'].items()}
        row['endpoint_d3_gt_delta'] = endpoint
        delta = row['versus_baseline_history']
        row['target_screen_pass'] = endpoint['right_arm'][1] < 0 and endpoint['right_arm'][2] <= 0 and all(delta[key] <= 0 for key in CRITERIA)
    return dict(case=case, target_sha256=prior_packet['target_sha256'], rows=rows)


def main():
    started = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Bound v858')
    source = joint.read(SOURCE)
    pair.require(source['next_single_unit'] == UNIT and pair.file_hash(CURRENT) == source['current_sha256']
                 and not previous.frozen.prior.angle.view.dual.attention.pending.RUN.exists(), 'Live v858 without active complement')
    pair.read_bound(source['prior_stop'])
    physical = med.bound_json(source['result'])['results']
    states = {858: source}
    for version in range(857, 832, -1):
        states[version] = med.bound_json(states[version+1]['source_state'])
    info = pair.admission()
    old = med.bound_json(states[839]['result'])['results']
    old_claim = med.bound_json(states[839]['claim'])
    pair.require(old_claim['cases'] == ['03000','04000'] and old_claim['label_pack_loads'] == 1
                 and old_claim['all_costs'] == 289, 'Same previously opened target scope')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT / 'claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, implementation_sha256=pair.file_hash(__file__),
        cases=old_claim['cases'], swaps=previous.frozen.SWAPS, packets=8, costs_per_packet=289, open_label_packs=1,
        criterion='The same splice in both conditions lowers right-arm endpoint 31 D3 target error without raising endpoint 32 or the frozen pose, later jerk and wrist amplitude errors.',
        guarded_costs=CRITERIA, cpu_threads=1, limit_seconds=LIMIT, full_model_calls=0, training_steps=0, transfer_bytes=0,
        stop='Failed source, invariant or time bound. Keep STOP.', recovery='Publish only all eight packets and full cost deltas.'))

    def check_time():
        pair.require(time.monotonic() - started <= LIMIT, '60-second CPU analysis limit')

    try:
        from utils import c010_arm_screen_metrics as metric

        deps = metric._dependencies()
        np = deps['np']
        pair.read_bound(info['source_inputs']['metric_producer'])
        a = oracle.load_pair(info, oracle.transfer.CASE, oracle.transfer.OUT, states[835]['generation'],
                             med.current_run.OUT, states[838]['generation'], np)
        b = oracle.load_pair(info, pair.CASE, joint.support.SOURCE, states[833]['new_capture_barrier'],
                             med.current_run.factorial.OUT, states[837]['generation'], np)
        original30 = med.bound_json(states[835]['metrics'])['packets']['baseline']
        original40 = med.bound_json(states[837]['metrics'])['packets']['c00']
        with np.load(pair.read_bound(info['source_inputs']['loss_labels']), allow_pickle=False) as pack:
            labels = {key:pack[key] for key in pack.files}
        rows = {
            '03000': evaluate(oracle.transfer.CASE, *a, med.bound_json(oracle.transfer.SOURCE), labels, old['03000'], original30,
                              physical['03000'], metric, deps, check_time),
            '04000': evaluate(pair.CASE, *b, med.bound_json(info['proposed_contract']['source_binding']), labels, old['04000'], original40,
                              physical['04000'], metric, deps, check_time),
        }
        check_time()
        pair.require(not deps['torch'].cuda.is_initialized(), 'CPU-only scored analysis')
        passing = [name for name in ('first','next_two','both') if all(row['rows'][name]['target_screen_pass'] for row in rows.values())]
        pair.save(OUT / 'result.json', dict(status='COMPLETE_FIRST_FREE_FRAME_FULL_COST_SCREEN', results=rows,
            profiles_passing_both=passing, packets=8, cost_fields=289, new_paired_cost_rows=6*289, label_pack_loads=1,
            seconds=round(time.monotonic()-started, 3), training_steps=0, full_model_calls=0, transfer_bytes=0,
            naturalness='UNKNOWN', coordination='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT / 'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started,3), retry=False))
        raise


if __name__ == '__main__':
    main()
