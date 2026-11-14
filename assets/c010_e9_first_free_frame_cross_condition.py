"""Test the first-free-frame seam contrast in two open own-history captures."""
import os
import time

from assets import c010_e9_first_seam_free_frames_recover as previous
from assets import c010_e9_rhand_suffix_channel_oracle as oracle


frozen = previous.frozen
pair, med, joint = frozen.pair, frozen.med, frozen.joint
ROOT, CURRENT = frozen.ROOT, frozen.CURRENT
SOURCE = previous.OUT / 'final_state.json'
SOURCE_SHA = '32c43bd458d53078ad4cb4281471312703f882302fe9e4573989a19edb957c16'
OUT = ROOT / 'logs/c010_fm_e9_first_free_frame_cross_condition_LOCAL_20261112_v1'
UNIT = 'C010_FM_E9_FIRST_FREE_FRAME_CROSS_CONDITION_CHECK'
LIMIT = 60


def analyze(case, base, own, source, stats, metric, deps, reference):
    np, torch, names = deps['np'], deps['torch'], deps['names']
    source = metric._source(source, names, np)
    groups = deps['groups'](names)[0]
    norm = dict(mean_axis_angle=stats[0], std_axis_angle=stats[1], face_mean=np.zeros(51), face_std=np.ones(51))
    control = np.concatenate((own[:30], base[30:]), axis=0)
    hands = [source['joint_nodes'][names.index(name)] for name in ('LHand', 'RHand')]
    i, j = np.triu_indices(10, 1)

    def readout(motion):
        rot, face = deps['physical'](torch.from_numpy(motion[None].astype(np.float64)), **norm)
        angular, _ = deps['temporal'](rot, face, metric.DT)
        rows = {}
        for group in ('left_arm', 'right_arm'):
            ids = list(groups[group])
            d3 = angular[2][0, 27:37, ids].square().sum(-1).mean(-1)
            angles = torch.linalg.vector_norm(angular[0][0, 29, ids], dim=-1) * metric.DT
            rows[group] = dict(d3=d3.tolist(), seam_max=float(angles.max()))
        aa = (motion[30:40, :141].astype(np.float64) * np.maximum(stats[1], .01) + stats[0]).reshape(10, 47, 3)
        wrist = deps['fk'](aa, source)[2][:, hands] * 100
        rows['wrist_rms_cm'] = np.sqrt(np.square(wrist[i] - wrist[j]).sum(-1).mean(0)).tolist()
        return rows

    rows = {}
    for key, frames in frozen.SWAPS.items():
        mixed = control.copy()
        mixed[list(frames), :141] = own[list(frames), :141]
        pair.require(np.array_equal(mixed[:30], own[:30]) and np.array_equal(mixed[:, 141:], control[:, 141:]), 'Held prefix and expression')
        rows[key] = readout(mixed)
    actual = readout(own)
    for group in ('left_arm', 'right_arm'):
        pair.require(rows['both'][group]['d3'][:3] == actual[group]['d3'][:3], 'Exact crossing stencil support')
    for current, old in ((rows['none'], 'oracle'), (actual, 'candidate')):
        joint.support.require_close(current['right_arm']['seam_max'], reference['right_arm_seam_angles'][old]['30'], 'v839 first-seam angle')
    deltas = {key: {group: (np.asarray(data[group]['d3']) - rows['none'][group]['d3']).tolist()
                    for group in ('left_arm', 'right_arm')} for key, data in rows.items()}
    first, next_two, both = (np.asarray(deltas[key]['right_arm']) for key in ('first', 'next_two', 'both'))
    return dict(case=case, rows=rows, full_own_history=actual, deltas=deltas,
                right_d3_interaction=(both - first - next_two).tolist(),
                first_drop_and_rebound=bool(first[1] < 0 < first[2]),
                observed_suffix_expression_equal=bool(np.array_equal(own[30:, 141:], base[30:, 141:])))


def main():
    started = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Bound v857')
    prior = joint.read(SOURCE)
    pair.require(prior['next_single_unit'] == UNIT and pair.file_hash(CURRENT) == prior['current_sha256']
                 and not frozen.prior.angle.view.dual.attention.pending.RUN.exists(), 'Live source and no active complement')
    pair.read_bound(prior['prior_stop'])
    pair.read_bound(prior['serialization_stop'])
    states = {857: prior}
    for version in range(856, 832, -1):
        states[version] = med.bound_json(states[version + 1]['source_state'])
    info = pair.admission()
    OUT.mkdir(exist_ok=False)
    pair.save(OUT / 'claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, implementation_sha256=pair.file_hash(__file__),
        cases=[oracle.transfer.CASE, pair.CASE], suffix_sources=['original_baseline', 'own_history'], swaps=frozen.SWAPS,
        hypothesis='Replacing only pose frame 30 lowers right-arm D3 at endpoint 31 and raises it at endpoint 32 in both conditions.',
        costs=['both arms D3 endpoints 30–39', 'both arms seam maximum angle', 'both world wrist raw pairwise RMS', 'expression held'],
        factorial_cells=8, cpu_threads=1, limit_seconds=LIMIT, training_steps=0, full_model_calls=0, label_reads=0, transfer_bytes=0,
        stop='Failed source, invariant or time bound. Preserve STOP.', recovery='Publish only both complete cases.'))
    try:
        from utils import c010_arm_screen_metrics as metric

        deps = metric._dependencies()
        np = deps['np']
        old = med.bound_json(states[839]['result'])['results']
        audit = med.bound_json(states[845]['partial_target_free'])
        stats = [np.load(pair.read_bound(dict(path=row['path'], sha256=row['sha256'],
                    bytes=(ROOT / row['path']).stat().st_size)), allow_pickle=False).reshape(141) for row in audit['stats']]
        base30, own30, _ = oracle.load_pair(info, oracle.transfer.CASE, oracle.transfer.OUT, states[835]['generation'],
                                          med.current_run.OUT, states[838]['generation'], np)
        base40, own40, _ = oracle.load_pair(info, pair.CASE, joint.support.SOURCE, states[833]['new_capture_barrier'],
                                          med.current_run.factorial.OUT, states[837]['generation'], np)
        r30 = analyze(oracle.transfer.CASE, base30, own30, med.bound_json(oracle.transfer.SOURCE), stats, metric, deps, old['03000'])
        r40 = analyze(pair.CASE, base40, own40, med.bound_json(info['proposed_contract']['source_binding']), stats, metric, deps, old['04000'])
        pair.require(time.monotonic() - started <= LIMIT and not deps['torch'].cuda.is_initialized(), 'Bounded CPU analysis')
        pair.save(OUT / 'result.json', dict(status='COMPLETE_FIRST_FREE_FRAME_CROSS_CONDITION_CHECK', results={'03000':r30,'04000':r40},
            cases_supporting=sum(row['first_drop_and_rebound'] for row in (r30,r40)), factorial_cells=8,
            seconds=round(time.monotonic()-started, 3), quality_rows=0, label_reads=0, training_steps=0, full_model_calls=0,
            transfer_bytes=0, naturalness='UNKNOWN', coordination='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT / 'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
