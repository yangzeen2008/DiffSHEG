"""Separate the first free frame from the next two in the open E9 seam captures."""
import os
import time

from assets import c010_e9_first_seam_right_d3 as prior


pair, med, joint = prior.pair, prior.med, prior.joint
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = 'a9bfde160fe4c9f0e14cbb957329e901bf26e5124fed2c150dbed04e7c08386f'
OUT = ROOT / 'logs/c010_fm_e9_first_seam_free_frames_LOCAL_20261112_v1'
UNIT = 'C010_FM_E9_FIRST_SEAM_FREE_FRAME_SUPPORT'
LIMIT = 60
SWAPS = {'none': (), 'first': (30,), 'next_two': (31, 32), 'both': (30, 31, 32)}


def main():
    started = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Bound v856')
    previous = joint.read(SOURCE)
    pair.require(previous['next_single_unit'] == UNIT and pair.file_hash(CURRENT) == previous['current_sha256']
                 and not prior.angle.view.dual.attention.pending.RUN.exists(), 'Live v856 without active complement')
    pair.read_bound(previous['prior_stop'])
    reference = med.bound_json(previous['result'])
    states = {856: previous}
    for version in range(855, 832, -1):
        states[version] = med.bound_json(states[version + 1]['source_state'])
    info = pair.admission()
    OUT.mkdir(exist_ok=False)
    pair.save(OUT / 'claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, implementation_sha256=pair.file_hash(__file__),
        sample=pair.CASE, fixed_prefix=[0, 30], swaps=SWAPS, d3_endpoints=[30, 40], amplitude_frames=[30, 40],
        controls=['no swap', 'complete right-history suffix for anchoring only'], cpu_threads=1, limit_seconds=LIMIT,
        hypothesis='Frame 30 alone reproduces at least 75 percent of the right-arm D3 drop at endpoint 31 and does not increase D3 at endpoint 32.',
        stop='Stop on failed source binding, invariant or 60-second limit. Preserve STOP.', recovery='Publish only all four factorial cells and the anchor.',
        label_reads=0, training_steps=0, full_model_calls=0, transfer_bytes=0))

    try:
        from utils import c010_arm_screen_metrics as metric

        deps = metric._dependencies()
        np, torch, names = deps['np'], deps['torch'], deps['names']
        source = metric._source(med.bound_json(info['proposed_contract']['source_binding']), names, np)
        groups = deps['groups'](names)[0]
        base_row, = [row for row in med.bound_json(states[833]['new_capture_barrier'])['receipts'] if row['arm'] == 'baseline']
        own_row, = [row for row in med.bound_json(states[837]['generation'])['receipts'] if row['arm'] == med.ARM]
        condition = info['verified_conditions'][pair.CASE]['conditions_sha256']
        base = med.capture(joint.support.SOURCE, base_row, pair.CASE, condition, np)
        own = med.capture(med.current_run.factorial.OUT, own_row, pair.CASE, condition, np)
        completed = states[845]
        right = np.load(pair.read_bound(completed['right_history_capture']), allow_pickle=False)
        receipt = med.bound_json(completed['right_history_receipt'])
        audit = med.bound_json(completed['partial_target_free'])
        pair.require(receipt == audit['capture'] and right.shape == (60, 192) and right.dtype == np.float32
                     and np.isfinite(right).all() and pair.array_hash(right) == receipt['committed_sha256']
                     and receipt['conditions_sha256'] == condition and np.array_equal(right[:30], own[:30])
                     and receipt['draws'] == own_row['draws'][1:] == base_row['draws'][1:], 'Matched histories and suffix draws')
        stats = [np.load(pair.read_bound(dict(path=row['path'], sha256=row['sha256'],
                    bytes=(ROOT / row['path']).stat().st_size)), allow_pickle=False).reshape(141) for row in audit['stats']]
        norm = dict(mean_axis_angle=stats[0], std_axis_angle=stats[1], face_mean=np.zeros(51), face_std=np.ones(51))
        control = np.concatenate((own[:30], base[30:]), axis=0)
        pair.require(np.array_equal(right[:, 141:], control[:, 141:]), 'Observed expression held exactly')
        pairs = np.triu_indices(10, k=1)
        hands = [source['joint_nodes'][names.index(name)] for name in ('LHand', 'RHand')]

        def measure(motion):
            rotation, face = deps['physical'](torch.from_numpy(motion[None].astype(np.float64)), **norm)
            angular, _ = deps['temporal'](rotation, face, metric.DT)
            cost = {}
            for group in ('left_arm', 'right_arm'):
                ids = list(groups[group])
                values = angular[2][0, 27:37, ids].square().sum(-1).mean(-1)
                angles = torch.linalg.vector_norm(angular[0][0, 29, ids], dim=-1) * metric.DT
                cost[group] = dict(d3=values.tolist(), seam_max=float(angles.max()), seam_mean_squared=float(angles.square().mean()))
            aa = (motion[30:40, :141].astype(np.float64) * np.maximum(stats[1], .01) + stats[0]).reshape(10, 47, 3)
            wrists = deps['fk'](aa, source)[2][:, hands] * 100
            edges = wrists[pairs[0]] - wrists[pairs[1]]
            cost['wrist_pairwise_rms_cm'] = np.sqrt(np.square(edges).sum(-1).mean(0)).tolist()
            return cost

        rows = {}
        for name, frames in SWAPS.items():
            motion = control.copy()
            motion[list(frames), :141] = right[list(frames), :141]
            pair.require(np.array_equal(motion[:30], own[:30]) and np.array_equal(motion[:, 141:], control[:, 141:]), 'Held factual prefix and expression')
            rows[name] = measure(motion)
        full = measure(right)
        for name, actual in (('baseline_history', rows['none']), ('right_history', full)):
            expected = reference['rows']['factual'][name]['per_endpoint']
            pair.require(np.allclose(actual['right_arm']['d3'], expected, rtol=1e-10, atol=1e-9), 'Exact v856 anchor')
        for group in ('left_arm', 'right_arm'):
            pair.require(rows['both'][group]['d3'][:3] == full[group]['d3'][:3], 'Complete support of crossing stencils')
        deltas = {key: {group: (np.array(row[group]['d3']) - rows['none'][group]['d3']).tolist()
                        for group in ('left_arm', 'right_arm')} for key, row in rows.items()}
        first, rest, both = (np.array(deltas[key]['right_arm']) for key in ('first', 'next_two', 'both'))
        pair.require(both[1] < 0 and both[2] > 0 and time.monotonic() - started <= LIMIT and not torch.cuda.is_initialized(),
                     'Bounded CPU and original direction checks')
        fraction = float(first[1] / both[1])
        pair.save(OUT / 'result.json', dict(status='COMPLETE_FIRST_SEAM_FREE_FRAME_SUPPORT', rows=rows, right_history_anchor=full,
            deltas=deltas, right_d3_interaction=(both - first - rest).tolist(), endpoint31_first_frame_fraction=fraction,
            endpoint32_first_frame_delta=float(first[2]), primary_supported=fraction >= .75 and first[2] <= 0,
            seconds=round(time.monotonic() - started, 3), quality_rows=0, label_reads=0, full_model_calls=0,
            training_steps=0, transfer_bytes=0, naturalness='UNKNOWN', coordination='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT / 'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic() - started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
