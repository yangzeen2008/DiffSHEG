"""Evaluate the right-arm angular jerk on crossed, already-open seam stencils."""
import os
import time

from assets import c010_e9_first_seam_endpoint_factorial as angle


pair, med, joint = angle.pair, angle.med, angle.joint
ROOT, CURRENT = angle.ROOT, angle.CURRENT
SOURCE = angle.OUT / 'final_state.json'
SOURCE_SHA = '04284c0bec3b650a448c03a5693d52b13e0804e1a030571ce78c960d39630bad'
OUT = ROOT / 'logs/c010_fm_e9_first_seam_right_d3_LOCAL_20261112_v1'
UNIT = 'C010_FM_E9_FIRST_SEAM_RIGHT_D3_ENDPOINT_SUPPORT'
LIMIT_SECONDS = 60


def main():
    started = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Bound v855 state')
    source = joint.read(SOURCE)
    pair.require(source['next_single_unit'] == UNIT and pair.file_hash(CURRENT) == source['current_sha256']
                 and not angle.view.dual.attention.pending.RUN.exists(), 'Current unit with no active complement')
    pair.read_bound(source['prior_stop'])
    original = med.bound_json(source['result'])
    states = {855: source}
    for version in range(854, 832, -1):
        states[version] = med.bound_json(states[version + 1]['source_state'])
    info = pair.admission()
    OUT.mkdir(exist_ok=False)
    pair.save(OUT / 'claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, implementation_sha256=pair.file_hash(__file__),
        sample=pair.CASE, prefix_frames=[27, 30], suffix_frames=[30, 40], endpoints=[[30, 33], [33, 40]],
        hypothesis='The right-history suffix lowers mean squared right-arm D3 across the first seam with either prefix, as it lowers the squared first seam angle in v855.',
        cells=6, cpu_threads=1, limit_seconds=LIMIT_SECONDS, full_model_calls=0, training_steps=0, quality_rows=0,
        stop='Failed binding, closure or time limit. Keep STOP. No automatic retry.', recovery='Publish only the six verified cells.'))
    try:
        from utils import c010_arm_screen_metrics as metric

        deps = metric._dependencies()
        np, torch = deps['np'], deps['torch']
        right_ids = list(deps['groups'](deps['names'])[0]['right_arm'])
        base_receipt, = [row for row in med.bound_json(states[833]['new_capture_barrier'])['receipts'] if row['arm'] == 'baseline']
        own_receipt, = [row for row in med.bound_json(states[837]['generation'])['receipts'] if row['arm'] == med.ARM]
        condition = info['verified_conditions'][pair.CASE]['conditions_sha256']
        base = med.capture(joint.support.SOURCE, base_receipt, pair.CASE, condition, np)
        own = med.capture(med.current_run.factorial.OUT, own_receipt, pair.CASE, condition, np)
        stop = states[845]
        right = np.load(pair.read_bound(stop['right_history_capture']), allow_pickle=False)
        receipt = med.bound_json(stop['right_history_receipt'])
        audit = med.bound_json(stop['partial_target_free'])
        pair.require(receipt == audit['capture'] and right.shape == (60, 192) and right.dtype == np.float32
                     and np.isfinite(right).all() and pair.array_hash(right) == receipt['committed_sha256']
                     and receipt['conditions_sha256'] == condition and np.array_equal(right[:30], own[:30])
                     and receipt['draws'] == own_receipt['draws'][1:] == base_receipt['draws'][1:], 'Same captures and controls')
        stats = [np.load(pair.read_bound(dict(path=item['path'], sha256=item['sha256'],
                    bytes=(ROOT / item['path']).stat().st_size)), allow_pickle=False).reshape(141) for item in audit['stats']]
        normalization = dict(mean_axis_angle=stats[0], std_axis_angle=stats[1], face_mean=np.zeros(51), face_std=np.ones(51))
        anchors = {'original': base, 'factual': own}
        suffixes = {'baseline_history': base, 'right_history': right, 'own_history': own}

        def energy(vector):
            return vector.square().sum(-1).mean(-1)

        rows, vectors = {}, {}
        for prefix, prefix_motion in anchors.items():
            rows[prefix], vectors[prefix] = {}, {}
            for suffix, suffix_motion in suffixes.items():
                motion = np.concatenate((prefix_motion[27:30], suffix_motion[30:40]), axis=0)
                rot, face = deps['physical'](torch.from_numpy(motion[None].astype(np.float64)), **normalization)
                angular, _ = deps['temporal'](rot, face, metric.DT)
                first_angle = energy(angular[0][0, 2, right_ids]) * metric.DT ** 2
                joint.support.require_close(float(first_angle), original['rows'][prefix][suffix]['right_arm_mean_squared'],
                                            'Exact v855 first seam angle')
                d3 = angular[2][0, :, right_ids]
                vectors[prefix][suffix] = d3
                values = energy(d3)
                rows[prefix][suffix] = dict(per_endpoint=values.tolist(), cross_seam=float(values[:3].mean()),
                                          suffix_only=float(values[3:].mean()))
        for suffix in suffixes:
            pair.require(torch.equal(vectors['original'][suffix][3:], vectors['factual'][suffix][3:]), 'Suffix-only stencils independent of endpoint')

        effects = {}
        for prefix, arm in vectors.items():
            baseline = arm['baseline_history']
            delta = arm['right_history'] - baseline
            self_energy = energy(delta)
            signed_cross = (2 * baseline * delta).sum(-1).mean(-1)
            difference = energy(arm['right_history']) - energy(baseline)
            pair.require(torch.allclose(difference, self_energy + signed_cross, atol=1e-8, rtol=1e-9), 'Per-endpoint D3 energy closure')
            effects[prefix] = dict(per_endpoint=difference.tolist(), cross_seam=float(difference[:3].mean()),
                                   suffix_only=float(difference[3:].mean()), paired_self=self_energy.tolist(), signed_cross=signed_cross.tolist())
        pair.require(not torch.cuda.is_initialized() and time.monotonic() - started <= LIMIT_SECONDS, 'Bounded CPU execution')
        pair.save(OUT / 'result.json', dict(status='COMPLETE_FIRST_SEAM_RIGHT_D3_SUPPORT', rows=rows, effects=effects,
            interaction=effects['factual']['cross_seam'] - effects['original']['cross_seam'],
            hypothesis_supported=all(row['cross_seam'] < 0 for row in effects.values()), seconds=round(time.monotonic() - started, 3),
            cells=6, full_model_calls=0, training_steps=0, quality_rows=0, label_reads=0, transfer_bytes=0,
            naturalness='UNKNOWN', coordination='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT / 'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic() - started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
