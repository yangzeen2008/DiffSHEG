"""Resolve the left-wrist and left-arm responses by joint in the open 04000 captures."""
import itertools
import math
import os
import time

from assets import c010_e9_real_warm_left_wrist_ancestry as prior


pair, med, joint, warm = prior.pair, prior.med, prior.joint, prior.warm
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = 'd501ab03e2bd64262f74c0d4921148f9804becd2cc10c00b1fe46dbe488b6d25'
OUT = ROOT / 'logs/c010_fm_e9_real_warm_left_local_joint_LOCAL_20261112_v1'
UNIT = 'C010_FM_E9_REAL_WARM_LEFT_LOCAL_JOINT_SUPPORT'
JOINTS = ('LShoulder', 'LArm', 'LArm1')
STAGES = ('baseline_to_right', 'right_to_own')
LIMIT_SECONDS = 60


def analyze(before, after, skeleton, mean, std, metric, deps, anchor):
    np, torch, names = deps['np'], deps['torch'], deps['names']
    ids = [names.index(name) for name in JOINTS]
    left_ids = list(deps['groups'](names)[0]['left_arm'])
    nodes = [skeleton['joint_nodes'][names.index(name)] for name in ('LHand', 'RHand')]
    i, j = np.triu_indices(10, 1)
    normalization = dict(mean_axis_angle=mean, std_axis_angle=std, face_mean=np.zeros(51), face_std=np.ones(51))
    base = before[27:40].copy()

    def measure(motion):
        aa = (motion[3:, :141].astype(np.float64) * np.maximum(std, .01) + mean).reshape(10, 47, 3)
        wrist = deps['fk'](aa, skeleton)[2][:, nodes] * 100
        rms = np.sqrt(np.square(wrist[i]-wrist[j]).sum(-1).mean(0))
        rotation, face = deps['physical'](torch.from_numpy(motion[None].astype(np.float64)), **normalization)
        angular = deps['temporal'](rotation, face, metric.DT)[0]
        energy = angular[2][0, :3, left_ids].square().sum(-1).mean(-1)
        return wrist, dict(left_wrist_rms_cm=float(rms[0]), cross_seam_d3=float(energy.mean()),
                           d3_endpoints=energy.tolist())

    rows = {}
    baseline_wrist, rows[0] = measure(base)
    for bits in range(1, 8):
        motion = base.copy()
        for slot, index in enumerate(ids):
            if bits & (1 << slot):
                dims = slice(3*index, 3*index+3)
                motion[3:, dims] = after[30:40, dims]
        wrist, rows[bits] = measure(motion)
        pair.require(np.array_equal(wrist[:, 1], baseline_wrist[:, 1]) and np.array_equal(motion[:3], base[:3])
                     and np.array_equal(motion[:, 141:], base[:, 141:]), 'Held right wrist, prefix and expression')
    for bits, label in ((0, 'baseline'), (7, 'local')):
        joint.support.require_close(rows[bits]['left_wrist_rms_cm'], anchor['rows'][label]['rms_cm'][0], 'v878 left wrist')
        joint.support.require_close(rows[bits]['cross_seam_d3'], anchor['rows'][label]['left_cross_seam_d3'], 'v878 D3')

    # Average each joint's marginal change over all orders so RMS interactions are retained.
    attribution = {name:dict(left_wrist_rms_cm=0., cross_seam_d3=0.) for name in JOINTS}
    for order in itertools.permutations(range(3)):
        bits = 0
        for slot in order:
            expanded = bits | (1 << slot)
            for field in attribution[JOINTS[slot]]:
                attribution[JOINTS[slot]][field] += (rows[expanded][field]-rows[bits][field])/math.factorial(3)
            bits = expanded
    deltas = {field:rows[7][field]-rows[0][field] for field in attribution[JOINTS[0]]}
    for field, total in deltas.items():
        joint.support.require_close(sum(row[field] for row in attribution.values()), total, 'Joint contribution closure')
    joint.support.require_close(sum(rows[1 << slot]['cross_seam_d3']-rows[0]['cross_seam_d3'] for slot in range(3)),
                                deltas['cross_seam_d3'], 'Local D3 adds across joints')
    wrist_joint = min(JOINTS, key=lambda name:attribution[name]['left_wrist_rms_cm'])
    d3_joint = max(JOINTS, key=lambda name:attribution[name]['cross_seam_d3'])
    return dict(rows={str(bits):row for bits,row in rows.items()}, attribution=attribution, total=deltas,
                dominant_wrist_joint=wrist_joint, dominant_d3_joint=d3_joint,
                wrist_fraction=attribution[wrist_joint]['left_wrist_rms_cm']/deltas['left_wrist_rms_cm'],
                d3_fraction=attribution[d3_joint]['cross_seam_d3']/deltas['cross_seam_d3'])


def main():
    started = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Bound v878')
    source = joint.read(SOURCE)
    from assets import c010_e9_terminal_warm_window_owner as owner

    pair.require(source['next_single_unit'] == UNIT and pair.file_hash(CURRENT) == source['current_sha256']
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live entry with no active run')
    pair.read_bound(source['prior_stop'])
    reference = med.bound_json(source['result'])['rows']
    states = {878:source}
    for version in range(877, 832, -1):
        states[version] = med.bound_json(states[version+1]['source_state'])
    info = pair.admission()
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, implementation_sha256=pair.file_hash(__file__),
        case=pair.CASE, stages=STAGES, joints=JOINTS, frames=[30,40], fixed_spine=True, cells=16,
        hypothesis='One same joint accounts for at least half of both the local-chain wrist RMS decrease and cross-seam D3 increase in both contrasts.',
        cpu_threads=1, limit_seconds=LIMIT_SECONDS, label_reads=0, full_model_calls=0, training_steps=0,
        stop='Failed binding, invariance, or time limit. Retain STOP.', recovery='Publish only both complete factorials.'))
    try:
        from utils import c010_arm_screen_metrics as metric

        deps = metric._dependencies()
        np = deps['np']
        _, _, right, _, receipt = warm.verified_inputs(info, states, np)
        base, own, _ = warm.prior.oracle.load_pair(info, pair.CASE, joint.support.SOURCE, states[833]['new_capture_barrier'],
                                                   med.current_run.factorial.OUT, states[837]['generation'], np)
        control = np.concatenate((own[:30],base[30:]), axis=0)
        pair.require(np.array_equal(right[:30], own[:30]) and np.array_equal(right[:,141:], own[:,141:])
                     and np.array_equal(control[:,141:], own[:,141:]), 'Same factual prefix and expression')
        audit = med.bound_json(states[845]['partial_target_free'])
        pair.require(audit['capture'] == receipt, 'Exact open right-history audit')
        mean, std = [np.load(pair.read_bound(dict(path=row['path'],sha256=row['sha256'],bytes=(ROOT/row['path']).stat().st_size)),
                             allow_pickle=False).reshape(141) for row in audit['stats']]
        skeleton = metric._source(med.bound_json(info['proposed_contract']['source_binding']), deps['names'], np)
        rows = {stage:analyze(before,after,skeleton,mean,std,metric,deps,reference[stage])
                for stage,before,after in zip(STAGES,(control,right),(right,own))}
        leading = {row[key] for row in rows.values() for key in ('dominant_wrist_joint','dominant_d3_joint')}
        passed = len(leading) == 1 and all(min(row['wrist_fraction'],row['d3_fraction']) >= .5 for row in rows.values())
        pair.require(time.monotonic()-started <= LIMIT_SECONDS and not deps['torch'].cuda.is_initialized(), 'Bounded CPU diagnostics')
        pair.save(OUT/'result.json', dict(status='COMPLETE_REAL_WARM_LEFT_LOCAL_JOINT_SUPPORT', rows=rows,
            primary_supported=passed, factorial_cells=16, seconds=round(time.monotonic()-started,3), quality_rows=0,
            label_reads=0, full_model_calls=0, training_steps=0, transfer_bytes=0,
            naturalness='UNKNOWN', coordination='UNKNOWN', contact='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc),seconds=round(time.monotonic()-started,3),retry=False))
        raise


if __name__ == '__main__':
    main()
