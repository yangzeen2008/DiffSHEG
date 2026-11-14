"""Attribute the observed first-warm-window wrist changes to FK centroid and spread."""
import os
import time

from assets import c010_e9_real_warm_history_left_d3_direction as prior


pair, med, joint, warm = prior.pair, prior.med, prior.joint, prior.warm
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '965dc010ab4135d5ccab2eb61f39d03bac442ed157080887c68276a11dc21a55'
OUT = ROOT / 'logs/c010_fm_e9_real_warm_history_wrist_direction_LOCAL_20261112_v1'
UNIT = 'C010_FM_E9_REAL_WARM_HISTORY_LEFT_WRIST_DIRECTION_SUPPORT'
CELLS = prior.prior.CELLS
LIMIT = 60


def summarize(positions, anchors, np):
    i, j = np.triu_indices(10, 1)
    components = []
    for xyz, anchor in zip(positions, anchors):
        early, late = xyz[:3], xyz[3:]
        c_early, c_late = early.mean(0), late.mean(0)
        gap = c_early - c_late
        spread = [float(np.square(part - center).sum()) for part, center in ((early, c_early), (late, c_late))]
        rms = float(np.sqrt(np.square(xyz[i] - xyz[j]).sum(-1).mean()))
        joint.support.require_close(45*rms**2, 10*sum(spread)+21*float(gap@ gap), 'Exact all-pair energy')
        pair.require(abs(rms-anchor) <= 2e-9, 'Bound v875 wrist RMS')
        components.append((rms, gap, spread, c_early, c_late))
    changes, deltas = [], []
    for before, after in zip(components, components[1:]):
        rms0, gap0, spread0, early0, late0 = before
        rms1, gap1, spread1, early1, late1 = after
        delta = gap1-gap0
        deltas.append(delta)
        denominator = 45*(rms0+rms1)
        radial = 42*float(gap0 @ delta)/denominator
        square = 21*float(delta @ delta)/denominator
        spread = [10*(b-a)/denominator for a,b in zip(spread0,spread1)]
        joint.support.require_close(radial+square+sum(spread), rms1-rms0, 'Signed RMS closure')
        changes.append(dict(rms_delta_cm=rms1-rms0, centroid_contribution_cm=radial+square,
                            radial_contribution_cm=radial, centroid_self_contribution_cm=square,
                            early_spread_contribution_cm=spread[0], late_spread_contribution_cm=spread[1],
                            centroid_absolute_share=abs(radial+square)/(abs(radial+square)+sum(map(abs,spread))),
                            early_centroid_shift_cm=(early1-early0).tolist(), late_centroid_shift_cm=(late1-late0).tolist(),
                            relative_shift_cm=delta.tolist()))
    a, b = deltas
    norms = np.linalg.norm(a)*np.linalg.norm(b)
    return dict(stages=changes, relative_shift_cosine=float(a @ b / norms) if norms else None)


def main():
    started = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Bound v876')
    state = joint.read(SOURCE)
    from assets import c010_e9_terminal_warm_window_owner as owner

    pair.require(state['next_single_unit'] == UNIT and pair.file_hash(CURRENT) == state['current_sha256']
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live entry with no model run')
    pair.read_bound(state['prior_stop'])
    pair.read_bound(state['numerical_stop'])
    states = {876: state}
    for version in range(875,832,-1):
        states[version] = med.bound_json(states[version+1]['source_state'])
    anchor = med.bound_json(states[875]['result'])
    info = pair.admission()
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, implementation_sha256=pair.file_hash(__file__),
        case=pair.CASE, cells=CELLS, bands=[[30,33],[33,40]], wrist_anchor_abs_tolerance_cm=2e-9,
        hypothesis='Both left wrist stages shrink the centroid gap with at least 75% absolute contribution, and the two gap shifts have cosine >= .75.',
        cpu_threads=1, limit_seconds=LIMIT, label_reads=0, model_calls=0, training_steps=0, transfer_bytes=0,
        stop='Failed capture identity, RMS closure, or budget. Preserve STOP.'))
    try:
        from utils import c010_arm_screen_metrics as metric

        deps = metric._dependencies()
        np = deps['np']
        _, _, right, _, receipt = warm.verified_inputs(info, states, np)
        base, own, _ = warm.prior.oracle.load_pair(info, pair.CASE, joint.support.SOURCE, states[833]['new_capture_barrier'],
                                                   med.current_run.factorial.OUT, states[837]['generation'], np)
        audit = med.bound_json(states[845]['partial_target_free'])
        pair.require(audit['capture'] == receipt, 'Original target-free capture')
        mean, std = [np.load(pair.read_bound(dict(path=row['path'],sha256=row['sha256'],
                     bytes=(ROOT/row['path']).stat().st_size)),allow_pickle=False).reshape(141) for row in audit['stats']]
        names = deps['names']
        skeleton = metric._source(med.bound_json(info['proposed_contract']['source_binding']), names, np)
        hands = [skeleton['joint_nodes'][names.index(name)] for name in ('LHand','RHand')]
        xyz = []
        for motion in (base, right, own):
            aa = (motion[30:40,:141].astype(np.float64)*np.maximum(std,.01)+mean).reshape(10,47,3)
            xyz.append(deps['fk'](aa,skeleton)[2][:,hands]*100)
        rows = {side:summarize([item[:,index] for item in xyz],
                              [anchor['rows'][cell]['wrist_rms_cm'][side] for cell in CELLS], np)
                for index,side in enumerate(('left','right'))}
        left = rows['left']
        pair.require(time.monotonic()-started <= LIMIT and not deps['torch'].cuda.is_initialized(), 'Bounded CPU FK')
        pair.save(OUT/'result.json', dict(status='COMPLETE_REAL_WARM_HISTORY_WRIST_DIRECTION_SUPPORT', rows=rows,
            primary_supported=all(row['centroid_contribution_cm'] < 0 and row['centroid_absolute_share'] >= .75
                                  for row in left['stages']) and left['relative_shift_cosine'] is not None and left['relative_shift_cosine'] >= .75,
            anchor_checks=6, seconds=round(time.monotonic()-started,3), quality_rows=0, label_reads=0, full_model_calls=0,
            training_steps=0, transfer_bytes=0, naturalness='UNKNOWN', coordination='UNKNOWN', contact='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc),seconds=round(time.monotonic()-started,3),retry=False))
        raise


if __name__=='__main__':
    main()
