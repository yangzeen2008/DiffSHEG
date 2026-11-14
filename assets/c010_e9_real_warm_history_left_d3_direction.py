"""Resolve the two observed history changes into local D3 vectors and projections."""
import math
import os
import time

from assets import c010_e9_real_warm_history_tradeoff_recover as prior


pair, med, joint, warm = prior.pair, prior.med, prior.joint, prior.warm
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '61aee29901d8d00b8d0501a51796489a402c79c6dd6d2dbf07b7bd4c517513b4'
OUT = ROOT / 'logs/c010_fm_e9_real_warm_history_left_d3_direction_LOCAL_20261112_v1'
UNIT = 'C010_FM_E9_REAL_WARM_HISTORY_LEFT_D3_DIRECTION_SUPPORT'
LIMIT = 60


def vectors(motion, stats, metric, deps):
    np, torch = deps['np'], deps['torch']
    norm = dict(mean_axis_angle=stats[0], std_axis_angle=stats[1], face_mean=np.zeros(51), face_std=np.ones(51))
    rotation, face = deps['physical'](torch.from_numpy(motion[None, 27:33].astype(np.float64)), **norm)
    return deps['temporal'](rotation, face, metric.DT)[0][2][0]


def summarize(baseline, right, own):
    def inner(a, b):
        return float((a*b).sum(-1).mean())

    first, second = right-baseline, own-right
    e1, e2 = inner(first, first), inner(second, second)
    cross = inner(first, second)
    p1, p2 = 2*inner(baseline, first), 2*inner(baseline, second)
    stage1 = inner(right, right)-inner(baseline, baseline)
    stage2 = inner(own, own)-inner(right, right)
    joint.support.require_close(e1+p1, stage1, 'First conditional energy')
    joint.support.require_close(e2+p2+2*cross, stage2, 'Second conditional energy')
    joint.support.require_close(e1+e2+p1+p2+2*cross, inner(own, own)-inner(baseline, baseline), 'Total energy')
    cosine = cross/math.sqrt(e1*e2) if e1 and e2 else None
    return dict(first_energy=e1, second_energy=e2, first_base_projection=p1, second_base_projection=p2,
                twice_response_inner=2*cross, cosine=cosine, first_effect=stage1, second_effect=stage2,
                second_parallel_energy_fraction=cosine**2 if cosine is not None else None)


def main():
    started = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    pair.require(pair.file_hash(SOURCE)==SOURCE_SHA, 'Bound v875')
    state = joint.read(SOURCE)
    from assets import c010_e9_terminal_warm_window_owner as owner

    pair.require(state['next_single_unit']==UNIT and pair.file_hash(CURRENT)==state['current_sha256']
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live entry and no active run')
    pair.read_bound(state['prior_stop'])
    pair.read_bound(state['numerical_stop'])
    anchor = med.bound_json(state['result'])
    states = {875:state}
    for version in range(874,832,-1):
        states[version] = med.bound_json(states[version+1]['source_state'])
    info = pair.admission()
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json',dict(unit=UNIT,source_sha256=SOURCE_SHA,implementation_sha256=pair.file_hash(__file__),
        case=pair.CASE,history_conditions=prior.CELLS,frames=[27,33],endpoints=[30,33],arms=['left_arm','right_arm'],
        hypothesis='In the left arm, adding the remaining history reinforces the right-only history response direction at all three seam endpoints, with cosine at least 0.75.',
        limit_seconds=LIMIT,cpu_threads=1,label_reads=0,model_calls=0,training_steps=0,transfer_bytes=0,
        stop='Failed capture identity, energy closure or time cap. Retain STOP.'))
    try:
        from utils import c010_arm_screen_metrics as metric

        deps = metric._dependencies()
        np = deps['np']
        _, _, right, _, receipt = warm.verified_inputs(info, states, np)
        base, own, _ = warm.prior.oracle.load_pair(info, pair.CASE, joint.support.SOURCE, states[833]['new_capture_barrier'],
                                                   med.current_run.factorial.OUT, states[837]['generation'], np)
        baseline = np.concatenate((own[:30],base[30:]),axis=0)
        motions = dict(zip(prior.CELLS,(baseline,right,own)))
        pair.require(all(np.array_equal(value[:30],own[:30]) and np.array_equal(value[:,141:],own[:,141:])
                         for value in motions.values()), 'Same retained prefix and expression')
        audit = med.bound_json(states[845]['partial_target_free'])
        pair.require(audit['capture']==receipt, 'Open audit binds exact right history')
        stats = [np.load(pair.read_bound(dict(path=row['path'],sha256=row['sha256'],bytes=(ROOT/row['path']).stat().st_size)),
                         allow_pickle=False).reshape(141) for row in audit['stats']]
        raw = {key:vectors(value,stats,metric,deps) for key,value in motions.items()}
        groups = deps['groups'](deps['names'])[0]
        rows = {}
        for group in ('left_arm','right_arm'):
            ids = list(groups[group])
            for cell, values in raw.items():
                measured = values[:,ids].square().sum(-1).mean(-1).tolist()
                expected = anchor['rows'][cell]['arms'][group]['d3_by_endpoint'][:3]
                for actual, old in zip(measured, expected):
                    joint.support.require_close(actual,old,'Exact v875 endpoint energy')
            rows[group] = {str(30+i):summarize(*(raw[cell][i,ids] for cell in prior.CELLS)) for i in range(3)}
        pair.require(time.monotonic()-started<=LIMIT and not deps['torch'].cuda.is_initialized(), 'Bounded CPU analysis')
        pair.save(OUT/'result.json',dict(status='COMPLETE_REAL_WARM_HISTORY_LEFT_D3_DIRECTION_SUPPORT',rows=rows,
            primary_supported=all(value['cosine'] is not None and value['cosine']>=.75 for value in rows['left_arm'].values()),
            anchor_checks=18,seconds=round(time.monotonic()-started,3),quality_rows=0,label_reads=0,full_model_calls=0,
            training_steps=0,transfer_bytes=0,naturalness='UNKNOWN',coordination='UNKNOWN',contact='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-started,3),retry=False))
        raise


if __name__=='__main__':
    main()
