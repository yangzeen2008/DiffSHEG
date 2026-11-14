"""Bound target errors of the frozen v995 wrist-coordinate witness."""

import os
from pathlib import Path
import time

from assets import c010_e9_right_history_next_wrist_ik_coordination_proxy_sensitivity as replay
from assets import c010_e9_right_history_next_wrist_ik_world_wrist_position_identification as position
from assets import c010_e9_right_history_world_wrist_seam_localization as world

pair, med, joint, admission = position.pair, position.med, position.joint, position.admission
ROOT, CURRENT = position.ROOT, position.CURRENT
SOURCE = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_pointwise_d3_amplitude_bound_LOCAL_20261113_v1/final_state.json'
SOURCE_SHA = 'd33a27c0695031cd33cc4defa684deaf792e71c9a24b2de136facfb82ba034ae'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_pointwise_d3_witness_target_cost_LOCAL_20261113_v2'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_POINTWISE_D3_WITNESS_TARGET_COST'
LIMIT = 45
ALLOWANCE = 1e-8


def position_bounds(tracks, costs, reference, edited, np):
    origin = tracks[0]
    rows = np.stack(tracks[1:]) - origin
    rhs = (costs[0] + np.square(rows).sum(axis=1) - np.asarray(costs[1:])) / 2
    u, s, vt = np.linalg.svd(rows, full_matrices=False)
    pair.require(np.linalg.matrix_rank(rows) == 5, 'Six scores give five independent projections')
    center = vt.T @ ((u.T @ rhs) / s)
    radius = np.sqrt(costs[0] - center @ center)
    delta = edited - reference
    free = delta - vt.T @ (vt @ delta)
    pair.require(np.linalg.norm(free) > 0 and np.isfinite(radius), 'Nonempty score sphere with free projection')
    values, errors = [], []
    for sign in (1, -1):
        target = origin + center + sign * radius * free / np.linalg.norm(free)
        error = max(abs(np.square(track - target).sum() - cost) for track, cost in zip(tracks, costs))
        pair.require(error <= ALLOWANCE, 'Score distances replay')
        values.append(float(np.square(edited - target).sum() - np.square(reference - target).sum()))
        errors.append(float(error))
    return dict(bounds=[values[0] - ALLOWANCE, values[1] + ALLOWANCE], rank=5, score_replay_max_cm2=max(errors))


def analyze(motions, witness, target_d3, published, warm_scores, skeleton, mean, std, metric, deps):
    np, fk = deps['np'], deps['fk']
    node = skeleton['joint_nodes'][deps['names'].index('RHand')]
    tracks = [fk((m[:, :141].astype(np.float64) * std + mean).reshape(60, 47, 3), skeleton)[2][:, node] * 100
              for m in motions]
    base, own, original, control, old = tracks
    edited = original.copy()
    frames = list(position.FRAMES)
    shifts = np.asarray(witness['witness_frame_shifts_cm'])
    pair.require(shifts.shape == (4, 3) and np.isfinite(shifts).all() and
                 np.linalg.norm(shifts, axis=1).max() <= .2, 'Frozen coordinate shifts')
    edited[frames] += shifts
    pair.require(np.array_equal(edited[:43],control[:43]) and np.array_equal(edited[47:],control[47:]),
                 'Only frozen wrist edit frames')
    supports = {order: {key: mask.numpy() for key, mask in deps['support']('cold_start', order)['masks'].items()}
                for order in (0, 3)}
    pi, ps = (supports[0][key] for key in ('interior','seam'))
    di, ds = (supports[3][key] for key in ('interior','seam'))
    pair.require((int(pi.sum()),int(ps.sum()),int(di.sum()),int(ds.sum())) == (57,3,48,9), 'Original score supports')
    derivative = [np.diff(p, n=3, axis=0) / (100 * metric.DT**3) for p in (control, old, edited)]
    pair.require(np.array_equal(edited[ps],control[ps]) and np.array_equal(derivative[2][ds],derivative[0][ds]),
                 'Unchanged seam positions and D3 vectors')
    local_delta = np.linalg.norm(derivative[2], axis=1) - np.linalg.norm(derivative[0], axis=1)
    pair.require(np.max(local_delta) <= 1e-9 and
                 np.allclose(local_delta[40:47], witness['witness_d3_norm_delta_m_s3'], rtol=0, atol=1e-9),
                 'Pointwise norm replay')
    d3 = world.compare(derivative[2][di],derivative[0][di],target_d3[1] * np.sqrt(48),np)
    d3['bounds'] = [d3['bounds'][0] - ALLOWANCE, d3['bounds'][1] + ALLOWANCE]
    old_d3 = world.compare(derivative[1][di],derivative[0][di],target_d3[1] * np.sqrt(48),np)['bounds']

    combined = np.concatenate((own[:30],base[30:]))
    baseline_history, own_history = original.copy(), original.copy()
    baseline_history[30:40], own_history[30:40] = base[30:40], own[30:40]
    references = [combined,own,base,original,baseline_history,own_history]
    packet = published['oracle_packet']
    costs = []
    for index, name in enumerate(('recovered','own','base','right_history','baseline_history','own_history')):
        scores = {}
        for region in ('full','interior','seam'):
            key = f'position_RMS_error_cm/{region}/RightHand'
            value = packet['world_hand_errors'][key]
            if index == 1:
                value += published['costs']['history_propagation']['world_hand_errors/'+key]
            elif index == 2:
                value -= published['costs']['fixed_history']['world_hand_errors/'+key]
            elif index >= 3:
                row = warm_scores[name]
                pair.require(row['target_sha256'] == packet['target_sha256'], 'Common score target')
                value = row['costs']['world_hand_errors/'+key]
            scores[region] = value**2
        pair.require(abs(60*scores['full']-57*scores['interior']-3*scores['seam']) < ALLOWANCE,
                     'Position score closure')
        costs.append(scores['interior'])
    p_ref = control[pi].ravel() / np.sqrt(57)
    vectors = [track[pi].ravel() / np.sqrt(57) for track in references]
    pos = position_bounds(vectors,costs,p_ref,edited[pi].ravel()/np.sqrt(57),np)
    old_pos = position_bounds(vectors,costs,p_ref,old[pi].ravel()/np.sqrt(57),np)
    amplitudes = {}
    for name, (lo,hi) in replay.WINDOWS.items():
        i,j = (k+lo for k in np.triu_indices(hi-lo,1))
        values = [np.linalg.norm(track[j]-track[i],axis=1) for track in (control,old,edited)]
        amplitudes[name] = [[float(np.sqrt(np.square(v).mean())),float(v.max())] for v in values]
        pair.require(np.allclose(amplitudes[name],witness['amplitude'][name],atol=1e-9,rtol=0), 'Amplitude and peak parity')
    return dict(case='04000/1234', d3_interior=d3, d3_full_bounds=[v*48/57 for v in d3['bounds']],
                position_interior=pos, position_full_bounds=[v*57/60 for v in pos['bounds']],
                v973_d3_interior=old_d3, v973_position_interior=old_pos['bounds'],
                amplitude=amplitudes, same_seams=True, d3_norm_delta=local_delta[40:47].tolist(),
                hypothesis_supported=bool(d3['bounds'][1] <= 0 and pos['bounds'][1] <= 0),
                physical_witness='UNKNOWN', actual_coordination='UNKNOWN', actual_contact='UNKNOWN')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(position.WARM_STATE) == position.WARM_SHA
                 and pair.file_hash(position.scores.SCORES) == position.scores.SCORE_SHA, 'Frozen source and score states')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), implementation=admission.digest(Path(__file__)),
        prior_stop=admission.digest(OUT.with_name(OUT.name[:-1]+'1')/'STOP.json'),
        case='04000/1234', frames=list(position.FRAMES), cpu_threads=1, limit_seconds=LIMIT, full_model_calls=0,
        training_steps=0, label_reads=0, transfer_bytes=0, hypothesis='Both target error upper bounds are nonpositive.',
        controls='One frozen v995 witness versus fourfold; v936 shared D3 target norm and six v983 shared target position distances.',
        allowances=ALLOWANCE, stop='Preserve claim and STOP on identity, closure, nonfinite value or wall-time failure.',
        recovery='Diagnose against existing public data with zero model or label fallback.'))
    try:
        versions = {995:state}
        for v in range(994,934,-1):
            versions[v] = med.bound_json(versions[v+1]['source_state'])
        witness = med.bound_json(state['result'])
        old_bounds = med.bound_json(versions[983]['result'])
        frozen = med.bound_json(versions[989]['result'])
        target = med.bound_json(versions[936]['result'])['rows']['right']['interior']['target_intervals_m_s3'][0]
        score_state = joint.read(position.scores.SCORES)
        published = med.bound_json(score_state['result'])['results']['04000']
        prev = versions[935]
        for _ in range(20):
            prev = med.bound_json(prev['source_state'])
        evidence = med.bound_json(prev['claim'])['evidence']
        states = {875:med.bound_json(evidence['history_tradeoff']['state'])}
        for v in range(874,832,-1):
            states[v] = med.bound_json(states[v+1]['source_state'])
        deps = metric._dependencies()
        np, torch = deps['np'], deps['torch']
        rng = torch.get_rng_state()
        info = pair.admission()
        _, _, original, _, receipt = position.warm.verified_inputs(info,states,np)
        base, own, _ = position.warm.prior.oracle.load_pair(info,pair.CASE,joint.support.SOURCE,
            states[833]['new_capture_barrier'],med.current_run.factorial.OUT,states[837]['generation'],np)
        saved = np.load(pair.read_bound(score_state['diagnostic_capture_bindings']['04000']),allow_pickle=False)
        pair.require(np.array_equal(saved,np.concatenate((own[:30],base[30:]))), 'Exact published baseline')
        warm_state = joint.read(position.WARM_STATE)
        warm_fixture = med.bound_json(med.bound_json(warm_state['source_state'])['result'])
        pair.require(warm_fixture['anchor_sha256'] == receipt['file_sha256'], 'Bound warm anchor')
        warm_scores = med.bound_json(warm_state['result'])['scores']
        audit = med.bound_json(replay.STATS)
        stats = [np.load(pair.read_bound(dict(path=row['path'],sha256=row['sha256'],
                    bytes=(ROOT/row['path']).stat().st_size)),allow_pickle=False).reshape(141) for row in audit['stats']]
        mean, std = stats[0], np.maximum(stats[1],.01)
        skeleton = metric._source(med.bound_json(info['proposed_contract']['source_binding']),deps['names'],np)
        old = np.load(pair.read_bound(state['sidecar_artifacts']['reference_float64.npy']),allow_pickle=False)
        control = replay.restore_fourfold(original,(mean,std),skeleton,deps)
        pair.require(pair.array_hash(old) == frozen['candidate_array_sha256'] and
                     pair.array_hash(control) == frozen['fourfold_array_sha256'], 'Both exact comparison arrays')
        result = analyze((base,own,original,control,old),witness,target,published,warm_scores,skeleton,mean,std,metric,deps)
        pair.require(np.allclose(result['v973_position_interior'],old_bounds['updated_bounds_cm2'],atol=2e-8,rtol=0),
                     'Exact v983 outer bound parity')
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng,torch.get_rng_state()),
                     'Bounded CPU-only replay')
        pair.save(OUT/'result.json',dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_POINTWISE_D3_WITNESS_TARGET_COST',
            **result,seconds=round(elapsed,3),full_model_calls=0,training_steps=0,label_reads=0,transfer_bytes=0,quality_rows=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-start,3),retry=False))
        raise


if __name__ == '__main__':
    main()
