"""Locate saved world-hand coordination costs along existing RK4 step ends.

No field calls, resampling, gradients, new candidate, or metric producer.
"""
import hashlib
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / 'logs/c010_e095_local_regressions_CPU_20261102'
STEP = ROOT / 'logs/c010_e095_step_accumulation_CPU_20261102'
DEFS = ROOT / 'logs/c010_e095_regional_jerk_20261102/region_definition_v1.json'
OUT = ROOT / 'logs/c010_e095_world_path_CPU_20261102'
MODELS = ('e9', 'control', 'low_lr')
HANDS = ('LeftHand', 'RightHand')
SPANS = [(0, 0, 10), (0, 10, 20), (0, 20, 30), (1, 20, 30), (2, 20, 30), (3, 20, 30)]


def read(p):
    return json.loads(Path(p).read_text('utf8'))


def binding(p):
    p = Path(p)
    return dict(path=str(p), bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def write(name, v):
    with (OUT / name).open('x', encoding='utf8') as f:
        json.dump(v, f, ensure_ascii=False, indent=2, allow_nan=False)


def main():
    assert not OUT.exists(), 'Exclusive saved-path world readout'
    OUT.mkdir()
    started = time.monotonic()
    oldplan = read(LOCAL / 'plan_v1.json')
    label_path = Path(oldplan['label_binding']['path'])
    inputs = [Path(__file__), STEP / 'actual_nodes_v1.npz', DEFS, LOCAL / 'plan_v1.json',
              LOCAL / 'world_positions_and_bones_v1.npz', LOCAL / 'world_bone_gram_v1.json',
              LOCAL / 'local_cells_v1.json', LOCAL / 'independent_readback_v1.json', label_path]
    write('plan_v1.json', dict(status='FROZEN_BEFORE_NEW_WORLD_PATH_GEOMETRY',
        inputs=[binding(p) for p in inputs], case=oldplan['case'], models=list(MODELS), hands=list(HANDS),
        spans=[dict(global_start=i*10, global_stop=(i+1)*10, window=w, local_start=a, local_stop=b)
               for i, (w, a, b) in enumerate(SPANS)],
        primary=dict(model='low_lr', hand='RightHand', global_span='40:50', window=2),
        reason='Already exposed endpoint world-amplitude regression and bone cancellation loss; no new confirmation selection',
        question='At which saved actual RK4 step ends does the world-energy diagonal/cross gap form?',
        definitions='Same fixed-zero-root/unmodeled-identity FK and unordered Euclidean pair energy; reuse prior Gram identity, no new objective',
        no_artificial_global_path='Only native10-frame within-window spans at intermediate steps; do not splice four partially denoised windows into a fake60-frame path',
        persistent_sign_definition='First node after which the endpoint energy-gap sign holds at every remaining node; descriptive only, no change-point inference',
        label_access=dict(preflight_structured_parses=1, main_structured_parses=1, audit_structured_parses=0,
                          same_previously_open_source_only=True, purpose='Preflight metadata then source skeleton; GT hand positions reused from saved NPZ',
                          no_new_label_sources=True, raw_hash_reads_separate=True),
        bounds=dict(CPU_seconds=120, RSS_bytes=1 << 30, output_bytes=16 << 20),
        new_model_calls=0, new_sampling=0, parameter_updates=0, new_metric_producer_calls=0,
        JEGAL_not_required_for_this_diagnostic=True, queued_actions=[]))
    import numpy as np
    import psutil
    from scipy.spatial.transform import Rotation
    assert read(LOCAL / 'independent_readback_v1.json')['status'] == 'PASS'
    label = read(label_path)  # One main parse; preflight metadata parse counted separately.
    source = label['source']
    del label  # No new supervision or model input is constructed.
    definitions = read(DEFS)
    mean = np.asarray(definitions['mean'])
    std = np.maximum(np.asarray(definitions['std']), .01)
    names = definitions['joint_names']
    assert source['model_joint_order'] == names
    nodes = np.load(STEP / 'actual_nodes_v1.npz', allow_pickle=False)
    grid = nodes['solver_grid']
    oldgeo = np.load(LOCAL / 'world_positions_and_bones_v1.npz', allow_pickle=False)
    oldgrams = read(LOCAL / 'world_bone_gram_v1.json')['records']
    paths = [next(x['nodes'] for x in oldgrams if x['hand'] == hand) for hand in HANDS]
    assert all(len(p) == 8 for p in paths)
    write('geometry_definition_v1.json', dict(source=source, mean=mean.tolist(), std=std.tolist(),
        joint_names=names, hand_paths=paths, basis=[[1,0,0],[0,0,-1],[0,1,0]],
        source_label_binding=oldplan['label_binding'], target_positions_source='Existing gt array from world_positions_and_bones_v1.npz'))
    # Small retained arrays contain only the two hand origins and their incoming
    # world-bone vectors, not a new motion candidate or artificial rollout.
    hand_positions = np.empty((3, 4, 51, 34, 2, 3))
    hand_bones = np.empty((3, 4, 51, 34, 2, 8, 3))
    C = np.asarray([[1.,0,0],[0,0,-1],[0,1.,0]])
    for mi, model in enumerate(MODELS):
        for w in range(4):
            x = nodes[model][w].astype(np.float64)
            aa = (x[..., :141] * std + mean).reshape(-1, 47, 3)
            rotation = Rotation.from_rotvec(aa.reshape(-1,3)).as_matrix().reshape(-1,47,3,3)
            local = np.broadcast_to(np.eye(3), (len(aa), len(source['nodes']), 3, 3)).copy()
            local[:, source['joint_nodes']] = rotation
            world = np.empty_like(local)
            pos = np.zeros((len(aa), len(source['nodes']), 3))
            bone = np.zeros_like(pos)
            for ni, node in enumerate(source['nodes']):
                parent = node['parent']
                if parent < 0:
                    world[:,ni] = local[:,ni]
                else:
                    world[:,ni] = world[:,parent] @ local[:,ni]
                    bone[:,ni] = np.einsum('tij,j->ti', world[:,parent], np.asarray(node['offset'])/100)
                    pos[:,ni] = pos[:,parent] + bone[:,ni]
            for hi, path in enumerate(paths):
                hand_positions[mi,w,:,:,hi] = (pos[:,path[-1]] @ C.T).reshape(51,34,3)
                hand_bones[mi,w,:,:,hi] = (bone[:,path] @ C.T).reshape(51,34,8,3)
            assert time.monotonic() - started < 120 and psutil.Process().memory_info().rss < 1 << 30
    gram = np.empty((3,6,51,2,8,8))
    energy = np.empty((3,6,51,2,3))  # diag, cross, total, all cm^2
    rows, endpoint_errors = [], []
    for mi, model in enumerate(MODELS):
        for si, (w,a,b) in enumerate(SPANS):
            for hi, hand in enumerate(HANDS):
                p = hand_positions[mi,w,:,a:b,hi]
                v = hand_bones[mi,w,:,a:b,hi]
                centered = v - v.mean(axis=1, keepdims=True)
                g = np.einsum('stix,stjx->sij', centered, centered)/10 * (20/9)*10000
                gram[mi,si,:,hi] = g
                diag = np.trace(g,axis1=1,axis2=2)
                total = g.sum(axis=(1,2))
                cross = total-diag
                direct = np.mean(np.sum((p-p.mean(axis=1,keepdims=True))**2,axis=-1),axis=1)*(20/9)*10000
                assert np.max(np.abs(total-direct)) < 1e-8
                energy[mi,si,:,hi] = np.stack((diag,cross,total),axis=-1)
                old = next(x for x in oldgrams if x['model']==model and x['hand']==hand and x['start']==si*10 and x['stop']==si*10+10)
                endpoint_errors.append(float(np.max(np.abs(g[-1]-np.asarray(old['gram'])))))
                assert endpoint_errors[-1] < 1e-8
                target = oldgeo['gt'][si*10:si*10+10, paths[hi][-1]]
                target_energy = float(np.mean(np.sum((target-target.mean(0))**2,axis=-1))*(20/9)*10000)
                for k in range(51):
                    rows.append(dict(model=model, global_start=si*10, global_stop=si*10+10, window=w,
                        hand=hand, node=k, solver_time=float(grid[k]), diagonal_cm2=float(diag[k]),
                        cross_cm2=float(cross[k]), pair_energy_cm2=float(total[k]), pair_RMS_cm=float(np.sqrt(max(total[k],0))),
                        fixed_GT_pair_RMS_cm=float(np.sqrt(target_energy)),
                        endpoint_error_only_interpretable_as_final_quality=(k==50)))
    summaries = []
    for mi, model in ((1,'control'), (2,'low_lr')):
        for si, (w,a,b) in enumerate(SPANS):
            for hi, hand in enumerate(HANDS):
                gap = energy[mi,si,:,hi] - energy[0,si,:,hi]
                sign = 1 if gap[-1,2] > 0 else -1 if gap[-1,2] < 0 else 0
                persistent = next((k for k in range(51) if np.all(gap[k:,2]*sign>0)),None) if sign else None
                chunks = [dict(first_step=a+1,last_step=b,delta_diagonal_cm2=float(gap[b,0]-gap[a,0]),
                               delta_cross_cm2=float(gap[b,1]-gap[a,1]),delta_total_cm2=float(gap[b,2]-gap[a,2]))
                          for a,b in ((0,10),(10,20),(20,30),(30,40),(40,50))]
                summaries.append(dict(model=model, global_start=si*10, global_stop=si*10+10, window=w, hand=hand,
                    initial_energy_gap_cm2=float(gap[0,2]), final_energy_gap_cm2=float(gap[-1,2]),
                    first_persistent_endpoint_sign_node=persistent,
                    maximum_gap_node=int(np.argmax(gap[:,2])),minimum_gap_node=int(np.argmin(gap[:,2])),
                    fixed_node_gaps=[dict(node=k,solver_time=float(grid[k]),diagonal_cm2=float(gap[k,0]),
                                         cross_cm2=float(gap[k,1]),total_cm2=float(gap[k,2])) for k in (0,10,20,30,40,50)],
                    all_five_step_chunks=chunks))
    primary = next(r for r in summaries if r['model']=='low_lr' and r['hand']=='RightHand' and r['global_start']==40)
    np.savez_compressed(OUT/'world_path_arrays_v1.npz', hand_positions=hand_positions, hand_bones=hand_bones,
                        gram=gram, energy=energy, solver_grid=grid)
    write('all1836_world_node_rows_v1.json', dict(records=rows))
    write('all24_gap_summaries_v1.json', dict(records=summaries))
    outcome = dict(status='COMPLETE_SAVED_WORLD_PATH_COORDINATION_LOCALIZATION_NOT_REPAIR',
        primary=primary, node_rows=len(rows), comparisons=len(summaries), original_endpoint_Gram_checks=len(endpoint_errors),
        endpoint_Gram_max_absolute_difference=max(endpoint_errors), structured_old_label_parses_this_turn=2,
        new_label_sources=0, new_model_calls=0, new_sampling=0, parameter_updates=0, new_metric_producer_calls=0,
        seconds=time.monotonic()-started, old_quality_STOP=True, queued_actions=[])
    write('world_path_result_v1.json', outcome)
    assert sum(p.stat().st_size for p in OUT.iterdir()) < 16 << 20
    print(json.dumps(outcome,ensure_ascii=False))


if __name__ == '__main__':
    main()
