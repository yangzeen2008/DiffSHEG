# -*- coding: utf-8 -*-
"""CPU attribution for the already exposed first trial; no model or rendering."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
import psutil
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs/c010_temporal_motion_attribution_20261021'
FIRST = 'logs/c010_first_manifest_trial_20261021'
OLD = 'logs/c010_existing_pairing_readiness_retry1_20261021'
C = np.array([[1., 0, 0], [0, 0, -1.], [0, 1., 0]])
START = time.monotonic()


def read(path):
    return json.loads((ROOT / path).read_text('utf8'))


def bind(path):
    p = ROOT / path
    return dict(path=path, bytes=p.stat().st_size,
                sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def check(binding):
    assert bind(binding['path']) == binding, binding['path']


def save(name, data):
    with (OUT / name).open('x', encoding='utf8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def budget():
    assert time.monotonic() - START < 60 and not (OUT / 'STOP.json').exists()
    assert psutil.Process().memory_info().rss < 512 << 20


def metric(points):
    assert points.shape == (60, 3) and np.isfinite(points).all()
    d = np.diff(points, axis=0)
    step = np.linalg.norm(d, axis=1)
    cosine = np.sum(d[:-1] * d[1:], axis=1) / np.maximum(step[:-1] * step[1:], 1e-30)
    eligible = (step[:-1] > .01) & (step[1:] > .01)
    # Index 29 is frame30 -> frame31, etc. These are the committed-window seams.
    seam = np.isin(np.arange(59), [29, 39, 49])
    return dict(median_step_m=float(np.median(step)), max_step_m=float(step.max()),
                median_speed_m_s=float(np.median(step) * 15),
                max_speed_m_s=float(step.max() * 15),
                path_length_m=float(step.sum()), net_displacement_m=float(np.linalg.norm(points[-1] - points[0])),
                reversals_over_90deg_both_steps_over_1cm=int(((cosine < 0) & eligible).sum()),
                eligible_pairs=int(eligible.sum()), consecutive_step_pairs=58,
                steps_over_10cm=int((step > .1).sum()),
                seam_step_m=step[seam].tolist(), off_seam_max_step_m=float(step[~seam].max()),
                off_seam_median_step_m=float(np.median(step[~seam])),
                rms_acceleration_m_s2=float(np.sqrt(np.mean(np.sum(np.diff(d, axis=0)**2, axis=1))) * 15**2))


def fk(aa, source):
    nodes = source['nodes']
    local = np.tile(np.eye(3), (60, len(nodes), 1, 1))
    local[:, source['joint_nodes']] = Rotation.from_rotvec(aa.reshape(-1, 3)).as_matrix().reshape(60, 47, 3, 3)
    world = np.empty_like(local)
    positions = np.zeros((60, len(nodes), 3))
    for i, node in enumerate(nodes):
        parent = node['parent']
        assert parent < i
        if parent < 0:
            world[:, i] = local[:, i]
        else:
            world[:, i] = world[:, parent] @ local[:, i]
            positions[:, i] = positions[:, parent] + np.einsum('tij,j->ti', world[:, parent], np.asarray(node['offset']) / 100.)
    return local, C @ world @ C.T, positions @ C.T


def main():
    assert not OUT.exists()
    assert psutil.virtual_memory().available > 512 << 20
    plan = read(FIRST + '/render_plan_v1.json')
    check(plan['integration_plan_binding']); check(plan['geometry_inputs_binding'])
    integration = read(plan['integration_plan_binding']['path'])
    old = read(OLD + '/CPU_plan_v1.json')
    receipt = read(FIRST + '/render_receipt_v1.json')
    assert receipt['trial_id'] == plan['trial_id'] and plan['source_index'] == 0
    assert receipt['frames'] == 60 and receipt['fps'] == 15
    source = integration['sources'][0]
    indices = {node['name']: i for i, node in enumerate(source['nodes'])}
    check(old['stats_binding'])
    inputs = [bind('assets/diagnose_c010_temporal_motion_v1.py'), bind(FIRST + '/render_plan_v1.json'),
              bind(FIRST + '/render_receipt_v1.json'), plan['integration_plan_binding'],
              plan['geometry_inputs_binding'], old['stats_binding'], bind(OLD + '/CPU_plan_v1.json')]
    with np.load(ROOT / old['stats_binding']['path'], allow_pickle=False) as z:
        mean = z['aa_mean'].astype(float); std = np.maximum(z['aa_std'].astype(float), .01)
        gt = z['gt_normalized'][0, :60, :141].astype(float)
    with np.load(ROOT / plan['geometry_inputs_binding']['path'], allow_pickle=False) as z:
        quats = z['quaternions'].copy()
    OUT.mkdir()
    save('plan_v1.json', dict(trial_id=plan['trial_id'], recipe=plan['recipe'], source_index=0,
         frames=60, fps=15, CPU_seconds=60, RSS_limit_bytes=512 << 20,
         comparison='Existing two generated gestures versus same exposed source GT on identical fixed-root original skeleton.',
         source_geometry='BVH offsets in centimetres converted to metres; unmodeled rotations identity; root fixed for all.',
         reversal_rule='Consecutive displacement angle >90deg with both lengths >1cm; descriptive only, not a validated quality threshold.',
         no_models=True, no_training=True, no_render=True, no_holdout=True))
    analyses = []; trajectories = {}; rotation_rows = []; parity = []
    observed = {'Head': 'Bip01 Head', 'LeftHand': 'Bip01 L Hand', 'RightHand': 'Bip01 R Hand'}
    sequences = [('reference_GT', gt, None, None)]
    for side in ('left', 'right'):
        gi = plan['alternatives'][side]['gesture_index']; g = integration['gestures'][gi]
        assert g['source_index'] == 0 and g['recipe'] == plan['recipe']
        capture = next(r for r in old['captures'] if r['recipe'] == g['recipe'] and r['seed'] == g['seed'])
        check(capture['binding']); inputs.append(capture['binding'])
        with np.load(ROOT / capture['binding']['path'], allow_pickle=False) as z:
            a = z['committed'][0, :, :141].astype(float)
        sequences.append((side, a, gi, g['seed']))
    for label, normalized, gi, seed in sequences:
        budget()
        aa = (normalized * std + mean).reshape(60, 47, 3)
        local, world, positions = fk(aa, source)
        if gi is not None:
            expected = Rotation.from_quat(np.roll(quats[gi], -1, axis=-1).reshape(-1, 4)).as_matrix().reshape(world.shape)
            error = float(np.max(np.abs(expected - world)))
            assert error < 1e-10, error
            parity.append(dict(side=label, max_rotation_matrix_error=error, tolerance=1e-10))
        for name, target in observed.items():
            i = indices[name]; p = positions[:, i]
            trajectories[label + '_' + name] = p
            analyses.append(dict(sequence=label, space='original_fixed_root_FK', joint=name, seed=seed, **metric(p)))
            if gi is not None:
                ordered = sorted((r for r in receipt['head_hand_observations'] if r['side'] == label), key=lambda r:r['frame'])
                assert [r['frame'] for r in ordered] == list(range(1,61))
                display = np.array([r['head_and_hands'][target] for r in ordered])
                trajectories[label + '_display_' + name] = display
                analyses.append(dict(sequence=label, space='rendered_retargeted_rig', joint=name, seed=seed, **metric(display)))
        for name in ('Spine', 'Neck', 'Head', 'LeftArm', 'LeftForeArm', 'LeftHand', 'RightArm', 'RightForeArm', 'RightHand'):
            i = indices[name]
            for space, matrices in (('local_rotation', local[:, i]), ('global_rotation', world[:, i])):
                rot = Rotation.from_matrix(matrices)
                steps = np.rad2deg((rot[:-1].inv() * rot[1:]).magnitude())
                rotation_rows.append(dict(sequence=label, joint=name, space=space,
                    median_step_degrees=float(np.median(steps)), max_step_degrees=float(steps.max()),
                    steps_over_30deg=int((steps > 30).sum()), sample_steps=59))
    for b in inputs: check(b)
    with (OUT / 'trajectories_v1.npz').open('xb') as f: np.savez(f, **trajectories)
    save('result_v1.json', dict(status='PASS_EXISTING_DATA_ATTRIBUTION', trial_id=plan['trial_id'],
         input_bindings=inputs, geometry_quaternion_parity=parity, position_metrics=analyses,
         angular_metrics=rotation_rows, output_binding=bind(OUT.relative_to(ROOT).as_posix() + '/trajectories_v1.npz'),
         limitations=['One exposed source and one recipe; no generalization or validated quality cutoff.',
                     'Fixed-root source FK is a diagnostic reconstruction, not full original reference root motion.',
                     'Different skeleton lengths and segment counts prevent interpreting displacement ratios as causal percentages.',
                     'No display smoothing or speed change; no quality repair or new human judgement established.'],
         elapsed_seconds=time.monotonic()-START, RSS_bytes=psutil.Process().memory_info().rss,
         new_model_calls=0,new_updates=0,render_calls=0,ratings=0,inputs_unchanged=True))
    print(json.dumps(dict(status='PASS_EXISTING_DATA_ATTRIBUTION', position_metrics=analyses,
                          parity=parity, elapsed_seconds=time.monotonic()-START)))


if __name__ == '__main__':
    main()
