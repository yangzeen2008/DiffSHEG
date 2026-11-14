"""Bounded, model-free audit of the E9 training/rollout contract and saved histories."""
from pathlib import Path
import ast
import hashlib
import json
import sys
import time
import zipfile

import numpy as np
import psutil
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs/c010_training_rollout_gap_20261022'
HIST = 'bvh_output/root_motion_validation/principal_v5_temporalA/full_cache_lr_pair_v1'
LOC = 'logs/c010_reported_motion_localization_20261022'
SEEDS = (144123, 244123)
BOUNDARIES = (30, 40, 50)
ARM_NAMES = ('RShoulder', 'RArm', 'RArm1', 'RHand', 'LShoulder', 'LArm', 'LArm1', 'LHand')


def read(path):
    return json.loads((ROOT / path).read_text('utf-8'))


def binding(path):
    p = Path(path)
    p = p if p.is_absolute() else ROOT / p
    raw = p.read_bytes()
    return dict(path=p.relative_to(ROOT).as_posix(), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def save(name, data):
    with (OUT / name).open('x', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x), dtype=np.float64)))


def angle_error(a, b):
    a, b = np.broadcast_arrays(a, b)
    return np.rad2deg((Rotation.from_rotvec(a.reshape(-1, 3)).inv() *
                      Rotation.from_rotvec(b.reshape(-1, 3))).magnitude()).reshape(a.shape[:-1])


def increments(a):
    r = Rotation.from_rotvec(a.reshape(-1, 3)).as_matrix().reshape(*a.shape[:-1], 3, 3)
    relative = r[:-1].swapaxes(-1, -2) @ r[1:]
    return Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec().reshape(len(a)-1, 47, 3)


def excerpt(text, node):
    return dict(first_line=node.lineno, last_line=node.end_lineno,
                source='\n'.join(text.splitlines()[node.lineno-1:node.end_lineno]))


def main():
    began = time.monotonic()
    assert not OUT.exists(), 'Versioned output already exists; never overwrite.'
    protocol = read(HIST + '/protocol.json')
    report = read(HIST + '/report.json')
    cfg = read(HIST + '/config.json')
    localization = read(LOC + '/result_v1.json')
    card_path = 'logs/e170_solver_expansion_preparation_20261011/expanded6_cpu_bank_v1/data_card_v1.json'
    card = read(card_path)
    # Bind only already-exposed source inputs and the frozen producer evidence.
    archived_bindings = {b['path']: b for b in localization['input_bindings']}
    bank_paths = [g['input_bank']['path'] for g in card['groups']]
    output_paths = [
        'bvh_output/official_diffsheg/e9_batch4_quality_first_v1/runtime/normalized_outputs.npz',
        'bvh_output/official_diffsheg/e9_solver_closed_loop_quality_first_v2/runtime/normalized_outputs.npz',
    ]
    paths = [HIST + '/' + p for p in ('protocol.json', 'report.json', 'config.json', 'source_snapshot.zip')]
    paths += [card_path, LOC + '/result_v1.json', localization['array_binding']['path'],
              LOC + '/runtime_contract_readback_v1.json',
              'logs/c010_boundary_repair_feasibility_20261022/result_v1.json',
              'assets/e9_solver_comparison_contract.py', 'assets/run_e9_solver_comparison.py',
              'models/flow_matching.py', 'trainers/ddpm_beat_trainer.py',
              'utils/prefix_conditioning.py', 'utils/temporal_training.py',
              'article/thesis_draft.md', 'article/experiment_results.md',
              'logs/c010_coordination_pretest_protocol_retry1_20261021/protocol_v1.json']
    paths += bank_paths + output_paths
    paths += [Path(__file__).relative_to(ROOT).as_posix()]
    inputs = [binding(p) for p in dict.fromkeys(paths)]
    for b in inputs:
        if b['path'] in archived_bindings:
            assert b == archived_bindings[b['path']], b['path']
    assert binding(localization['array_binding']['path']) == localization['array_binding']
    endpoint = report['endpoints']['control']
    assert endpoint['model_sha256'] == '47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5'
    assert report['source_unchanged'] is True
    assert cfg['overlap_len'] == 0 and cfg['fm_prefix_frames'] == 20
    assert cfg['fm_future_lookahead_frames'] == 4 and cfg['stride'] == 10 and cfg['n_poses'] == 34
    assert cfg['fm_prefix_context_noise_std'] == .02 and cfg['fm_prefix_unconditional_prob'] == .2
    OUT.mkdir()
    save('execution_plan_v1.json', dict(
        status='FROZEN_BEFORE_ARRAY_METRICS', input_bindings=inputs,
        scope='Same two exposed sources, one speaker, four tracks, first four windows only. No candidate generation or new model calls.',
        measurements=['12 conditional20-frame histories: normalized discrepancy, physical SO3 discrepancy and temporal increment discrepancy',
                      '64 fixed IID training-context perturbation draws per saved history, seed220226, standard deviation.02 in normalized axis-angle coordinates',
                      'Derivative masks at orders1/2/3 and actual19-to20 boundary; retain first-window interior metrics separately',
                      'Source snapshot hash and actual E9 producer feed call, loss dependency and sequential-prefix option scope'],
        interpretation='GT discrepancy characterizes context distribution, not uniquely correct expressive motion. Noise calibration is no acceptance threshold. No matched single-pass or ODE causal intervention is available for these four tracks.',
        CPU_seconds=180, RSS_limit_bytes=1073741824, STOP_file='STOP.json',
        new_model_calls=0, new_updates=0, GPU_calls=0, weights_loaded=0, new_render_calls=0))
    peak = 0

    def budget():
        nonlocal peak
        peak = max(peak, psutil.Process().memory_info().rss)
        assert time.monotonic() - began < 180 and peak < 1073741824
        assert not (OUT / 'STOP.json').exists()

    # Read archived source as text/AST; never import or execute training code.
    members = ['assets/run_v5_full_cache_lr_pair.py', 'trainers/ddpm_beat_trainer.py',
               'models/flow_matching.py', 'utils/prefix_conditioning.py',
               'utils/temporal_training.py', 'datasets/beat_bvh_layout.py']
    source, snapshots = {}, {}
    with zipfile.ZipFile(ROOT / HIST / 'source_snapshot.zip') as z:
        for p in members:
            raw = z.read(p)
            assert hashlib.sha256(raw).hexdigest() == protocol['source_hashes'][p], p
            source[p] = raw.decode('utf-8-sig')
            snapshots[p] = dict(sha256=hashlib.sha256(raw).hexdigest(),
                current_file_same_hash=binding(p)['sha256'] == hashlib.sha256(raw).hexdigest())
    trees = {p: ast.parse(s) for p, s in source.items()}
    functions = {p: {n.name: n for n in ast.walk(t) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
                 for p, t in trees.items()}
    ep = 'assets/run_v5_full_cache_lr_pair.py'
    feed = ast.get_source_segment(source[ep], functions[ep]['feed'])
    assert 'inpaint_dict={}' in feed and 'trainer.forward' in feed
    tp = 'trainers/ddpm_beat_trainer.py'
    forward = ast.get_source_segment(source[tp], functions[tp]['forward'])
    assert 'if not model_y:' in forward and 'make_training_prefix_condition(' in forward
    backward = ast.get_source_segment(source[tp], functions[tp]['backward_G'])
    for term in ('vel_rec', 'acc_rec', 'jerk_rec'):
        assert f'self.final_loss += self.loss_{term}' in backward
    assert 'self.fake_x0' in backward and "self.fake_x0 = output['pred_x0']" in forward
    mp = 'models/flow_matching.py'
    loss = ast.get_source_segment(source[mp], functions[mp]['training_losses'])
    assert 'x0_pred = xt - t_expand * model_output' in loss
    assert 'sample_with_inpaint' not in loss and 'model_output = model(' in loss
    prefix = source['utils/prefix_conditioning.py']
    assert 'context = torch.where(mask, motion + noise, motion)' in prefix
    sequential_reads = []
    for n in ast.walk(trees[tp]):
        if isinstance(n, ast.Constant) and n.value == 'sequential_prefix_source':
            owners = [f for f in functions[tp].values() if f.lineno <= n.lineno <= f.end_lineno]
            sequential_reads.append(dict(line=n.lineno, function=min(owners, key=lambda f:f.end_lineno-f.lineno).name))
    assert sequential_reads and all(r['function'] == 'test' for r in sequential_reads)
    layouts = trees['datasets/beat_bvh_layout.py']
    assignment = next(n for n in layouts.body if isinstance(n, ast.Assign) and
                      any(isinstance(t, ast.Name) and t.id == 'CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets))
    names = ast.literal_eval(assignment.value)
    arms = [names.index(n) for n in ARM_NAMES]
    selected_functions = {ep: ['feed'], tp: ['forward', 'backward_G', 'test'],
                          mp: ['training_losses', 'sample_with_inpaint'],
                          'utils/prefix_conditioning.py': ['make_training_prefix_condition', 'future_derivative_mask', 'anchor_known_prefix']}
    save('historical_source_evidence_v1.json', dict(
        status='ARCHIVE_MEMBERS_HASH_MATCH_ORIGINAL_E9_PRODUCER_PROTOCOL',
        endpoint_receipt=endpoint, source_bindings=snapshots,
        sequential_prefix_source_read_sites=sequential_reads,
        excerpts={p:{n:excerpt(source[p], functions[p][n]) for n in ns} for p,ns in selected_functions.items()},
        boundary='Original E9 control continuation is bound by its producer receipt and frozen source; this audit did not reload weights or independently replay historical training.'))

    # Algebraic mirror of the frozen endpoint-free mask, with an independent enumeration.
    mask_checks = []
    for conditional in (False, True):
        known = np.arange(34) < (20 if conditional else 0)
        for order in (1, 2, 3):
            mirrored = ~known[order:]
            enumerated = np.array([not known[start+order] for start in range(34-order)])
            np.testing.assert_array_equal(mirrored, enumerated)
            crossing = [i for i in range(34-order) if i < 20 <= i+order]
            assert not conditional or all(mirrored[i] for i in crossing)
            mask_checks.append(dict(conditional=conditional, order=order,
                selected_count=int(mirrored.sum()), selected_starts=np.flatnonzero(mirrored).tolist(),
                crossing_19_to20_starts=crossing, crossing_all_selected=bool(mirrored[crossing].all())))
    save('mask_support_readback_v1.json', dict(
        status='NUMPY_ALGEBRAIC_MIRROR_ENUMERATION_PASS_NOT_TORCH_EXECUTION', checks=mask_checks,
        boundary='Conditional masks select all14 derivatives ending in generated frames at each order, including the seam. Soft supervision is not a hard continuity guarantee.'))

    rng = np.random.default_rng(220226)
    rows, first_windows = [], []
    for group_index, group in enumerate(card['groups']):
        si = (3, 5)[group_index]
        clip = card['clips'][si]
        assert clip['historical_group'] == group['group']
        bi = clip['historical_batch_position']
        with np.load(ROOT / bank_paths[group_index], allow_pickle=False) as z:
            target = z['target'][bi, :4, :,:141].astype(float)
            mean, std = z['aa_mean'].astype(float), z['aa_std'].astype(float)
        assert np.min(std) >= .01 - 1e-8
        with np.load(ROOT / output_paths[group_index], allow_pickle=False) as z:
            predictions = z['step_50'][:, bi, :4, :, :141].astype(float)
        for seed_index, seed in enumerate(SEEDS):
            windows = predictions[seed_index]
            label = f's{si}_E9_{seed}'
            with np.load(ROOT / localization['array_binding']['path'], allow_pickle=False) as z:
                saved = z[label + '_axis_angle']
                points, gtpoints = z[label + '_positions'], z[f's{si}_GT_None_positions']
            joined = np.concatenate([windows[0, :30]] + [w[20:30] for w in windows[1:]])
            np.testing.assert_array_equal((joined * std + mean).reshape(60, 47, 3), saved)
            # Unconditional first30 frames never cross a rolling handoff.
            acc = np.diff(points[:30, 1:], n=2, axis=0)*15**2
            gtacc = np.diff(gtpoints[:30, 1:], n=2, axis=0)*15**2
            first_windows.append(dict(source_index=si, seed=seed, frame_indices0=[0,29],
                left_hand_acceleration_GT_ratio=rms(acc[:,0])/rms(gtacc[:,0]),
                right_hand_acceleration_GT_ratio=rms(acc[:,1])/rms(gtacc[:,1]),
                interpretation='No cross-window history in this segment; GT is a reference, not a unique correct gesture.'))
            for wi, b in enumerate(BOUNDARIES, 1):
                budget()
                history, truth = windows[wi, :20], target[wi, :20]
                np.testing.assert_array_equal(history, windows[wi-1, 10:30])
                h = (history*std+mean).reshape(20,47,3)
                g = (truth*std+mean).reshape(20,47,3)
                error = (history-truth).reshape(20,47,3)
                pose = angle_error(h,g)
                perturbations = rng.normal(0.,.02,(64,20,141))*std
                noisy = g[None] + perturbations.reshape(64,20,47,3)
                calibration = angle_error(noisy,g[None])
                centered = error-error.mean(axis=0,keepdims=True)
                velocity_error = np.rad2deg(increments(h)-increments(g))*15
                # Full history errors may contain legitimate alternative gestures; describe only.
                rows.append(dict(source_index=si, seed=seed, window_index=wi,
                    boundary_destination_frame0=b, known_history_exact=True,
                    all_joint_SO3_GT_RMS_deg=rms(pose), arm_SO3_GT_RMS_deg=rms(pose[:,arms]),
                    arm_normalized_coordinate_GT_RMS=rms(error[:,arms]),
                    arm_normalized_coordinate_RMS_over_nominal_context_std=rms(error[:,arms])/.02,
                    arm_time_centered_normalized_error_RMS=rms(centered[:,arms]),
                    arm_increment_vector_error_RMS_deg_s=rms(velocity_error[:,arms]),
                    noise_calibration_arm_SO3_RMS_deg=rms(calibration[:,:,arms]),
                    noise_calibration_all_joint_SO3_RMS_deg=rms(calibration),
                    arm_SO3_GT_RMS_over_noise_calibration=rms(pose[:,arms])/rms(calibration[:,:,arms]),
                    nominal_training_context_std=.02, calibration_draws=64))
    assert len(rows) == 12 and len(first_windows) == 4
    budget()
    for b in inputs:
        assert binding(b['path']) == b, b['path']
    assert not any(n in sys.modules for n in ('torch','bpy','models','trainers'))
    result = dict(status='SAVED_HISTORY_AND_ARCHIVED_TRAINING_CONTRACT_AUDIT_COMPLETE',
        input_bindings=inputs, history_rows=rows, unconditional_first_window=first_windows,
        ranges={k:[min(r[k] for r in rows),max(r[k] for r in rows)] for k in (
            'arm_SO3_GT_RMS_deg','noise_calibration_arm_SO3_RMS_deg',
            'arm_SO3_GT_RMS_over_noise_calibration','arm_normalized_coordinate_RMS_over_nominal_context_std',
            'arm_time_centered_normalized_error_RMS','arm_increment_vector_error_RMS_deg_s')},
        established=['Original E9 producer feeds empty inpaint dictionary; training constructs GT-prefix mixture with .02 IID normalized context noise.',
                     'sequential_prefix_source predicted is read by test, not the E9 training feed.',
                     'Velocity/acceleration/jerk terms enter final loss; endpoint-free masks include the actual19-to20 boundary.',
                     'Temporal objectives depend on one-pass x0 estimate at sampled flow time, not the completed RK4 multi-window rollout.',
                     'Four saved generated tracks preserve known history exactly but have contexts differing substantially from corresponding GT and nominal IID perturbations.'],
        not_established=['No matched four-track one-pass/RK4 output intervention; magnitude of surrogate gap remains unmeasured here.',
                         'GT discrepancy alone does not prove incorrect motion or explain why initial unconditional window jitters.',
                         'Distribution mismatch is not isolated as the sole cause; no new causal claim about solver error, RNG, capacity or training duration.',
                         'No naturalness, paper novelty, deployment or training admission. No extrapolation beyond these two exposed clips.'],
        elapsed_seconds=time.monotonic()-began, peak_RSS_bytes=peak,
        new_updates=0,new_model_calls=0,GPU_calls=0,weights_loaded=0,new_render_calls=0)
    save('result_v1.json',result)
    save('next_matched_diagnostic_design_v1.json',dict(
        status='DESIGN_ONLY_NOT_EXECUTED', scope='Same exposed four tracks and three conditional boundaries; no new source selection.',
        requirements=[
            'Before any later model execution, freeze exact E9 checkpoint identity, runtime source, RNG replay, resources and stop criteria.',
            'Compare matched GT-history and saved generated-history conditions at identical future initial noise; otherwise prefix effect and RNG effect are confounded.',
            'Retain completed RK4/50 outputs and several predeclared flow-time single-pass x0 estimates separately; do not treat a single midpoint as rollout quality.',
            'Evaluate seam, unmodified interior, pose deviation and two-sided local/global amplitude independently; do not fit targets to these feedback comments.',
            'Compare against already archived raw output before interpreting any intervention; no optimizer or default inference changes.'],
        no_training=True,new_model_calls=0,new_updates=0))
    save('current_handoff_and_result_v1.json',dict(status=result['status'],
        result_binding=binding(OUT/'result_v1.json'),
        bindings=[binding(OUT/n) for n in ('execution_plan_v1.json','historical_source_evidence_v1.json','mask_support_readback_v1.json','next_matched_diagnostic_design_v1.json')],
        no_training=True, matched_model_diagnostic_executed=False))
    print(json.dumps(dict(status=result['status'],ranges=result['ranges'],
        unconditional_first_window=first_windows,seconds=result['elapsed_seconds'],peak_MiB=peak/2**20),ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
