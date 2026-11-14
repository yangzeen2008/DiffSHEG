# -*- coding: utf-8 -*-
"""CPU inventory of existing exposed captures; metadata only, never a model run."""
from pathlib import Path
import ast
from collections import Counter
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
NS = 'logs/c010_existing_pairing_readiness_20261021'
SELF = 'assets/audit_c010_existing_pairing_readiness_v1.py'
DESIGN = 'logs/c010_primary_neighbor_review_20261021/existing_output_coordination_design_v1.json'
PLAN = 'logs/e583_zero_expression_pipeline_20261021/launch_plan_v1.json'
COMPARISON = 'logs/e584_existing_three_arm_comparison_20261021/three_arm_descriptive_comparison_v1.json'
ALIGN = 'data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train/temporal_alignment_manifest.json'
RIG = 'assets/face_models/microsoft_rocketbox_female_adult_01_arkit/'
SEEDS = (144123, 244123)
METHODS = ('x0', 'velocity', 'zero')
START = time.monotonic()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(path):
    return json.loads((ROOT / path).read_text(encoding='utf8'))


def bind(path):
    path = str(path).replace('\\', '/')
    digest = hashlib.sha256()
    with (ROOT / path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            require(time.monotonic() - START < 120, 'CPU120-second total cap')
            digest.update(block)
    return dict(path=path, bytes=(ROOT / path).stat().st_size, sha256=digest.hexdigest())


def check(binding):
    require(bind(binding['path']) == binding, 'Frozen input: ' + binding['path'])


def save(name, value):
    raw = (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + '\n').encode('utf8')
    require(len(raw) < 2 << 20, 'Small metadata output only')
    with (ROOT / NS / name).open('xb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return bind(NS + '/' + name)


def literal(path, name):
    for node in ast.parse((ROOT / path).read_text('utf8')).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError('Missing literal ' + name)


def identity(text):
    return hashlib.sha256(('c010-pairing-v1:' + text).encode()).hexdigest()[:20]


def worker():
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and sys.flags.isolated == sys.flags.no_site == 1,
            'Isolated CPU worker')
    token = read(NS + '/run_token_v1.json')
    require(os.getppid() == token['parent_pid'], 'Original parent')
    check(token['plan_binding'])
    plan = read(token['plan_binding']['path'])
    for binding in plan['input_bindings']:
        check(binding)
    allowed_npz = {(ROOT / b['path']).resolve() for b in plan['capture_bindings'] + [plan['stats_binding']]}

    def audit(event, args):
        require(event not in ('subprocess.Popen', 'socket.__new__'), 'No children or network')
        if event == 'import':
            require(args[0].split('.')[0] not in ('torch', 'models', 'trainers', 'bpy'), 'No model/GPU/renderer imports')
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0])).resolve()
            require(path.suffix.lower() not in ('.pt', '.pth', '.tar', '.bin', '.npy'), 'No checkpoint/raw array read')
            if path.suffix.lower() == '.npz':
                require(path in allowed_npz, 'Only six captures and original statistics bank')
            mode = args[1]
            if isinstance(mode, str) and any(x in mode for x in 'wax+'):
                require(path.parent == (ROOT / NS).resolve(), 'Own small metadata namespace only')
    sys.addaudithook(audit)
    sys.path.insert(0, str(ROOT / '.venv/Lib/site-packages'))
    import numpy as np
    import psutil
    from scipy.spatial.transform import Rotation
    process = psutil.Process()
    peak = 0

    def budget():
        nonlocal peak
        peak = max(peak, process.memory_info().rss)
        require(time.monotonic_ns() < token['deadline_ns'] and not (ROOT / NS / 'STOP.json').exists(), 'STOP/deadline')
        require(peak < 1 << 30, 'CPU RSS below1GiB')
        require(not any(n.split('.')[0] in ('torch', 'models', 'trainers', 'bpy') for n in sys.modules), 'No heavy model modules')

    with np.load(ROOT / plan['stats_binding']['path'], allow_pickle=False) as archive:
        stats = {k: archive[k].astype(np.float64) for k in ('aa_mean', 'aa_std', 'face_mean', 'face_std')}
    for k, value in stats.items():
        require(value.shape == (141 if k.startswith('aa') else 51,) and np.isfinite(value).all(), 'Physical stats')
    require((stats['aa_std'] >= 0).all() and (stats['face_std'] > 0).all(), 'Physical standard deviations')
    archives = []
    physical = {}
    expected_keys = {'committed'} | {f'{kind}_{j}' for kind in ('window', 'prefix', 'mask') for j in range(4)}
    for row in plan['captures']:
        budget()
        with np.load(ROOT / row['binding']['path'], allow_pickle=False) as archive:
            require(set(archive.files) == expected_keys, 'Exact thirteen capture arrays')
            data = {k: archive[k] for k in archive.files}
        require(data['committed'].shape == (8, 60, 192), 'All eight 60-frame sources')
        for k, value in data.items():
            require(value.dtype == (np.dtype(bool) if k.startswith('mask') else np.dtype('float32')), 'Capture dtype')
            require(np.isfinite(value).all(), 'Finite capture')
            if k != 'committed':
                require(value.shape == (8, 34, 192), 'Window shape')
        for j in range(4):
            w, pre, mask = (data[f'{kind}_{j}'] for kind in ('window', 'prefix', 'mask'))
            expected_mask = np.zeros_like(mask)
            if j:
                expected_mask[:, :20] = True
                require(np.array_equal(pre[:, :20], data[f'window_{j-1}'][:, 10:30]), 'Exact predecessor history')
            else:
                require(not pre.any(), 'Cold prefix zero')
            require(np.array_equal(mask, expected_mask) and np.array_equal(w[mask], pre[mask]), 'Exact hard prefix')
        stitched = np.concatenate([data['window_0'][:, :30]] + [data[f'window_{j}'][:, 20:30] for j in (1, 2, 3)], axis=1)
        require(np.array_equal(stitched, data['committed']), 'Committed stitch exact')
        raw = data['committed'].astype(np.float64)
        pose = (raw[..., :141] * np.maximum(stats['aa_std'], .01) + stats['aa_mean']).reshape(8, 60, 47, 3)
        face = raw[..., 141:] * stats['face_std'] + stats['face_mean']
        require(np.isfinite(pose).all() and np.isfinite(face).all(), 'Finite physical output')
        physical[(row['recipe'], row['seed'])] = (pose, face)
        per_source = []
        for i in range(8):
            values = face[i]
            outside = (values < 0) | (values > 1)
            eye = values[:, [20, 21]]
            guard = np.minimum(np.maximum(eye, 0) * .25, .20)
            per_source.append(dict(source_index=i, face_min=float(values.min()), face_max=float(values.max()),
                values_outside_0_1=int(outside.sum()), total_coefficients=int(values.size),
                frames_affected_by_0_1_clip=int(outside.any(axis=1).sum()),
                eye_values_changed_by_old_default=int((np.abs(guard-eye) > 1e-9).sum())))
        archives.append(dict(recipe=row['recipe'], seed=row['seed'], binding=row['binding'],
            schema_finite_history_stitch_pass=True, sources=per_source))
    differences = []
    for method in METHODS:
        p1, e1 = physical[(method, SEEDS[0])]
        p2, e2 = physical[(method, SEEDS[1])]
        for i in range(8):
            budget()
            angles = (Rotation.from_rotvec(p1[i].reshape(-1, 3)).inv() * Rotation.from_rotvec(p2[i].reshape(-1, 3))).magnitude()
            delta = e1[i] - e2[i]
            differences.append(dict(recipe=method, source_index=i,
                face_interseed_RMSE=float(np.sqrt(np.mean(delta**2))),
                face_interseed_max_absolute=float(np.abs(delta).max()),
                pose_interseed_geodesic_RMS_radians=float(np.sqrt(np.mean(angles**2))),
                exact_same_face=bool(np.array_equal(e1[i], e2[i])),
                interpretation='Stimulus difference only; no coherence, visibility or quality inference.'))
    budget()
    for binding in plan['input_bindings']:
        check(binding)
    save('CPU_capture_readiness_v1.json', dict(status='PASS_SIX_EXISTING_TERMINAL_CAPTURE_READINESS',
        archives=archives, seed_differences=differences, archive_count=6, terminal_cases=48,
        fps=15, committed_frames=60, video_duration_seconds=4, last_sample_seconds=59/15,
        physical_denormalization=dict(pose='normalized*maximum(aa_std,.01)+aa_mean;47 axis-angle triplets',
            face='normalized*face_std+face_mean;51 ordered coefficients', clipping=False),
        GT_arrays_loaded=False, CPU_peak_RSS_bytes=peak, elapsed_seconds=time.monotonic()-START,
        new_GPU_calls=0, new_model_calls=0, new_updates=0, raw_outputs_unchanged=True))


def prepare():
    require(not (ROOT / NS).exists(), 'One new namespace only')
    design = read(DESIGN)
    require(design['proposed_trial_count'] == 48 and design['models'] == list(METHODS), 'Original pairing design')
    old_plan = read(PLAN)
    check(old_plan['selection_binding'])
    selection = read(old_plan['selection_binding']['path'])
    sources = [r for r in selection['source_selection'] if r['role'] == 'development_monitor']
    require(len(sources) == 8 and len(set(r['clip'] for r in sources)) == 8, 'All eight exposed sources')
    require(selection['cache_metadata']['motion']['target_pose_fps'] == 15 and
            selection['cache_metadata']['motion']['gesture_layout'] == 'beat_spine_neck_141_canonical_v1', 'Canonical15fps')
    gpu_paths = ['logs/e580_matched_recipe_pilot_retry1_20261020/GPU_result_v1.json',
                 'logs/e583_zero_expression_single_arm_20261021/GPU_result_v1.json']
    captures = [r for path in gpu_paths for r in read(path)['evaluations'] if r['step'] == 240 and
                (path == gpu_paths[0] or r['recipe'] == 'zero')]
    require(len(captures) == 6 and {(r['recipe'], r['seed']) for r in captures} ==
            {(m, s) for m in METHODS for s in SEEDS}, 'Unique six terminal archives')
    case_bindings = []
    case_keys = set()
    for binding in read(COMPARISON)['case_bindings']:
        # Existing descriptive comparison binds96 original cases, including step0.
        check(binding)
        row = read(binding['path'])
        if row['step'] != 240:
            continue
        key = (row['recipe'], row['seed'], row['source_index'])
        require(key not in case_keys and row['clip'] == sources[key[2]]['clip'] and
                row['source_role'] == 'EXPOSED_DEVELOPMENT', 'Original source/seed identity')
        require(len(row['native173']) == 173 and len(row['physical5985']) == 5985, 'Original full metrics retained')
        case_keys.add(key)
        case_bindings.append(binding)
    require(case_keys == {(m, s, i) for m in METHODS for s in SEEDS for i in range(8)}, 'All48 terminal cases')
    face_names = literal('utils/deployment_contract.py', 'FACIAL_CHANNELS')
    joint_names = literal('datasets/beat_bvh_layout.py', 'CANONICAL_SPINE_NECK_141_JOINTS')
    channels = literal('datasets/beat_bvh_layout.py', 'CANONICAL_SPINE_NECK_141_CHANNELS')
    mapping = read(RIG + 'arkit_channel_map.json')
    require([c['index'] for c in mapping['channels']] == list(range(51)) and
            [c['source'] for c in mapping['channels']] == list(face_names) and
            len(set(c['target'] for c in mapping['channels'])) == 51, 'Complete ordered face mapping')
    require(len(joint_names) == len(set(joint_names)) == 47 and len(channels) == len(set(channels)) == 141,
            'Unique canonical body channels')
    assets = [RIG + n for n in ('arkit_channel_map.json', 'Female_Adult_01_facial.fbx', 'rocketbox_arkit_ready.blend',
              'rocketbox_arkit_clean_eyes_no_cards.blend', 'README.md', 'LICENSE.md')]
    code = ['utils/deployment_contract.py', 'datasets/beat_bvh_layout.py', 'assets/render_rocketbox_expression_video.py',
            'assets/render_e252_solomon_preview_v1.py', 'assets/render_v5_memorization_review.py',
            'assets/worker_e580_selected_bank_body_v1.py', 'assets/e583_single_arm_score_worker_v1.py']
    alignment = read(ALIGN)
    require(alignment['manifest_id'] == selection['cache_metadata']['motion']['temporal_manifest_id'], 'Same original time manifest')
    audio_inventory = []
    for i, descriptor in enumerate(sources):
        row = next(r for r in alignment['clips'] if r['clip'] == descriptor['clip'])
        source = row['source']
        paths = {k: dict(path=source[k], exists=(ROOT / source[k]).is_file(),
            bytes=(ROOT / source[k]).stat().st_size if (ROOT / source[k]).is_file() else None)
            for k in ('motion_path', 'audio_path', 'facial_path')}
        audio_inventory.append(dict(source_index=i, clip=descriptor['clip'], assets=paths,
            cache_window_indices=descriptor['window_indices'], first_clip_record_index=descriptor['source_first_index'],
            inferred_start_frame=(descriptor['window_indices'][0]-descriptor['source_first_index'])*10,
            inferred_start_is_not_verified_cache_to_waveform_alignment=True,
            temporal_manifest_row=row, waveform_samples_read=False, waveform_alignment_verified=False))
    inputs = [bind(p) for p in [SELF, DESIGN, PLAN, COMPARISON, ALIGN] + gpu_paths + assets + code]
    inputs += [old_plan['selection_binding'], old_plan['banks']['monitor_scoring']]
    inputs += [r['binding'] for r in captures] + case_bindings
    for binding in inputs:
        check(binding)
    (ROOT / NS).mkdir()
    plan = dict(status='CPU_METADATA_READINESS_ONLY', input_bindings=inputs, captures=captures,
        capture_bindings=[r['binding'] for r in captures], stats_binding=old_plan['banks']['monitor_scoring'],
        terminal_case_bindings=case_bindings, sources=sources, audio_inventory=audio_inventory,
        face_channels=list(face_names), canonical_joints=list(joint_names), canonical_BVH_channels=list(channels),
        asset_bindings=[bind(p) for p in assets], no_render_or_human_evaluation=True)
    plan_binding = save('CPU_plan_v1.json', plan)
    token = dict(parent_pid=os.getpid(), deadline_ns=time.monotonic_ns() + 120*10**9, plan_binding=plan_binding)
    save('run_token_v1.json', token)
    command = [str(ROOT / '.venv/Scripts/python.exe'), '-I', '-S', '-B', '-X', 'utf8', str(ROOT / SELF), '--worker']
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    before = time.monotonic()
    result = subprocess.run(command, cwd=str(ROOT), env=env, capture_output=True, timeout=120)
    receipt = save('CPU_process_exit_v1.json', dict(returncode=result.returncode,
        stdout=result.stdout.decode('utf8', errors='replace')[-4000:], stderr=result.stderr.decode('utf8', errors='replace')[-4000:],
        elapsed_seconds=time.monotonic()-before, completed_and_reaped=True, no_child_processes_allowed=True))
    require(result.returncode == 0, 'CPU worker failed; see CPU_process_exit_v1.json')
    publish(plan, receipt)


def publish(plan, receipt):
    readiness = read(NS + '/CPU_capture_readiness_v1.json')
    require(readiness['status'] == 'PASS_SIX_EXISTING_TERMINAL_CAPTURE_READINESS', 'Real saved capture audit')
    capture_by_key = {(r['recipe'], r['seed']): r['binding'] for r in plan['captures']}
    components, trials, answers = {}, [], []
    marginal = Counter()
    for method in METHODS:
        for i in range(8):
            same_left_first = int(identity(f'{method}:{i}:side'), 16) % 2 == 0
            for anchor, face_seed in enumerate(SEEDS):
                other = SEEDS[1-anchor]
                matched_side = 'left' if same_left_first != bool(anchor) else 'right'
                tid = 't_' + identity(f'{method}:{i}:{anchor}')
                e_id = 'e_' + identity(f'{method}:{i}:{face_seed}')
                components[e_id] = dict(capture_binding=capture_by_key[(method, face_seed)], source_index=i,
                    frame_slice=[0, 60], channel_slice=[141, 192], stats_binding=plan['stats_binding'])
                alternatives = {}
                for side, g_seed in ((matched_side, face_seed), ('right' if matched_side == 'left' else 'left', other)):
                    g_id = 'g_' + identity(f'{method}:{i}:{g_seed}')
                    components[g_id] = dict(capture_binding=capture_by_key[(method, g_seed)], source_index=i,
                        frame_slice=[0, 60], channel_slice=[0, 141], stats_binding=plan['stats_binding'])
                    alternatives[side] = dict(expression_component=e_id, gesture_component=g_id)
                    marginal[(method, i, g_seed, g_seed == face_seed)] += 1
                trials.append(dict(trial_id=tid, source_group='s_' + identity(str(i)), alternatives=alternatives,
                    frames=60, fps=15, audio_attached=False, rendered=False))
                answers.append(dict(trial_id=tid, matched_side=matched_side, recipe=method, source_index=i,
                    clip=plan['sources'][i]['clip'], anchor_seed=face_seed, shuffled_gesture_seed=other))
    require(len(trials) == 48 and len(components) == 96, '48 trials and96 distinct component references')
    require(Counter(a['matched_side'] for a in answers) == Counter(left=24, right=24), '24/24 side balance')
    require(len(marginal) == 96 and set(marginal.values()) == {1}, 'Every gesture once original and once shuffled')
    for method in METHODS:
        require(Counter(a['matched_side'] for a in answers if a['recipe'] == method) == Counter(left=8, right=8), 'Per-method side balance')
    trials.sort(key=lambda row: identity(row['trial_id'] + ':order'))
    public = save('trial_metadata_v1.json', dict(status='ANONYMOUS_METADATA_ONLY_NOT_RENDERED_OR_VALIDATED_STIMULI',
        trials=trials, trial_count=48, composition_alternatives=96, method_labels_hidden=True,
        mapping_and_answer_key_separate=True, human_study_ready=False))
    private = save('private_component_provenance_and_answer_key_v1.json', dict(answer_key=answers,
        components=components, public_binding=public, terminal_case_bindings=plan['terminal_case_bindings'],
        marginal_balance_verified=True, expression_anchor_fixed_within_trial=True,
        source_and_method_fixed_within_trial=True, statistical_sources=8, speakers=4, training_initializations=1,
        generation_seeds=list(SEEDS), additional_independent_sources_from_pairings=0,
        not_secure_blinding='Metadata separated locally; no study package or participant access control created.'))
    values = [s for a in readiness['archives'] for s in a['sources']]
    report = dict(status='PAIRING_METADATA_AND_CPU_READINESS_COMPLETE_RENDERER_INTEGRATION_PENDING',
        public_binding=public, private_binding=private, CPU_binding=bind(NS+'/CPU_capture_readiness_v1.json'),
        process_exit_binding=receipt, raw_face_coefficients_outside_0_1=sum(s['values_outside_0_1'] for s in values),
        face_coefficients_checked=sum(s['total_coefficients'] for s in values),
        frames_affected_by_old_clip=sum(s['frames_affected_by_0_1_clip'] for s in values),
        exact_same_face_source_method_pairs=sum(r['exact_same_face'] for r in readiness['seed_differences']),
        face_interseed_RMSE_range=[min(r['face_interseed_RMSE'] for r in readiness['seed_differences']),
                                  max(r['face_interseed_RMSE'] for r in readiness['seed_differences'])],
        mappings=dict(face_order_verified_51=True, canonical_body_47_141_verified=True,
            actual_scene_shape_keys_loaded=False, actual_body_to_face_rig_retarget_verified=False),
        old_display_transfer=dict(eye_default='eyeWide scale0.25 cap0.20', all_channels='clamp[0,1]',
            head_default='rotation angle scale0.7 cap22degrees',
            body_preview='Skeleton plus coefficient traces, not unified body-face mesh',
            required_head_source='Body trajectory; never retain face-anchor head motion after gesture swapping'),
        audio_inventory=plan['audio_inventory'], waveform_alignment_verified=False,
        missing_integration=['Unified body-face animation adapter and rig validation',
            'Declared identical display transfer, head/neck ownership and visible-motion preview',
            'Cache-window to original-waveform alignment before sound',
            'Perceptibility and statistical evaluation plan before ratings'],
        next_task='One existing-output source and two compositions: implement and validate a silent unified body-face preview adapter; no new model output or training.',
        human_study_ready=False, actual_trials_rendered=0, actual_ratings_collected=0,
        new_GPU_calls=0, new_model_calls=0, new_updates=0, manuscript_edited=False,
        original_negative_screens_unchanged=True, training_ready=False, no_external_upload_or_contact=True)
    save('readiness_and_handoff_v1.json', report)
    print(json.dumps({k:report[k] for k in ('status','raw_face_coefficients_outside_0_1','face_coefficients_checked',
        'frames_affected_by_old_clip','face_interseed_RMSE_range','exact_same_face_source_method_pairs')}, ensure_ascii=False))


if __name__ == '__main__':
    if '--worker' in sys.argv:
        worker()
    else:
        prepare()
