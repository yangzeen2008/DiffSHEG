# -*- coding: utf-8 -*-
"""CPU display-input audit and supervised no-render Blender geometry check."""
from pathlib import Path
import ast
import hashlib
import json
import os
import runpy
import subprocess
import time
import wave

import numpy as np
import psutil
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
NS = 'logs/c010_E9_display_transfer_20261021'
OUT = ROOT / NS
PAIR = 'logs/c010_E9_pairing_readability_20261021'
BLENDER = Path('F:/steam/steamapps/common/Blender/blender.exe')
WORKER = 'assets/check_c010_E9_display_geometry_v1.py'


def read(p):
    return json.loads((ROOT / p).read_text('utf8'))


def bind(p):
    path = Path(p)
    if not path.is_absolute():
        path = ROOT / path
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return dict(path=p, bytes=path.stat().st_size, sha256=h.hexdigest())


def check(b):
    assert bind(b['path']) == b, b['path']


def save(n, obj):
    with (OUT / n).open('x', encoding='utf8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def transfer(raw):
    values = np.clip(raw, 0, 1)
    values[:, 20:22] = np.minimum(np.maximum(raw[:, 20:22], 0) * .25, .20)
    return values


def main():
    start = time.monotonic()
    assert not OUT.exists()
    assert psutil.virtual_memory().available > 6 << 30
    assert psutil.disk_usage(str(ROOT)).free > 1 << 30
    assert not any((p.info['name'] or '').lower() == 'blender.exe' for p in psutil.process_iter(['name']))
    protocol = read(PAIR + '/protocol_v1.json')
    previous_check = read(PAIR + '/independent_roundtrip_verification_v1.json')
    assert previous_check['status'] == 'PASS_INDEPENDENT_ARCHIVE_TO_PAYLOAD_ROUNDTRIP'
    check(previous_check['protocol_binding'])
    for b in protocol['input_bindings'] + [protocol[k] for k in
            ('plan_binding', 'payload_binding', 'private_binding', 'public_metadata_binding')]:
        check(b)
    private = read(protocol['private_binding']['path'])
    card_b = next(b for b in protocol['input_bindings'] if b['path'].endswith('/data_card_v1.json'))
    card = read(card_b['path'])
    original_plan_path = 'logs/c010_E9_zero_same_source_preview_retry1_20261021/render_plan_v1.json'
    original_plan = read(original_plan_path)
    map_path = 'assets/render_c010_unified_preview_v1.py'
    renderer_path = 'assets/render_c010_E9_zero_preview_v2.py'
    channel_path = 'assets/face_models/microsoft_rocketbox_female_adult_01_arkit/arkit_channel_map.json'
    channels = read(channel_path)['channels']
    assert [c['source'] for c in channels] == private['facial_channel_order']
    assert [c['index'] for c in channels] == list(range(51))
    assert [channels[i]['source'] for i in (20, 21)] == ['eyeWideLeft', 'eyeWideRight']
    tree = ast.parse((ROOT / map_path).read_text('utf8'))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'bone_map')
    env = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), map_path, 'exec'), env)
    mapping = env['bone_map']()
    assert len(mapping) == len(set(mapping.values())) == 43
    renderer_text = (ROOT / renderer_path).read_text('utf8')
    assert 'values=np.clip(raw,0,1)' in renderer_text
    assert 'for j in (20,21):values[j]=min(max(raw[j],0)*.25,.20)' in renderer_text
    assert original_plan['display_transfer'] == dict(face_clip=[0, 1], eyeWide_scale=.25,
        eyeWide_max=.20, head_scale=1, head_cap=None, smoothing=False)
    helpers = runpy.run_path(str(ROOT / 'assets/audit_c010_E9_six_source_motion_v1.py'))
    fk = runpy.run_path(str(ROOT / 'assets/diagnose_c010_temporal_motion_v1.py'))['fk']
    inputs = [bind(p) for p in ('assets/audit_c010_E9_display_transfer_v1.py', WORKER,
        PAIR + '/protocol_v1.json', PAIR + '/independent_roundtrip_verification_v1.json',
        original_plan_path, map_path, renderer_path, channel_path,
        'assets/audit_c010_E9_six_source_motion_v1.py', 'assets/diagnose_c010_temporal_motion_v1.py', str(BLENDER))]
    inputs += [protocol['payload_binding'], protocol['private_binding'], card_b,
               original_plan['scene_binding'], original_plan['camera_binding']]
    for b in inputs:
        check(b)
    OUT.mkdir()
    save('plan_v1.json', dict(status='CPU_ARRAY_AND_NO_RENDER_GEOMETRY_ONLY', sources=6,
        compositions=24, frames=60, fps=15, body_mapping='Existing frozen43 target mapping; source identity by BVH channel indices, not short-name alias equality.',
        face_transfer=original_plan['display_transfer'], audio='Fixed raw WAV crop and first four original cached audio windows; no offset search.',
        first_preview='Fixed source_index0 Wayne22 / expression seed144123; original A, swapped B.',
        geometry_seconds=240, geometry_RSS_limit_bytes=3 << 30, CPU_threads=4,
        render_calls=0, new_model_calls=0, new_updates=0, no_scene_save=True,
        visibility_limits='Camera bounding boxes and projected deformation are proxies; no pixel/occlusion/perceptibility acceptance.'))
    faces = []
    applied = []
    quats = []
    sources = []
    component_index = {}
    face_rows = []
    seed_contrasts = []
    audio_rows = []
    bank_audio = {}
    with np.load(ROOT / protocol['payload_binding']['path'], allow_pickle=False) as payload:
        for s, clip in enumerate(card['clips']):
            assert time.monotonic() - start < 120 and psutil.Process().memory_info().rss < 512 << 20
            source = helpers['hierarchy'](clip['bvh'].replace('\\', '/'), private['source_BVH_channels'])
            source['source_index'] = s
            source['clip'] = clip['clip']
            names = {node['name']:i for i, node in enumerate(source['nodes'])}
            assert set(mapping.values()) <= set(names)
            modeled = set(source['joint_nodes'])
            mapped = {names[name] for name in mapping.values()}
            modeled_ancestor_coverage = set()
            for i in mapped:
                while i >= 0:
                    if i in modeled:
                        modeled_ancestor_coverage.add(i)
                    i = source['nodes'][i]['parent']
            assert modeled_ancestor_coverage == modeled
            source['mapping_readback'] = dict(modeled_joints=47, mapped_target_bones=43,
                directly_mapped_modeled_joints=len(modeled & mapped),
                indirectly_inherited_modeled_joints=[source['nodes'][i]['name'] for i in source['joint_nodes'] if i not in mapped],
                unmodeled_mapped_source_nodes=[source['nodes'][i]['name'] for i in sorted(mapped - modeled)],
                all47_reach_mapped_global_rotations=True,
                canonical_to_BVH=[dict(alias=alias, actual_node=source['nodes'][i]['name'], channels=private['source_BVH_channels'][j*3:j*3+3])
                                  for j, (alias, i) in enumerate(zip(private['joint_order'], source['joint_nodes']))])
            sources.append(source)
            components = [c for c in private['components'] if c['source_id'] == private['sources'][s]['source_id']]
            assert [c['seed'] for c in components] == [144123, 244123]
            start_index = len(faces)
            for c in components:
                raw = payload[c['expression_id'] + '_raw'].copy()
                body = payload[c['gesture_id'] + '_raw']
                values = transfer(raw)
                _, world, _ = fk(body, source)
                q = np.roll(Rotation.from_matrix(world.reshape(-1, 3, 3)).as_quat(), 1, axis=1).reshape(60, len(source['nodes']), 4)
                replay = Rotation.from_quat(np.roll(q, -1, axis=-1).reshape(-1, 4)).as_matrix().reshape(world.shape)
                assert np.max(abs(replay - world)) < 1e-10
                component_index[c['expression_id']] = len(faces)
                component_index[c['gesture_id']] = len(faces)
                faces.append(raw)
                applied.append(values)
                quats.append(q)
                face_rows.append(dict(source_index=s, clip=clip['clip'], seed=c['seed'],
                    values=raw.size, below0=int((raw < 0).sum()), above1=int((raw > 1).sum()),
                    transfer_changed=int((raw != values).sum()),
                    raw_to_display_RMSE=float(np.sqrt(np.mean((raw-values)**2))),
                    eyeWide_raw_RMS=float(np.sqrt(np.mean(raw[:,20:22]**2))),
                    eyeWide_display_RMS=float(np.sqrt(np.mean(values[:,20:22]**2)))))
            raw_delta = faces[start_index] - faces[start_index+1]
            clipped = np.clip(faces[start_index], 0, 1) - np.clip(faces[start_index+1], 0, 1)
            display_delta = applied[start_index] - applied[start_index+1]
            a = float(np.sqrt(np.mean(raw_delta**2)))
            b = float(np.sqrt(np.mean(display_delta**2)))
            seed_contrasts.append(dict(source_index=s, clip=clip['clip'], raw_seed_difference_RMSE=a,
                clip_only_seed_difference_RMSE=float(np.sqrt(np.mean(clipped**2))),
                display_seed_difference_RMSE=b, coefficient_difference_retention=b/a,
                channels_collapsed_to_equal=int(np.all(display_delta == 0, axis=0).sum()),
                entire_frames_collapsed_to_equal=int(np.all(display_delta == 0, axis=1).sum()),
                perceptibility_accepted=False))
            bank_b = components[0]['normalization_binding']
            if bank_b['path'] not in bank_audio:
                check(bank_b)
                inputs.append(bank_b)
                with np.load(ROOT / bank_b['path'], allow_pickle=False) as z:
                    bank_audio[bank_b['path']] = z['audio'].copy()
            wav_b = private['sources'][s]['audio_binding']
            check(wav_b)
            inputs.append(wav_b)
            with wave.open(str(ROOT / wav_b['path']), 'rb') as wav:
                assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 16000)
                pcm = wav.readframes(wav.getnframes())
            audio = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768
            cache = bank_audio[bank_b['path']][clip['historical_batch_position']]
            assert cache.shape == (16, 36266)
            cache_checks = []
            for w in range(4):
                first = (100 + w*10)*16000 // 15
                reference = audio[first:first+36266]
                assert np.array_equal(cache[w], reference)
                cache_checks.append(dict(window=w, first_sample=first, samples=36266, bitwise_equal=True))
            cut = pcm[106666*2:170666*2]
            assert len(cut) == 128000
            row = dict(source_index=s, clip=clip['clip'], source_binding=wav_b,
                sample_interval=[106666,170666], sample_count=64000, duration_seconds=4,
                crop_payload_SHA256=hashlib.sha256(cut).hexdigest(), first_four_cached_windows=cache_checks,
                RMS=float(np.sqrt(np.mean(audio[106666:170666].astype(float)**2))),
                offset_search=False, resampling=False, perceptual_lip_sync_verified=False)
            if s == 0:
                wav_name = 'Wayne22_fixed_first60_audio_v1.wav'
                with (OUT / wav_name).open('xb') as stream:
                    with wave.open(stream, 'wb') as wav:
                        wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(16000); wav.writeframes(cut)
                with wave.open(str(OUT / wav_name), 'rb') as wav:
                    assert wav.getnframes() == 64000 and wav.readframes(64000) == cut
                row['export_binding'] = bind(NS + '/' + wav_name)
            audio_rows.append(row)
    assert np.asarray(quats).shape == (12,60,88,4)
    with (OUT / 'geometry_payload_v1.npz').open('xb') as f:
        np.savez(f, quaternions=np.asarray(quats), raw_faces=np.asarray(faces), display_faces=np.asarray(applied))
    compositions = [dict(composition_id=c['composition_id'], source_index=next(s['source_index'] for s in private['sources'] if s['source_id']==c['source_id']),
        face_index=component_index[c['expression_id']], body_index=component_index[c['gesture_id']],
        condition=c['condition'], side=c['side'], trial_id=c['trial_id']) for c in private['compositions']]
    save('geometry_plan_v1.json', dict(sources=sources, compositions=compositions, mapping=mapping,
        payload_binding=bind(NS + '/geometry_payload_v1.npz'), scene_binding=original_plan['scene_binding'],
        camera_binding=original_plan['camera_binding'], channel_binding=bind(channel_path),
        renderer_binding=bind(renderer_path), mapping_helper_binding=bind(map_path),
        CPU_seconds=230, render_calls=0, no_scene_save=True))
    save('CPU_transfer_and_audio_v1.json', dict(status='PASS_EXISTING_TRANSFER_AND_FIXED_AUDIO_CACHE',
        input_bindings=inputs, face_rows=face_rows, seed_contrasts=seed_contrasts, audio_rows=audio_rows,
        mappings=[s['mapping_readback'] for s in sources],
        marginal_parameter_identity_preserved_after_same_transfer=True,
        limits=['Coefficient retention is not pixel visibility or coordination acceptance.',
               '47 modeled joints reach43 mapped global targets; seven are inherited rather than directly represented. Different lengths/axes remain retarget limitations.',
               'Audio cache/PCM equality is temporal provenance, not perceived lip sync.'],
        CPU_seconds=time.monotonic()-start, RSS_bytes=psutil.Process().memory_info().rss,
        new_model_calls=0,new_updates=0,render_calls=0,ratings=0))
    for b in inputs:
        check(b)
    began=time.monotonic(); peak=0; reason=None; last_report=-30
    with (OUT/'geometry_stdout_v1.txt').open('xb') as log:
        child=subprocess.Popen([str(BLENDER),'--background','--factory-startup','--disable-autoexec',
            str(ROOT/original_plan['scene_binding']['path']),'--python-exit-code','1','--python',str(ROOT/WORKER)],
            cwd=str(ROOT),env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4'),stdout=log,stderr=subprocess.STDOUT)
        process=psutil.Process(child.pid); birth=process.create_time()
        save('owned_process_start_v1.json',dict(pid=child.pid,birth=birth,parent_pid=os.getpid(),CPU_seconds=240,RSS_limit_bytes=3<<30))
        try:
            while child.poll() is None:
                try: peak=max(peak,process.memory_info().rss)
                except psutil.NoSuchProcess: pass
                elapsed=time.monotonic()-began
                if elapsed>240: reason='240-second geometry cap'
                if peak>3<<30: reason='3GiB RSS cap'
                if (OUT/'STOP.json').exists(): reason='STOP'
                if reason: child.kill(); break
                if elapsed-last_report>=30:
                    print(json.dumps(dict(phase='CPU geometry only',seconds=round(elapsed,1),peak_RSS_MiB=round(peak/2**20,1))),flush=True)
                    last_report=elapsed
                time.sleep(.5)
            code=child.wait(timeout=15)
        finally:
            if child.poll() is None: child.kill();child.wait(timeout=15)
    for b in inputs: check(b)
    save('CPU_process_exit_v1.json',dict(returncode=code,stop_reason=reason,pid=child.pid,birth=birth,
        elapsed_seconds=time.monotonic()-began,peak_RSS_bytes=peak,process_exited_and_reaped=True,
        all_inputs_unchanged=True,render_calls=0,new_model_calls=0,new_updates=0))
    assert code==0 and reason is None, 'See owned geometry stdout; no auto-retry.'
    print('RESULT '+json.dumps(dict(status='CPU_MAPPING_TRANSFER_AUDIO_AND_GEOMETRY_COMPLETE',seconds=time.monotonic()-start,peak_RSS_MiB=peak/2**20)))


if __name__ == '__main__':
    main()
