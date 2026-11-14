# -*- coding: utf-8 -*-
"""Freeze and supervise only the sixth preselected source's two CPU render anchors."""
from pathlib import Path
import hashlib,json,os,runpy,subprocess,time,wave
import numpy as np
import psutil
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
NS='logs/c010_E9_Lawrence108_two_anchor_20261021';OUT=ROOT/NS
SCRIPT='assets/render_c010_E9_Lawrence108_pair_v1.py'
ENCODER='assets/encode_c010_E9_Lawrence108_pair_v1.py'
BLENDER=Path('F:/steam/steamapps/common/Blender/blender.exe')


def read(p):return json.loads((ROOT/p).read_text('utf8'))


def bind(p):
    f=Path(p)
    if not f.is_absolute():f=ROOT/f
    h=hashlib.sha256()
    with f.open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
    return dict(path=p,bytes=f.stat().st_size,sha256=h.hexdigest())


def check(b):assert bind(b['path'])==b,b['path']


def save(path,data):
    with path.open('x',encoding='utf8') as f:json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    assert not OUT.exists() and psutil.virtual_memory().available>6<<30 and psutil.disk_usage(str(ROOT)).free>2<<30
    assert not any((p.info['name'] or '').lower()=='blender.exe' for p in psutil.process_iter(['name']))
    print(json.dumps(dict(free_RAM_GiB=psutil.virtual_memory().available/2**30,source='Lawrence108',anchors=2,CPU_only=True)),flush=True)
    pair_ns='logs/c010_E9_pairing_readability_20261021';private=read(pair_ns+'/private_components_and_answers_v1.json')
    protocol=read(pair_ns+'/protocol_v1.json')
    for key in ('payload_binding','private_binding'):check(protocol[key])
    geometry_ns='logs/c010_E9_display_transfer_20261021';g=read(geometry_ns+'/geometry_plan_v1.json');check(g['payload_binding'])
    identity=read(geometry_ns+'/source_BVH_identity_readback_v1.json');source=g['sources'][5]
    assert source['clip']=='4_lawrence_0_108_108' and source['source_index']==5
    card_b=next(b for b in protocol['input_bindings'] if b['path'].endswith('/data_card_v1.json'));check(card_b);card=read(card_b['path'])
    clip=card['clips'][5];assert clip['clip']==source['clip'] and clip['historical_batch_position']==1 and clip['historical_group']=='E149' and clip['historical_batch_size']==2
    bvh=bind(clip['bvh'].replace('\\','/'));assert bvh['sha256']==clip['sha256'][clip['bvh']]
    actual=runpy.run_path(str(ROOT/'assets/audit_c010_E9_six_source_motion_v1.py'))['hierarchy'](bvh['path'],private['source_BVH_channels'])
    actual=json.loads(json.dumps(actual));assert actual['nodes']==source['nodes'] and actual['joint_nodes']==source['joint_nodes']
    components=[c for c in private['components'] if c['clip']==clip['clip']];assert [c['seed'] for c in components]==[144123,244123]
    archive_b=components[0]['archive_binding'];bank_b=components[0]['normalization_binding'];check(archive_b);check(bank_b)
    assert all(c['group']=='E149' and c['batch_axis']==1 and c['seed_axis']==i and c['archive_array']=='step_50' and c['archive_binding']==archive_b and c['normalization_binding']==bank_b for i,c in enumerate(components))
    with np.load(ROOT/archive_b['path'],allow_pickle=False) as z:archive=z['step_50'].copy()
    assert archive.shape==(2,2,16,34,192) and np.array_equal(archive[:,:,1:,:20],archive[:,:,:-1,10:30])
    with np.load(ROOT/bank_b['path'],allow_pickle=False) as z:
        bank={k:z[k].copy() for k in ('aa_mean','aa_std','face_mean','face_std','audio')}
    assert bank['audio'].shape==(2,16,36266)
    with np.load(ROOT/g['payload_binding']['path'],allow_pickle=False) as z:
        quats=z['quaternions'].copy();raw_faces=z['raw_faces'].copy();display=z['display_faces'].copy()
    fk=runpy.run_path(str(ROOT/'assets/diagnose_c010_temporal_motion_v1.py'))['fk'];replay=[]
    with np.load(ROOT/protocol['payload_binding']['path'],allow_pickle=False) as z:
        for i,c in enumerate(components):
            x=archive[i,1];joined=np.concatenate([x[0,:30],x[1,20:30],x[2,20:30],x[3,20:30]]).astype(float)
            aa=(joined[:,:141]*bank['aa_std'].astype(float)+bank['aa_mean'].astype(float)).reshape(60,47,3)
            face=joined[:,141:]*bank['face_std'].astype(float)+bank['face_mean'].astype(float)
            assert np.array_equal(aa,z[c['gesture_id']+'_raw']) and np.array_equal(face,z[c['expression_id']+'_raw'])
            assert np.array_equal(face,raw_faces[i+10])
            _,world,_=fk(aa,source)
            expected=Rotation.from_quat(np.roll(quats[i+10],-1,axis=-1).reshape(-1,4)).as_matrix().reshape(world.shape)
            error=float(np.max(abs(expected-world)));assert error<1e-10;replay.append(error)
    wav_b=private['sources'][5]['audio_binding'];check(wav_b)
    with wave.open(str(ROOT/wav_b['path']),'rb') as w:
        assert (w.getnchannels(),w.getsampwidth(),w.getframerate())==(1,2,16000);pcm=w.readframes(w.getnframes())
    audio=np.frombuffer(pcm,'<i2').astype(np.float32)/32768
    for w in range(4):
        start=(100+10*w)*16000//15;assert np.array_equal(bank['audio'][1,w],audio[start:start+36266])
    cut=pcm[106666*2:170666*2];assert len(cut)==128000
    base=read('logs/c010_E9_Wayne22_pair_preview_20261021/render_plan_v1.json')
    textures=base['external_texture_bindings']
    inputs=[bind(p) for p in ('assets/run_c010_E9_Lawrence108_two_anchor_v1.py',SCRIPT,ENCODER,str(BLENDER),
        pair_ns+'/protocol_v1.json',pair_ns+'/private_components_and_answers_v1.json',geometry_ns+'/geometry_plan_v1.json',
        geometry_ns+'/source_BVH_identity_readback_v1.json','assets/audit_c010_E9_six_source_motion_v1.py','assets/diagnose_c010_temporal_motion_v1.py',
        'assets/render_c010_unified_preview_v1.py','assets/face_models/microsoft_rocketbox_female_adult_01_arkit/arkit_channel_map.json')]
    inputs+=[protocol['payload_binding'],protocol['private_binding'],g['payload_binding'],card_b,bvh,archive_b,bank_b,wav_b,base['scene_binding'],base['camera_binding']]+textures
    for b in inputs:check(b)
    OUT.mkdir()
    with (OUT/'Lawrence108_fixed_first60_PCM_v1.wav').open('xb') as stream:
        with wave.open(stream,'wb') as w:w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes(cut)
    with wave.open(str(OUT/'Lawrence108_fixed_first60_PCM_v1.wav'),'rb') as w:assert w.readframes(64000)==cut
    pcm_b=bind(NS+'/Lawrence108_fixed_first60_PCM_v1.wav');inputs.append(pcm_b)
    save(OUT/'input_identity_v1.json',dict(status='PASS_SIXTH_FIXED_SOURCE_ARCHIVE_TO_FK_AND_PCM',input_bindings=inputs,
        source_index=5,clip=clip['clip'],historical_group='E149',historical_batch_position=1,archive_shape=list(archive.shape),audio_bank_index=1,old_archive_decode_bitwise_equal=True,FK_matrix_errors=replay,
        first_four_audio_windows_bitwise_equal=True,PCM_payload_SHA256=hashlib.sha256(cut).hexdigest(),
        source_hierarchy_exact=True,quality_notes=private['sources'][5]['quality_notes'],new_model_calls=0,new_updates=0))
    plans=[]
    for anchor,seed in enumerate((144123,244123)):
        directory=OUT/f'anchor_E{anchor+1}';directory.mkdir();trial=next(t for t in private['trials'] if t['source_index']==5 and t['anchor_seed']==seed)
        cs=[next(c for c in private['compositions'] if c['composition_id']==trial[side]) for side in ('A','B')]
        indices=[next(c['body_index'] for c in g['compositions'] if c['composition_id']==v['composition_id']) for v in cs]
        face_indices=[next(c['face_index'] for c in g['compositions'] if c['composition_id']==v['composition_id']) for v in cs]
        assert indices==[11,10] and face_indices==[anchor+10,anchor+10]
        with (directory/'render_payload_v1.npz').open('xb') as f:np.savez(f,quaternions=quats[indices],raw_faces=raw_faces[face_indices],display_faces=display[face_indices])
        payload=bind(directory.relative_to(ROOT).as_posix()+'/render_payload_v1.npz')
        condition={side:{k:v[k] for k in ('condition','expression_seed','gesture_seed','composition_id')} for side,v in zip(('A','B'),cs)}
        assert condition['A']['condition']==('swapped' if anchor==0 else 'original')
        p=dict(status='LAWRENCE108_EXISTING_TWO_ANCHOR_CPU_DIAGNOSTIC',clip=clip['clip'],source=source,anchor=anchor+1,trial_id=trial['trial_id'],
            **condition,frames=60,fps=15,input_bindings=inputs+[bind(NS+'/input_identity_v1.json')],external_texture_bindings=textures,
            payload_binding=payload,scene_binding=base['scene_binding'],camera_binding=base['camera_binding'],PCM_binding=pcm_b,
            display_transfer=base['display_transfer'],quality_notes=private['sources'][5]['quality_notes'],
            CPU_render_seconds=1050,RSS_limit_bytes=3<<30,CPU_threads=4,new_model_calls=0,new_updates=0,ratings=0,human_study_ready=False)
        save(directory/'render_plan_v1.json',p);plans.append(directory)
    save(OUT/'execution_plan_v1.json',dict(status='ONLY_LAWRENCE108_TWO_ANCHORS',source_count=1,source_index=5,
        anchors=[bind((d/'render_plan_v1.json').relative_to(ROOT).as_posix()) for d in plans],input_identity_binding=bind(NS+'/input_identity_v1.json'),
        CPU_render_total_seconds=2120,CPU_render_per_anchor_seconds=1050,CPU_threads=4,RSS_limit_bytes=3<<30,
        keep_original_amplitude=True,other_sources_rendered=False,new_model_calls=0,new_updates=0))
    began=time.monotonic();results=[]
    for directory in plans:
        assert psutil.virtual_memory().available>6<<30 and not (OUT/'STOP.json').exists()
        assert not any((p.info['name'] or '').lower()=='blender.exe' for p in psutil.process_iter(['name']))
        peak=0;reason=None;step_start=time.monotonic();last_report=-30
        with (directory/'CPU_render_stdout_v1.txt').open('xb') as log:
            child=subprocess.Popen([str(BLENDER),'--background','--factory-startup','--disable-autoexec',str(ROOT/base['scene_binding']['path']),
                '--python-exit-code','1','--python',str(ROOT/SCRIPT),'--',directory.relative_to(ROOT).as_posix()],cwd=str(ROOT),
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4'),stdout=log,stderr=subprocess.STDOUT)
            process=psutil.Process(child.pid);birth=process.create_time()
            save(directory/'owned_process_start_v1.json',dict(pid=child.pid,birth=birth,parent_pid=os.getpid(),seconds=1050,RSS_limit_bytes=3<<30))
            try:
                while child.poll() is None:
                    try:peak=max(peak,process.memory_info().rss)
                    except psutil.NoSuchProcess:pass
                    elapsed=time.monotonic()-step_start
                    if elapsed>1050 or time.monotonic()-began>2120:reason='render time cap'
                    if peak>3<<30:reason='3GiB RSS cap'
                    if (OUT/'STOP.json').exists() or (directory/'STOP.json').exists():reason='STOP'
                    if reason:child.kill();break
                    if elapsed-last_report>=30:
                        progress=json.loads((directory/'progress.json').read_text('utf8')) if (directory/'progress.json').exists() else dict(completed_frames=0,rendered_images=0)
                        print(json.dumps(dict(progress,anchor=directory.name,controller_elapsed_seconds=round(elapsed,1),peak_RSS_MiB=round(peak/2**20,1))),flush=True);last_report=elapsed
                    time.sleep(.5)
                code=child.wait(timeout=15)
            finally:
                if child.poll() is None:child.kill();child.wait(timeout=15)
        for b in inputs:check(b)
        result=dict(returncode=code,stop_reason=reason,pid=child.pid,birth=birth,elapsed_seconds=time.monotonic()-step_start,
            peak_RSS_bytes=peak,process_exited_and_reaped=True,all_inputs_unchanged=True,new_model_calls=0,new_updates=0)
        save(directory/'CPU_process_exit_v1.json',result);assert code==0 and reason is None
        results.append(result);print('RENDER_COMPLETE '+directory.name,flush=True)
    save(OUT/'render_stage_complete_v1.json',dict(status='BOTH_LAWRENCE108_ANCHOR_RENDERS_COMPLETE',results=results,
        seconds=time.monotonic()-began,source_count=1,images=480,new_model_calls=0,new_updates=0))
    print('RESULT BOTH_LAWRENCE108_ANCHOR_RENDERS_COMPLETE',flush=True)


if __name__=='__main__':main()
