# -*- coding: utf-8 -*-
"""Read-only six-source material audit; newly assemble no motion or model output."""
from pathlib import Path
from collections import Counter
import hashlib,json,subprocess,shutil,time,wave
import numpy as np
import psutil
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
NS='logs/c010_E9_six_source_material_delivery_20261021';OUT=ROOT/NS
PAIR='logs/c010_E9_pairing_readability_20261021'
GEOM='logs/c010_E9_display_transfer_20261021'
NAMES=('Wayne22','Scott101','Solomon57','Lawrence6','Scott26','Lawrence108')

def read(p):return json.loads((ROOT/p).read_text('utf8'))
def bind(p):
    f=ROOT/p;h=hashlib.sha256()
    with f.open('rb') as stream:
        for b in iter(lambda:stream.read(1<<20),b''):h.update(b)
    return dict(path=p,bytes=f.stat().st_size,sha256=h.hexdigest())
def sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def gone(pid,birth):
    try:return psutil.Process(pid).create_time()!=birth
    except psutil.NoSuchProcess:return True
def check(b):
    actual=bind(b['path']);assert actual==b,b['path'];BINDINGS[b['path']]=b
def add(p):
    b=bind(p);BINDINGS[p]=b;return b
def save(n,d):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)
BINDINGS={}

def main():
    start=time.monotonic();assert psutil.virtual_memory().available>2<<30
    execution=read(NS+'/execution_plan_v1.json')
    for b in execution['source_bindings']+execution['protected_bindings']+[execution['encoder_binding'],execution['prior_handoff_binding']]:check(b)
    add(NS+'/execution_plan_v1.json');add('assets/audit_c010_E9_six_source_materials_v1.py')
    private=read(PAIR+'/private_components_and_answers_v1.json');protocol=read(PAIR+'/protocol_v1.json')
    for b in (protocol['private_binding'],protocol['payload_binding']):check(b)
    geometry=read(GEOM+'/geometry_plan_v1.json');check(geometry['payload_binding']);add(GEOM+'/geometry_plan_v1.json')
    sources=private['sources'];assert len(sources)==6 and len({s['source_id'] for s in sources})==6 and len({s['speaker'] for s in sources})==4
    with np.load(ROOT/geometry['payload_binding']['path'],allow_pickle=False) as z:
        geo={k:z[k].copy() for k in ('quaternions','raw_faces','display_faces')}
    comp={c['composition_id']:c for c in private['compositions']}
    gc={c['composition_id']:c for c in geometry['compositions']}
    ffmpeg=shutil.which('ffmpeg');assert ffmpeg
    trials=[];source_rows=[];processes=[];motions=[];conditions={'original':Counter(),'swapped':Counter()};combinations=Counter();original_sides=Counter()
    common=None;lights=None;new_stills=[];all_pngs=set()
    for si,name in enumerate(NAMES):
        s=sources[si];assert s['source_index']==si
        check(s['audio_binding'])
        with wave.open(str(ROOT/s['audio_binding']['path']),'rb') as w:
            assert (w.getframerate(),w.getnchannels(),w.getsampwidth())==(16000,1,2)
            w.setpos(106666);raw_PCM=w.readframes(64000);assert len(raw_PCM)==128000
        pcm_sha=hashlib.sha256(raw_PCM).hexdigest();payloads=[];renders=[];audio=[];source_trials=[]
        for ai,seed in enumerate((144123,244123)):
            assert time.monotonic()-start<240 and not (OUT/'STOP.json').exists()
            if si==0:
                n=('logs/c010_E9_Wayne22_pair_preview_20261021','logs/c010_E9_Wayne22_E2_pair_preview_20261021')[ai]
                mn=NS+f'/anchor_E{ai+1}'
            else:n=f'logs/c010_E9_{name}_two_anchor_20261021/anchor_E{ai+1}';mn=n
            p=read(n+'/render_plan_v1.json');r=read(n+'/render_receipt_v1.json')
            e=read(n+'/encoding_and_decode_receipt_v1.json');m=read(mn+'/lossless_encoding_and_decode_receipt_v1.json')
            for f in ('render_plan_v1.json','render_receipt_v1.json','encoding_and_decode_receipt_v1.json','CPU_process_exit_v1.json'):add(n+'/'+f)
            add(mn+'/lossless_encoding_and_decode_receipt_v1.json')
            for b in p['input_bindings']+[p['payload_binding'],p['PCM_binding']]+e['source_frame_bindings']+[e['source_binding'],e['video_binding'],m['video_binding'],m['source_binding']]:
                if b['path'] not in BINDINGS:check(b)
                else:assert BINDINGS[b['path']]==b
            assert e['source_frame_bindings']==m['source_frame_bindings'] and len(e['source_frame_bindings'])==240
            all_pngs.update(b['path'] for b in e['source_frame_bindings'])
            assert m['master_RGB_all60_bitwise_equal'] and m['master_PCM_bitwise_equal'] and len(m['input_RGB24_frame_hashes'])==60
            assert m['source_PCM_binding']==e['source_PCM_binding']==p['PCM_binding']
            assert (r['frames'],r['fps'],r['rendered_images'])==(60,15,240) and p['source']==geometry['sources'][si] and p['clip']==s['clip']
            key={k:p[k] for k in ('scene_binding','camera_binding','display_transfer','external_texture_bindings')}
            if common is None:common=key;lights=r['light_state']
            assert key==common and r['light_state']==lights and r['seed']==0 and not r['animated_seed']
            for receipt in (e,m):
                v=next(x for x in receipt['probe']['streams'] if x['codec_type']=='video');a=next(x for x in receipt['probe']['streams'] if x['codec_type']=='audio')
                assert (v['width'],v['height'],int(v['nb_read_frames']),v['r_frame_rate'])==(1920,800,60,'15/1')
                assert float(receipt['probe']['format']['duration'])==4 and float(v['start_time'])==float(a['start_time'])==0
                assert receipt['encoder_returncode']==0 and receipt['encoder_exited_and_reaped'] and gone(receipt['encoder_pid'],receipt['encoder_birth'])
                processes.append(dict(pid=receipt['encoder_pid'],birth=receipt['encoder_birth'],exited=True))
            av=next(x for x in m['probe']['streams'] if x['codec_type']=='audio');vv=next(x for x in m['probe']['streams'] if x['codec_type']=='video')
            assert av['codec_name']=='pcm_s16le' and vv['codec_name']=='ffv1' and vv['pix_fmt']=='bgr0'
            d=m['lossless_decode_process'];assert d['exited_and_reaped'] and d['returncode']==0 and gone(d['pid'],d['birth']);processes.append(d)
            process=read(n+'/CPU_process_exit_v1.json');assert process['returncode']==0 and process['process_exited_and_reaped'] and gone(process['pid'],process['birth']);processes.append(process)
            with wave.open(str(ROOT/p['PCM_binding']['path']),'rb') as w:assert w.readframes(64000)==raw_PCM and w.getnframes()==64000
            if si==0:
                for f in (1,30,60):
                    with Image.open(ROOT/n/f'layout_frame_{f:03}_v1.png') as old,Image.open(ROOT/mn/f'master_layout_frame_{f:03}_v1.png') as new:assert old.tobytes()==new.tobytes()
                with Image.open(ROOT/mn/'decoded_master_frame30_v1.png') as decoded,Image.open(ROOT/n/'layout_frame_030_v1.png') as original:assert decoded.tobytes()==original.tobytes()
                new_stills.append(add(mn+'/decoded_master_frame30_v1.png'))
            else:assert e['input_RGB24_frame_hashes']==m['input_RGB24_frame_hashes']
            with np.load(ROOT/p['payload_binding']['path'],allow_pickle=False) as z:payload={k:z[k].copy() for k in ('quaternions','raw_faces','display_faces')}
            payloads.append(payload);renders.append(r)
            t=next(t for t in private['trials'] if t['source_index']==si and t['anchor_seed']==seed)
            assert t['trial_id']==p['trial_id'] and t['original_side']==('A' if (si+ai)%2==0 else 'B')
            original_sides[t['original_side']]+=1
            cells=[]
            for i,side in enumerate(('A','B')):
                c=comp[t[side]];assert p[side]['composition_id']==c['composition_id']
                assert all(p[side][k]==c[k] for k in ('condition','expression_seed','gesture_seed'))
                g=gc[c['composition_id']]
                assert np.array_equal(payload['quaternions'][i],geo['quaternions'][g['body_index']])
                assert np.array_equal(payload['raw_faces'][i],geo['raw_faces'][g['face_index']]) and np.array_equal(payload['display_faces'][i],geo['display_faces'][g['face_index']])
                for k in ('quaternions','raw_faces','display_faces'):conditions[c['condition']].update([(s['source_id'],k,sha(payload[k][i]))])
                combinations.update([(s['source_id'],c['expression_seed'],c['gesture_seed'])])
                cells.append(dict(side=side,condition=c['condition'],composition_id=c['composition_id'],expression_seed=c['expression_seed'],gesture_seed=c['gesture_seed']))
            assert np.array_equal(payload['raw_faces'][0],payload['raw_faces'][1]) and np.array_equal(payload['display_faces'][0],payload['display_faces'][1])
            decoded_AAC=subprocess.run([ffmpeg,'-v','error','-i',str(ROOT/e['video_binding']['path']),'-map','0:a:0','-f','f32le','pipe:1'],capture_output=True,check=True,timeout=15).stdout
            assert len(decoded_AAC)//4==e['AAC_decoded_samples']==64512;audio.append(decoded_AAC)
            row=dict(source_index=si,source_id=s['source_id'],clip=s['clip'],speaker=s['speaker'],name=name,anchor=ai+1,trial_id=t['trial_id'],original_side=t['original_side'],cells=cells,
                view=e['video_binding'],master=m['video_binding'],source_PCM_binding=p['PCM_binding'],original_PCM_SHA256=pcm_sha,
                render_plan=bind(n+'/render_plan_v1.json'),view_receipt=bind(n+'/encoding_and_decode_receipt_v1.json'),master_receipt=bind(mn+'/lossless_encoding_and_decode_receipt_v1.json'),
                all60_master_RGB_and_original_PCM_bitwise_equal=True,view_is_lossy=True,neutral_blind_trial=False,ratings=0)
            trials.append(row);source_trials.append(t['trial_id'])
        assert np.array_equal(payloads[0]['quaternions'],payloads[1]['quaternions']) and audio[0]==audio[1]
        assert not np.array_equal(payloads[0]['raw_faces'],payloads[1]['raw_faces'])
        for side in ('left','right'):
            a=sorted((x for x in renders[0]['head_hand_observations'] if x['side']==side),key=lambda x:x['frame'])
            b=sorted((x for x in renders[1]['head_hand_observations'] if x['side']==side),key=lambda x:x['frame'])
            assert [x['frame'] for x in a]==[x['frame'] for x in b]==list(range(1,61))
            for bone in ('Bip01 Head','Bip01 L Hand','Bip01 R Hand'):
                error=float(np.max(abs(np.asarray([x['head_and_hands'][bone] for x in a])-np.asarray([x['head_and_hands'][bone] for x in b]))));assert error<1e-12
                motions.append(dict(source_index=si,side=side,bone=bone,max_error_m=error))
        source_rows.append(dict(source_index=si,name=name,clip=s['clip'],speaker=s['speaker'],trials=source_trials,quality_notes=s['quality_notes'],same_two_AAC_decodes=True,
            decoded_AAC_SHA256=hashlib.sha256(audio[0]).hexdigest(),original_PCM_SHA256=pcm_sha))
    assert len(trials)==12 and len(combinations)==24 and set(combinations.values())=={1}
    assert original_sides==Counter(A=6,B=6) and conditions['original']==conditions['swapped']
    assert len(all_pngs)==2880 and len(motions)==36
    for b in execution['protected_bindings']:check(b)
    save('six_source_manifest_and_readback_v1.json',dict(status='PASS_SIX_SOURCE_TWELVE_TRIAL_MEDIA_AND_COMPONENT_AUDIT',
        sources=source_rows,trials=trials,source_clips=6,speakers=4,anchor_trials=12,compositions=24,MP4_files=12,same_layout_FFV1_PCM_masters=12,
        native_PNG_count=2880,master_frame_count=720,new_master_frames_freshly_decoded_this_step=120,
        other600_master_frames_revalidated_by_current_file_SHA_and_prior_full_RGB_receipts=True,
        old_Wayne22_layout_samples_and_new_decoded_frame30_bitwise_equal=True,new_decoded_still_bindings=new_stills,
        original_side_counts=dict(original_sides),original_swapped_component_marginals_exact=True,all_combinations_once=True,
        head_hand_replay=motions,common_scene_cameras_display_transfer_lights_and_render_seed=True,
        all_six_within_source_two_AAC_tracks_freshly_decoded_and_bitwise_equal=True,AAC_samples_with_padding=64512,original_PCM_samples=64000,
        all_source_PCM_crops_bitwise_equal_to_original_WAV=True,owned_processes_gone=True,processes=processes,
        input_bindings=list(BINDINGS.values()),protected_bindings=execution['protected_bindings'],elapsed_seconds=time.monotonic()-start,
        new_render_calls=0,new_model_calls=0,new_updates=0,ratings=0,pixel_marginals_equal_claimed=False,
        human_readability_or_coordination_accepted=False,naturalness_accepted=False,human_study_ready=False,
        scope='Developer diagnostics using existing E9; explicit labels reveal conditions. Not training, efficacy evidence, or participant-ready material.'))
    print(json.dumps(dict(status='PASS_SIX_SOURCE_TWELVE_TRIAL_MEDIA_AND_COMPONENT_AUDIT',sources=6,speakers=4,trials=12,compositions=24,masters=12,PNG_count=2880,checked_files=len(BINDINGS),seconds=round(time.monotonic()-start,2))))

if __name__=='__main__':main()
