# -*- coding: utf-8 -*-
"""Read back actual two-anchor outputs; audit exact component reuse and shared media."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import shutil
import subprocess

import numpy as np
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]
OLD='logs/c010_E9_Lawrence108_two_anchor_20261021/anchor_E1'
NS='logs/c010_E9_Lawrence108_two_anchor_20261021/anchor_E2'
OUT=ROOT/'logs/c010_E9_Lawrence108_two_anchor_20261021'


def read(p):return json.loads((ROOT/p).read_text('utf8'))


def bind(p):
    path=Path(p)
    if not path.is_absolute():path=ROOT/path
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return dict(path=p,bytes=path.stat().st_size,sha256=h.hexdigest())


def sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def main():
    plans=[read(n+'/render_plan_v1.json') for n in (OLD,NS)]
    renders=[read(n+'/render_receipt_v1.json') for n in (OLD,NS)]
    encodings=[read(n+'/encoding_and_decode_receipt_v1.json') for n in (OLD,NS)]
    inputs=[]
    for n,p,e in zip((OLD,NS),plans,encodings):
        inputs+=[bind(n+'/render_plan_v1.json'),bind(n+'/render_receipt_v1.json'),bind(n+'/encoding_and_decode_receipt_v1.json')]
        for b in p['input_bindings']+[p['payload_binding']]+e['source_frame_bindings']+[e['video_binding']]:
            assert bind(b['path'])==b,b['path']
    masters=[]
    for n,e in zip((OLD,NS),encodings):
        m=read(n+'/lossless_encoding_and_decode_receipt_v1.json')
        assert m['mode']=='master' and m['master_RGB_all60_bitwise_equal'] and m['master_PCM_bitwise_equal']
        assert m['input_RGB24_frame_hashes']==e['input_RGB24_frame_hashes']
        assert m['source_PCM_binding']==e['source_PCM_binding']
        assert bind(m['video_binding']['path'])==m['video_binding']
        inputs += [bind(n+'/lossless_encoding_and_decode_receipt_v1.json'),m['video_binding']]
        masters.append(m['video_binding'])
    for field in ('clip','source','frames','fps','scene_binding','camera_binding','PCM_binding','display_transfer','external_texture_bindings'):
        assert plans[0][field]==plans[1][field],field
    assert plans[0]['B']['condition']=='original' and plans[1]['A']['condition']=='original'
    assert plans[0]['A']['condition']=='swapped' and plans[1]['B']['condition']=='swapped'
    payload=[]
    for p in plans:
        with np.load(ROOT/p['payload_binding']['path'],allow_pickle=False) as z:
            payload.append({key:z[key].copy() for key in ('quaternions','raw_faces','display_faces')})
    assert np.array_equal(payload[0]['quaternions'],payload[1]['quaternions'])
    assert not np.array_equal(payload[0]['raw_faces'],payload[1]['raw_faces'])
    assert not np.array_equal(payload[0]['display_faces'],payload[1]['display_faces'])
    conditions={'original':Counter(),'swapped':Counter()}
    combinations=[]
    for anchor,p,a in zip((1,2),plans,payload):
        assert np.array_equal(a['raw_faces'][0],a['raw_faces'][1])
        assert np.array_equal(a['display_faces'][0],a['display_faces'][1])
        for side,i in (('A',0),('B',1)):
            c=p[side]
            assert c['expression_seed']==(144123 if anchor==1 else 244123)
            assert c['gesture_seed']==(244123 if i==0 else 144123)
            conditions[c['condition']].update(['raw_expression_'+sha(a['raw_faces'][i]),
                'applied_expression_'+sha(a['display_faces'][i]),'body_world_quaternion_'+sha(a['quaternions'][i])])
            combinations.append(dict(anchor=anchor,side=side,condition=c['condition'],
                expression_seed=c['expression_seed'],gesture_seed=c['gesture_seed'],
                composition_id=c['composition_id'],expression_SHA256=sha(a['raw_faces'][i]),
                display_expression_SHA256=sha(a['display_faces'][i]),body_SHA256=sha(a['quaternions'][i])))
    assert conditions['original']==conditions['swapped'] and set(conditions['original'].values())=={1}
    assert len({(c['expression_seed'],c['gesture_seed']) for c in combinations})==4
    assert renders[0]['light_state']==renders[1]['light_state']
    assert renders[0]['CPU_threads']==renders[1]['CPU_threads']==4
    assert renders[0]['seed']==renders[1]['seed']==0 and not renders[0]['animated_seed'] and not renders[1]['animated_seed']
    motion_error=[]
    for side in ('left','right'):
        first=sorted((r for r in renders[0]['head_hand_observations'] if r['side']==side),key=lambda r:r['frame'])
        second=sorted((r for r in renders[1]['head_hand_observations'] if r['side']==side),key=lambda r:r['frame'])
        assert [r['frame'] for r in first]==[r['frame'] for r in second]==list(range(1,61))
        for bone in ('Bip01 Head','Bip01 L Hand','Bip01 R Hand'):
            error=float(np.max(abs(np.array([r['head_and_hands'][bone] for r in first])-np.array([r['head_and_hands'][bone] for r in second]))))
            assert error<1e-12
            motion_error.append(dict(side=side,bone=bone,max_position_error_m=error))
    ffmpeg=shutil.which('ffmpeg');assert ffmpeg
    decoded=[]
    for e in encodings:
        data=subprocess.run([ffmpeg,'-v','error','-i',str(ROOT/e['video_binding']['path']),'-map','0:a:0','-f','f32le','-'],
            capture_output=True,check=True,timeout=20).stdout
        assert len(data)%4==0 and 64000<=len(data)//4<=65024
        decoded.append(data)
    assert decoded[0]==decoded[1]
    changed=[]
    for side in ('left','right'):
        for view in ('body','face'):
            differing=0
            for frame in range(1,61):
                image0=ROOT/OLD/'frames'/f'{side}_{view}_{frame:03}.png'
                image1=ROOT/NS/'frames'/f'{side}_{view}_{frame:03}.png'
                with Image.open(image0) as a,Image.open(image1) as b:
                    assert a.size==b.size and a.mode==b.mode=='RGB'
                    differing+=a.tobytes()!=b.tobytes()
            assert differing>0
            changed.append(dict(side=side,view=view,frames_with_changed_pixels_between_expression_anchors=differing,
                                perceptibility_accepted=False))
    # Static review only: body shrunk for layout, face retained at native480px. No animation changed.
    chart=Image.new('RGB',(1440,1090),'#20252c');draw=ImageDraw.Draw(chart)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',25)
    small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',19)
    for row,n in enumerate((OLD,NS)):
        for col,side in enumerate(('right','left')):
            x=col*720;y=row*525
            condition='Original' if row==col else 'Swapped'
            draw.text((x+10,y+9),f'E{row+1} / G{col+1}: {condition}',font=font,fill='white')
            with Image.open(ROOT/n/'frames'/f'{side}_body_030.png') as a:
                chart.paste(a.resize((240,300),Image.Resampling.LANCZOS),(x,y+115))
            with Image.open(ROOT/n/'frames'/f'{side}_face_030.png') as a:
                assert a.size==(480,480);chart.paste(a,(x+240,y+40))
    draw.text((10,1057),'Lawrence108 frame30 | same speech/time | rows: expression anchor, columns: gesture | diagnostic, not ratings',font=small,fill='#e2b86d')
    chart_path='logs/c010_E9_Lawrence108_two_anchor_20261021/four_compositions_frame30_v1.png'
    assert not (ROOT/chart_path).exists();chart.save(ROOT/chart_path)
    result=dict(status='PASS_REAL_RENDERED_LAWRENCE108_FOUR_COMPOSITION_COMPONENT_AND_MEDIA_IDENTITY',
        input_bindings=inputs,lossless_master_bindings=masters,all120_master_frames_and_PCM_bitwise_equal=True,verifier_binding=bind('assets/verify_c010_E9_Lawrence108_four_compositions_v1.py'),
        combinations=combinations,condition_component_counts={key:dict(value) for key,value in conditions.items()},
        original_and_swapped_component_marginals_exact=True,original_side_E1='B',original_side_E2='A',
        all_four_combinations_once=True,head_hand_position_replay=motion_error,
        same_gestures_bitwise_in_input_across_anchors=True,same_raw_and_applied_expression_within_each_anchor=True,
        common_scene_camera_material_lights_and_render_seed=True,
        two_decoded_AAC_audio_payloads_bitwise_equal=True,decoded_audio_samples=len(decoded[0])//4,
        decoded_audio_payload_SHA256=hashlib.sha256(decoded[0]).hexdigest(),
        changed_pixel_frame_counts=changed,chart_binding=bind(chart_path),
        chart_body_resize_for_static_review_only=True,chart_face_native_pixels=True,
        pixel_marginals_equal_claimed=False,coordination_or_quality_accepted=False,human_study_ready=False,ratings=0)
    with (OUT/'four_composition_readback_v1.json').open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(dict(status=result['status'],chart=chart_path,audio_samples=result['decoded_audio_samples'],changed=changed)))


if __name__=='__main__':main()
