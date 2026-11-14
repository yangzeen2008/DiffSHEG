# -*- coding: utf-8 -*-
"""Encode only existing native face PNGs: two fixed-gesture expression pairs."""
from pathlib import Path
import hashlib,json,shutil,subprocess,time,wave
import psutil
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]
NS='logs/c010_E9_Wayne22_fixed_gesture_expression_20261021';OUT=ROOT/NS
SCOPE='logs/c010_E9_Wayne22_image_signal_20261021/next_same_gesture_expression_preview_plan_v1.json'


def read(p):return json.loads((ROOT/p).read_text('utf8'))


def bind(p):
    f=Path(p)
    if not f.is_absolute():f=ROOT/f
    h=hashlib.sha256()
    with f.open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
    return dict(path=p,bytes=f.stat().st_size,sha256=h.hexdigest())


def save(n,o):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(o,f,ensure_ascii=False,indent=2,allow_nan=False)


def layout(pair,frame):
    canvas=Image.new('RGB',(960,560),'#20252c');draw=ImageDraw.Draw(canvas)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',26)
    small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
    for i,stream in enumerate(pair['streams']):
        draw.text((i*480+12,12),f"Expression E{i+1} / seed{stream['expression_seed']}",font=font,fill='white')
        path=ROOT/stream['frames'][frame-1]['path']
        with Image.open(path) as image:
            assert image.mode=='RGB' and image.size==(480,480)
            canvas.paste(image,(i*480,52))
            assert canvas.crop((i*480,52,(i+1)*480,532)).tobytes()==image.tobytes()
    draw.text((12,538),f"G{pair['gesture_index']} / seed{pair['gesture_seed']} | same head/body | frames100-159 | original15fps / 4s | diagnostic only",font=small,fill='#e2b86d')
    return canvas


def main():
    start=time.monotonic();assert not OUT.exists() and psutil.virtual_memory().available>1<<30
    assert psutil.disk_usage(str(ROOT)).free>1<<30
    scope=read(SCOPE);authority=read('logs/c010_E9_Wayne22_image_signal_20261021/current_handoff_and_result_v1.json')
    assert authority['next_plan_binding']==bind(SCOPE)
    assert (scope['frames'],scope['fps'],scope['duration_seconds'])==(60,15,4)
    assert len(scope['pairs'])==2 and scope['native_face_resolution']==[480,480]
    assert bind(scope['head_and_hand_identity_binding']['path'])==scope['head_and_hand_identity_binding']
    identity=read(scope['head_and_hand_identity_binding']['path'])
    assert identity['same_gestures_bitwise_in_input_across_anchors'] and all(r['max_position_error_m']==0 for r in identity['head_hand_position_replay'])
    assert bind(scope['PCM_binding']['path'])==scope['PCM_binding']
    with wave.open(str(ROOT/scope['PCM_binding']['path']),'rb') as w:
        assert (w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getnframes())==(1,2,16000,64000)
    inputs=[bind('assets/encode_c010_E9_Wayne22_fixed_gesture_v1.py'),bind(SCOPE),scope['PCM_binding'],scope['head_and_hand_identity_binding']]
    for pair in scope['pairs']:
        assert [s['expression_seed'] for s in pair['streams']]==[144123,244123]
        for stream in pair['streams']:
            assert len(stream['frames'])==60
            for b in stream['frames']:assert bind(b['path'])==b;inputs.append(b)
    ffmpeg=shutil.which('ffmpeg');assert ffmpeg
    capability=subprocess.run([ffmpeg,'-hide_banner','-h','encoder=ffv1'],capture_output=True,check=True,timeout=15).stdout.decode('utf8','replace')
    assert 'bgr0' in capability
    OUT.mkdir()
    save('execution_plan_v1.json',dict(scope_binding=bind(SCOPE),input_bindings=inputs,pairs=scope['pairs'],PCM_binding=scope['PCM_binding'],
        layout_resolution=[960,560],native_face_window=[480,480],face_top=52,frames=60,fps=15,duration_seconds=4,
        master=dict(codec='ffv1',pixel_format='bgr0',audio='pcm_s16le'),viewing_copy=dict(codec='libx264',CRF=12,pixel_format='yuv420p',audio='aac128k'),
        ffmpeg_binding=bind(ffmpeg),ffv1_capability=capability,CPU_seconds=180,RSS_limit_bytes=512<<20,
        resizing=False,tracking=False,smoothing=False,new_model_calls=0,new_updates=0,render_calls=0,ratings=0))
    results=[]
    for pair in scope['pairs']:
        gi=pair['gesture_index'];frame_hashes=[];media={};processes=[]
        for kind in ('master','view'):
            assert time.monotonic()-start<180 and not (OUT/'STOP.json').exists()
            name=f'Wayne22_G{gi}_E1_vs_E2_'+('lossless_v1.mkv' if kind=='master' else 'view_v1.mp4')
            command=[ffmpeg,'-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','960x560','-r','15','-i','pipe:0',
                '-i',str(ROOT/scope['PCM_binding']['path']),'-map','0:v:0','-map','1:a:0','-frames:v','60','-threads','2']
            command+=['-c:v','ffv1','-level','3','-slicecrc','1','-pix_fmt','bgr0','-c:a','pcm_s16le'] if kind=='master' else [
                '-c:v','libx264','-crf','12','-pix_fmt','yuv420p','-c:a','aac','-b:a','128k']
            command+=['-t','4','-map_metadata','-1']
            if kind=='view':command+=['-movflags','+faststart']
            command+=[str(OUT/name)]
            peak=0;began=time.monotonic()
            with (OUT/f'G{gi}_{kind}_stderr_v1.txt').open('xb') as log:
                child=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=log)
                process=psutil.Process(child.pid);birth=process.create_time()
                try:
                    for frame in range(1,61):
                        assert time.monotonic()-start<180 and not (OUT/'STOP.json').exists()
                        peak=max(peak,process.memory_info().rss);assert peak<512<<20
                        image=layout(pair,frame);data=image.tobytes();sha=hashlib.sha256(data).hexdigest()
                        if kind=='master':
                            frame_hashes.append(dict(frame=frame,RGB24_SHA256=sha))
                            if frame in (1,30,60):image.save(OUT/f'G{gi}_raw_layout_{frame:03}_v1.png')
                        else:assert sha==frame_hashes[frame-1]['RGB24_SHA256']
                        child.stdin.write(data)
                    child.stdin.close();code=child.wait(timeout=30);assert code==0
                finally:
                    if child.poll() is None:child.kill();child.wait(timeout=15)
            media[kind]=bind(NS+'/'+name)
            processes.append(dict(kind=kind,pid=child.pid,birth=birth,returncode=child.returncode,exited_and_reaped=True,
                seconds=time.monotonic()-began,peak_RSS_bytes=peak))
        results.append(dict(gesture_index=gi,gesture_seed=pair['gesture_seed'],media=media,input_layout_frame_hashes=frame_hashes,processes=processes))
        print('ENCODED_FIXED_GESTURE G'+str(gi),flush=True)
    for b in inputs:assert bind(b['path'])==b
    save('encoding_receipt_v1.json',dict(status='TWO_FIXED_GESTURE_EXPRESSION_PREVIEWS_ENCODED_AWAITING_DECODE',results=results,
        source_bindings=inputs,all240_native_PNGs_used=True,master_and_view_input_layouts_bitwise_equal=True,
        seconds=time.monotonic()-start,new_model_calls=0,new_updates=0,render_calls=0,ratings=0))
    print(json.dumps(dict(status='ENCODED_TWO_FIXED_GESTURE_PAIRS',seconds=time.monotonic()-start)))


if __name__=='__main__':main()
