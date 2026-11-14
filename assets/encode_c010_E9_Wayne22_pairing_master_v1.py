# -*- coding: utf-8 -*-
"""Encode the completed CPU render with diagnostic labels and original PCM input."""
from pathlib import Path
import hashlib,json,shutil,subprocess,time,wave,sys
import psutil
from PIL import Image,ImageDraw,ImageFont,ImageStat

ROOT=Path(__file__).resolve().parents[1];ANCHOR=int(sys.argv[1]);assert ANCHOR in (1,2);MODE='master';NS=('logs/c010_E9_Wayne22_pair_preview_20261021','logs/c010_E9_Wayne22_E2_pair_preview_20261021')[ANCHOR-1];OUT=ROOT/'logs/c010_E9_six_source_material_delivery_20261021'/f'anchor_E{ANCHOR}';DEST=OUT.relative_to(ROOT).as_posix()


def read(p):return json.loads((ROOT/p).read_text('utf8'))


def bind(p):
    f=ROOT/p;h=hashlib.sha256()
    with f.open('rb') as stream:
        for b in iter(lambda:stream.read(1<<20),b''):h.update(b)
    return dict(path=p,bytes=f.stat().st_size,sha256=h.hexdigest())


def check(b):assert bind(b['path'])==b,b['path']


def save(n,o):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(o,f,sort_keys=True,allow_nan=False)


def main():
    began=time.monotonic();plan=read(NS+'/render_plan_v1.json');receipt=read(NS+'/render_receipt_v1.json');process=read(NS+'/CPU_process_exit_v1.json')
    assert process['returncode']==0 and process['process_exited_and_reaped'] and receipt['rendered_images']==240
    for b in plan['input_bindings']+[plan['payload_binding']]:check(b)
    assert len(list((ROOT/NS/'frames').glob('*.png')))==240
    rows={(r['side'],r['view'],r['frame']):r for r in receipt['rows']};assert len(rows)==240
    with wave.open(str(ROOT/plan['PCM_binding']['path']),'rb') as wav:assert (wav.getnframes(),wav.getframerate(),wav.getnchannels(),wav.getsampwidth())==(64000,16000,1,2)
    ffmpeg=shutil.which('ffmpeg');ffprobe=shutil.which('ffprobe');assert ffmpeg and ffprobe
    output=OUT/(f'Wayne22_E{ANCHOR}_pairing_'+('lossless_v1.mkv' if MODE=='master' else 'view_v1.mp4'));assert not output.exists()
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',30);small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',22)
    frame_bindings=[];distinct={};frame_hashes=[];sides=[(side,base,label+': '+('Original pairing' if plan[label]['condition']=='original' else 'Swapped gesture')) for side,base,label in [('left',0,'A'),('right',960,'B')]]
    command=[ffmpeg,'-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1920x800','-r','15','-i','pipe:0','-i',str(ROOT/plan['PCM_binding']['path']),
      '-map','0:v:0','-map','1:a:0','-frames:v','60','-threads','2']
    command+=['-c:v','ffv1','-level','3','-pix_fmt','bgr0','-c:a','pcm_s16le'] if MODE=='master' else ['-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-c:a','aac','-b:a','128k']
    command+=['-t','4','-map_metadata','-1']
    if MODE=='view':command+=['-movflags','+faststart']
    command+=[str(output)]
    with (OUT/f'encoding_{MODE}_stderr_v1.txt').open('xb') as log:
        child=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=log)
        birth=psutil.Process(child.pid).create_time()
        try:
            for frame in range(1,61):
                assert time.monotonic()-began<100 and not (OUT/'STOP.json').exists() and not (OUT.parent/'STOP.json').exists()
                layout=Image.new('RGB',(1920,800),'#20252c');draw=ImageDraw.Draw(layout)
                for side,base,label in sides:
                    draw.text((base+20,14),label,font=font,fill='white');draw.text((base+20,54),'Body',font=small,fill='#cad3dc');draw.text((base+500,54),'Face',font=small,fill='#cad3dc')
                    for kind,x,y,res in [('body',base,90,(480,600)),('face',base+480,150,(480,480))]:
                        path=ROOT/rows[(side,kind,frame)]['path'];b=bind(rows[(side,kind,frame)]['path']);frame_bindings.append(b);distinct.setdefault(side+'_'+kind,set()).add(b['sha256'])
                        with Image.open(path) as image:
                            assert image.size==res and image.mode=='RGB' and max(ImageStat.Stat(image).var)>20
                            layout.paste(image,(x,y));assert layout.crop((x,y,x+res[0],y+res[1])).tobytes()==image.tobytes()
                draw.line((959,0,959,800),fill='#53616e',width=2)
                draw.text((20,724),'Wayne22 | same frames100-159 | original4 seconds / 15fps | no motion smoothing',font=small,fill='white')
                draw.text((20,762),f"Same expression seed{plan['A']['expression_seed']} | body seeds144123 / 244123 | diagnostic only, no ratings",font=small,fill='#e2b86d')
                if frame in (1,30,60):
                    with Image.open(ROOT/NS/f'layout_frame_{frame:03}_v1.png') as previous:assert layout.tobytes()==previous.convert('RGB').tobytes()
                    layout.save(OUT/f'{MODE}_layout_frame_{frame:03}_v1.png')
                data=layout.tobytes();frame_hashes.append(hashlib.sha256(data).hexdigest());child.stdin.write(data)
            child.stdin.close();code=child.wait(timeout=30);assert code==0
        finally:
            if child.poll() is None:child.kill();child.wait(timeout=15)
    probe=json.loads(subprocess.run([ffprobe,'-v','error','-count_frames','-show_streams','-show_format','-of','json',str(output)],capture_output=True,check=True,timeout=20).stdout)
    video=next(s for s in probe['streams'] if s['codec_type']=='video');audio=next(s for s in probe['streams'] if s['codec_type']=='audio')
    assert len(probe['streams'])==2 and (video['width'],video['height'])==(1920,800) and int(video['nb_read_frames'])==60 and video['r_frame_rate']=='15/1'
    assert float(probe['format']['duration'])==4 and float(video['start_time'])==float(audio['start_time'])==0
    if MODE=='view':assert float(audio['duration'])==4
    else:assert audio['codec_name']=='pcm_s16le' and video['codec_name']=='ffv1' # Matroska omits stream duration; exact PCM length is checked below.
    subprocess.run([ffmpeg,'-v','error','-i',str(output),'-f','null','-'],capture_output=True,check=True,timeout=20)
    decoded=subprocess.run([ffmpeg,'-v','error','-i',str(output),'-map','0:a:0','-f','f32le','-'],capture_output=True,check=True,timeout=20).stdout
    assert len(decoded)%4==0 and 64000<=len(decoded)//4<=65024
    subprocess.run([ffmpeg,'-v','error','-i',str(output),'-vf','select=eq(n\,29)','-frames:v','1',str(OUT/f'decoded_{MODE}_frame30_v1.png')],capture_output=True,check=True,timeout=20)
    sheets=[];review_font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',17)
    for chunk in range(4 if MODE=='view' else 0):
        sheet=Image.new('RGB',(2400,570),'#20252c');draw=ImageDraw.Draw(sheet)
        for j in range(15):
            frame=chunk*15+j+1;x=(j%5)*480;y=(j//5)*190;draw.text((x+5,y+4),f"{frame:02} | A:{plan['A']['condition']} | B:{plan['B']['condition']}",font=review_font,fill='white')
            for side,dx in [('left',0),('right',240)]:
                for kind,dx2,dy,size in [('body',0,28,(120,150)),('face',120,43,(120,120))]:
                    with Image.open(ROOT/rows[(side,kind,frame)]['path']) as image:sheet.paste(image.resize(size,Image.Resampling.LANCZOS),(x+dx+dx2,y+dy))
        name=f'all_frames_review_sheet_{chunk+1}_v1.png';sheet.save(OUT/name);sheets.append(bind(NS+'/'+name))
    master_exact=False;pcm_exact=False;lossless_decode_process=None
    if MODE=='master':
        with wave.open(str(ROOT/plan['PCM_binding']['path']),'rb') as w:reference_PCM=w.readframes(64000)
        actual_PCM=subprocess.run([ffmpeg,'-v','error','-i',str(output),'-map','0:a:0','-f','s16le','pipe:1'],capture_output=True,check=True,timeout=20).stdout
        assert actual_PCM==reference_PCM and len(actual_PCM)==128000;pcm_exact=True
        with (OUT/'lossless_RGB_decode_stderr_v1.txt').open('xb') as log:
            decoder=subprocess.Popen([ffmpeg,'-v','error','-hwaccel','none','-threads','2','-i',str(output),'-map','0:v:0','-vsync','0','-frames:v','60','-f','rawvideo','-pix_fmt','rgb24','pipe:1'],stdout=subprocess.PIPE,stderr=log)
            decoder_birth=psutil.Process(decoder.pid).create_time()
            try:
                for i in range(60):
                    assert time.monotonic()-began<100 and not (OUT/'STOP.json').exists() and not (OUT.parent/'STOP.json').exists()
                    data=decoder.stdout.read(1920*800*3);assert len(data)==1920*800*3 and hashlib.sha256(data).hexdigest()==frame_hashes[i]
                assert decoder.stdout.read(1)==b'';decoder.stdout.close();assert decoder.wait(timeout=20)==0;master_exact=True
            finally:
                if decoder.poll() is None:decoder.kill();decoder.wait(timeout=15)
            lossless_decode_process=dict(pid=decoder.pid,birth=decoder_birth,returncode=decoder.returncode,exited_and_reaped=True)
    assert all(len(s)>1 for s in distinct.values())
    for b in plan['input_bindings']+[plan['payload_binding']]+frame_bindings:check(b)
    save('encoding_and_decode_receipt_v1.json' if MODE=='view' else 'lossless_encoding_and_decode_receipt_v1.json',dict(mode=MODE,master_RGB_all60_bitwise_equal=master_exact,master_PCM_bitwise_equal=pcm_exact,input_RGB24_frame_hashes=frame_hashes,lossless_decode_process=lossless_decode_process,status='PASS_WAYNE22_PAIRING_LOSSLESS_MEDIA',source_frame_bindings=frame_bindings,
        all240_images_used=True,unscaled_body_face_pixels_equal_before_encoding=True,probe=probe,video_binding=bind(output.relative_to(ROOT).as_posix()),
        source_PCM_binding=plan['PCM_binding'],PCM_samples=64000,decoded_audio_samples=len(decoded)//4,AAC_decoded_samples=(len(decoded)//4 if MODE=='view' else None),AAC_lossy_not_PCM_byte_exact=(MODE=='view'),
        full_audio_video_decode_passed=True,decoded_frame30_binding=bind(DEST+f'/decoded_{MODE}_frame30_v1.png'),review_sheet_bindings=sheets,
        distinct_raw_frame_hashes={k:len(v) for k,v in distinct.items()},encoder_pid=child.pid,encoder_birth=birth,encoder_returncode=code,encoder_exited_and_reaped=True,
        elapsed_seconds=time.monotonic()-began,source_binding=bind('assets/encode_c010_E9_Wayne22_pairing_master_v1.py'),
        neutral_blind_trial=False,coordination_result=False,naturalness_accepted=False,new_model_calls=0,new_updates=0,ratings=0))
    print(json.dumps(dict(status='PASS_WAYNE22_PAIRING_LOSSLESS_MEDIA',video=output.relative_to(ROOT).as_posix(),seconds=time.monotonic()-began)),flush=True)


if __name__=='__main__':main()
