# -*- coding: utf-8 -*-
"""Encode the completed CPU render with diagnostic labels and original PCM input."""
from pathlib import Path
import hashlib,json,shutil,subprocess,time,wave
import psutil
from PIL import Image,ImageDraw,ImageFont,ImageStat

ROOT=Path(__file__).resolve().parents[1];NS='logs/c010_E9_Wayne22_E2_pair_preview_20261021';OUT=ROOT/NS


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
    assert len(list((OUT/'frames').glob('*.png')))==240
    rows={(r['side'],r['view'],r['frame']):r for r in receipt['rows']};assert len(rows)==240
    with wave.open(str(ROOT/plan['PCM_binding']['path']),'rb') as wav:assert (wav.getnframes(),wav.getframerate(),wav.getnchannels(),wav.getsampwidth())==(64000,16000,1,2)
    ffmpeg=shutil.which('ffmpeg');ffprobe=shutil.which('ffprobe');assert ffmpeg and ffprobe
    output=OUT/'Wayne22_E2_swapped_vs_original_4s_v1.mp4';assert not output.exists()
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',30);small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',22)
    frame_bindings=[];distinct={};sides=[('left',0,'A: Swapped gesture'),('right',960,'B: Original pairing')]
    command=[ffmpeg,'-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1920x800','-r','15','-i','pipe:0','-i',str(ROOT/plan['PCM_binding']['path']),
      '-map','0:v:0','-map','1:a:0','-frames:v','60','-c:v','libx264','-threads','2','-crf','18','-pix_fmt','yuv420p','-c:a','aac','-b:a','128k','-t','4','-map_metadata','-1','-movflags','+faststart',str(output)]
    with (OUT/'encoding_stderr_v1.txt').open('xb') as log:
        child=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=log)
        birth=psutil.Process(child.pid).create_time()
        try:
            for frame in range(1,61):
                assert time.monotonic()-began<100 and not (OUT/'STOP.json').exists()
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
                draw.text((20,762),'Same expression seed244123 | body seeds144123 / 244123 | diagnostic only, no ratings',font=small,fill='#e2b86d')
                if frame in (1,30,60):layout.save(OUT/f'layout_frame_{frame:03}_v1.png')
                child.stdin.write(layout.tobytes())
            child.stdin.close();code=child.wait(timeout=30);assert code==0
        finally:
            if child.poll() is None:child.kill();child.wait(timeout=15)
    probe=json.loads(subprocess.run([ffprobe,'-v','error','-count_frames','-show_streams','-show_format','-of','json',str(output)],capture_output=True,check=True,timeout=20).stdout)
    video=next(s for s in probe['streams'] if s['codec_type']=='video');audio=next(s for s in probe['streams'] if s['codec_type']=='audio')
    assert len(probe['streams'])==2 and (video['width'],video['height'])==(1920,800) and int(video['nb_read_frames'])==60 and video['r_frame_rate']=='15/1'
    assert float(probe['format']['duration'])==4 and float(video['start_time'])==float(audio['start_time'])==0 and float(audio['duration'])==4
    subprocess.run([ffmpeg,'-v','error','-i',str(output),'-f','null','-'],capture_output=True,check=True,timeout=20)
    decoded=subprocess.run([ffmpeg,'-v','error','-i',str(output),'-map','0:a:0','-f','f32le','-'],capture_output=True,check=True,timeout=20).stdout
    assert len(decoded)%4==0 and 64000<=len(decoded)//4<=65024
    subprocess.run([ffmpeg,'-v','error','-i',str(output),'-vf','select=eq(n\,29)','-frames:v','1',str(OUT/'decoded_video_frame30_v1.png')],capture_output=True,check=True,timeout=20)
    sheets=[];review_font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',17)
    for chunk in range(4):
        sheet=Image.new('RGB',(2400,570),'#20252c');draw=ImageDraw.Draw(sheet)
        for j in range(15):
            frame=chunk*15+j+1;x=(j%5)*480;y=(j//5)*190;draw.text((x+5,y+4),f'{frame:02} | swapped body/face | original body/face',font=review_font,fill='white')
            for side,dx in [('left',0),('right',240)]:
                for kind,dx2,dy,size in [('body',0,28,(120,150)),('face',120,43,(120,120))]:
                    with Image.open(ROOT/rows[(side,kind,frame)]['path']) as image:sheet.paste(image.resize(size,Image.Resampling.LANCZOS),(x+dx+dx2,y+dy))
        name=f'all_frames_review_sheet_{chunk+1}_v1.png';sheet.save(OUT/name);sheets.append(bind(NS+'/'+name))
    assert all(len(s)>1 for s in distinct.values())
    for b in plan['input_bindings']+[plan['payload_binding']]+frame_bindings:check(b)
    save('encoding_and_decode_receipt_v1.json',dict(status='PASS_E9_WAYNE22_E2_PAIR_DIAGNOSTIC_AUDIO_VIDEO',source_frame_bindings=frame_bindings,
        all240_images_used=True,unscaled_body_face_pixels_equal_before_encoding=True,probe=probe,video_binding=bind(NS+'/Wayne22_E2_swapped_vs_original_4s_v1.mp4'),
        source_PCM_binding=plan['PCM_binding'],PCM_samples=64000,AAC_decoded_samples=len(decoded)//4,AAC_lossy_not_PCM_byte_exact=True,
        full_audio_video_decode_passed=True,decoded_frame30_binding=bind(NS+'/decoded_video_frame30_v1.png'),review_sheet_bindings=sheets,
        distinct_raw_frame_hashes={k:len(v) for k,v in distinct.items()},encoder_pid=child.pid,encoder_birth=birth,encoder_returncode=code,encoder_exited_and_reaped=True,
        elapsed_seconds=time.monotonic()-began,source_binding=bind('assets/encode_c010_E9_Wayne22_E2_pair_preview_v1.py'),
        neutral_blind_trial=False,coordination_result=False,naturalness_accepted=False,new_model_calls=0,new_updates=0,ratings=0))
    print(json.dumps(dict(status='PASS_E9_WAYNE22_E2_PAIR_DIAGNOSTIC_AUDIO_VIDEO',video=NS+'/Wayne22_E2_swapped_vs_original_4s_v1.mp4',seconds=time.monotonic()-began)),flush=True)


if __name__=='__main__':main()
