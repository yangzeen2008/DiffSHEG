# -*- coding: utf-8 -*-
"""Compose all240 real frames into one neutral-labelled trial, exact source AAC copy."""
from pathlib import Path
import hashlib,json,shutil,subprocess,time,statistics
import psutil
from PIL import Image,ImageDraw,ImageFont,ImageStat
ROOT=Path(__file__).resolve().parents[1];NS='logs/c010_first_manifest_trial_20261021';OUT=ROOT/NS
SELF='assets/encode_c010_first_manifest_trial_v1.py';AUDIO='logs/c010_fixed_pair_audio_alignment_20261021'
def read(p):return json.loads((ROOT/p).read_text('utf8'))
def bind(p):
    path=Path(p);path=path if path.is_absolute() else ROOT/path;h=hashlib.sha256()
    with path.open('rb') as f:
        for c in iter(lambda:f.read(1<<20),b''):h.update(c)
    return dict(path=p,bytes=path.stat().st_size,sha256=h.hexdigest())
def check(b):assert bind(b['path'])==b,b['path']
def save(n,o):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(o,f,sort_keys=True,allow_nan=False)
    return bind(NS+'/'+n)
def main():
    plan=read(NS+'/render_plan_v1.json');r=read(NS+'/render_receipt_v1.json');process=read(NS+'/CPU_process_exit_v1.json');old_audio=read(AUDIO+'/current_handoff_and_result_v2.json')
    assert process['returncode']==0 and process['process_exited_and_reaped'] and r['rendered_images']==240 and r['trial_id']==plan['trial_id']
    assert old_audio['PCM_binding']==plan['PCM_binding'] and old_audio['motion_audio_source_correspondence_verified']
    inputs=plan['input_bindings']+[bind(SELF),old_audio['video_binding'],old_audio['PCM_binding'],bind(AUDIO+'/current_handoff_and_result_v2.json')]
    for b in inputs:check(b)
    assert len(list((OUT/'frames').glob('*.png')))==240
    rows={(a['frame'],a['side'],a['view']):a for a in r['rows']};assert len(rows)==240
    ffmpeg=shutil.which('ffmpeg');ffprobe=shutil.which('ffprobe');assert ffmpeg and ffprobe
    output=OUT/'first_trial_shared_layout_with_audio_v1.mp4';assert not output.exists()
    start=time.monotonic();frame_bindings=[];raw_pixels_unchanged=True;distinct={};font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',30);small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',22)
    command=[ffmpeg,'-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1920x800','-r','15','-i','pipe:0','-i',str(ROOT/old_audio['video_binding']['path']),
        '-map','0:v:0','-map','1:a:0','-frames:v','60','-c:v','libx264','-threads','2','-crf','18','-pix_fmt','yuv420p','-c:a','copy','-t','4','-movflags','+faststart',str(output)]
    with (OUT/'encoding_stderr_v1.txt').open('xb') as log:
        child=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=log)
        encoder_birth=psutil.Process(child.pid).create_time()
        try:
            for frame in range(1,61):
                assert time.monotonic()-start<120 and not (OUT/'STOP.json').exists()
                layout=Image.new('RGB',(1920,800),'#20252c');draw=ImageDraw.Draw(layout)
                for side,base,label in (('left',0,'A'),('right',960,'B')):
                    draw.text((base+20,14),label,font=font,fill='white');draw.text((base+20,54),'Body',font=small,fill='#cad3dc');draw.text((base+500,54),'Face',font=small,fill='#cad3dc')
                    for kind,x,y,res in (('body',base,90,(480,600)),('face',base+480,150,(480,480))):
                        row=rows[(frame,side,kind)];path=ROOT/row['path'];b=bind(row['path']);frame_bindings.append(b);distinct.setdefault(side+'_'+kind,set()).add(b['sha256'])
                        with Image.open(path) as image:
                            assert image.size==res and image.mode=='RGB' and max(ImageStat.Stat(image).var)>20
                            layout.paste(image,(x,y));assert layout.crop((x,y,x+res[0],y+res[1])).tobytes()==image.tobytes()
                draw.line((959,0,959,800),fill='#53616e',width=2)
                draw.text((20,724),'Same source audio | 60 frames / 15 fps | fixed common cameras and lighting',font=small,fill='white')
                draw.text((20,762),'Diagnostic preview | no subjective ratings or coordination result',font=small,fill='#e2b86d')
                if frame in (1,30,60):layout.save(OUT/f'layout_frame_{frame:03}_v1.png')
                child.stdin.write(layout.tobytes())
            child.stdin.close();code=child.wait(timeout=60);assert code==0
        finally:
            if child.poll() is None:child.kill();child.wait(timeout=15)
    assert all(len(v)>1 for v in distinct.values())
    probe=json.loads(subprocess.run([ffprobe,'-v','error','-count_frames','-show_streams','-show_format','-of','json',str(output)],capture_output=True,check=True,timeout=30).stdout)
    video=next(s for s in probe['streams'] if s['codec_type']=='video');audio=next(s for s in probe['streams'] if s['codec_type']=='audio')
    assert len(probe['streams'])==2 and (video['width'],video['height'])==(1920,800) and video['r_frame_rate']=='15/1' and int(video['nb_read_frames'])==60
    assert float(probe['format']['duration'])==4 and float(video['start_time'])==float(audio['start_time'])==0 and float(audio['duration'])==4
    def packet_hash(path):return subprocess.run([ffmpeg,'-v','error','-i',str(path),'-map','0:a:0','-c','copy','-f','hash','-hash','sha256','-'],capture_output=True,check=True,timeout=30).stdout.decode().strip()
    old_hash=packet_hash(ROOT/old_audio['video_binding']['path']);assert packet_hash(output)==old_hash
    subprocess.run([ffmpeg,'-v','error','-i',str(output),'-f','null','-'],capture_output=True,check=True,timeout=30)
    decoded=subprocess.run([ffmpeg,'-v','error','-i',str(output),'-map','0:a:0','-f','f32le','-'],capture_output=True,check=True,timeout=30).stdout
    assert len(decoded)%4==0 and len(decoded)//4==64512,'Same known AAC native tail padding'
    subprocess.run([ffmpeg,'-v','error','-i',str(output),'-vf','select=eq(n\,29)','-frames:v','1',str(OUT/'decoded_video_frame30_v1.png')],capture_output=True,check=True,timeout=30)
    # Every time and every view appear in four sheets, avoiding selected-frame-only review.
    review_font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',17);sheets=[]
    for chunk in range(4):
        sheet=Image.new('RGB',(2400,570),'#20252c');d=ImageDraw.Draw(sheet)
        for j in range(15):
            frame=chunk*15+j+1;x=(j%5)*480;y=(j//5)*190;d.text((x+5,y+4),f'Frame {frame:02} | A body/face | B body/face',font=review_font,fill='white')
            for side,dx in (('left',0),('right',240)):
                for kind,dx2,dy,size in (('body',0,28,(120,150)),('face',120,43,(120,120))):
                    with Image.open(ROOT/rows[(frame,side,kind)]['path']) as image:sheet.paste(image.resize(size,Image.Resampling.LANCZOS),(x+dx+dx2,y+dy))
        name=f'all_frames_review_sheet_{chunk+1}_v1.png';sheet.save(OUT/name);sheets.append(bind(NS+'/'+name))
    observations={(a['side'],a['frame']):a['head_and_hands'] for a in r['head_hand_observations']};max_delta=0
    import math
    for side in ('left','right'):
        for frame in range(2,61):
            for bone in ('Bip01 Head','Bip01 L Hand','Bip01 R Hand'):max_delta=max(max_delta,math.dist(observations[(side,frame)][bone],observations[(side,frame-1)][bone]))
    for b in inputs+frame_bindings:check(b)
    means={kind:statistics.mean(a['elapsed_seconds'] for a in r['rows'] if a['view']==kind) for kind in ('body','face')}
    save('encoding_and_decode_receipt_v1.json',dict(status='PASS_ONE_SHARED_LAYOUT_AUDIO_TRIAL_ENCODE_AND_DECODE',input_bindings=inputs,frame_bindings=frame_bindings,
        original_left_right_trial_assignment_preserved=True,labels=['A','B'],method_and_matched_status_not_in_video_labels=True,
        before_encoding_body_face_pixels_unscaled_and_exact=True,all_240_rendered_images_included=True,probe=probe,
        distinct_raw_frame_hashes={k:len(v) for k,v in distinct.items()},source_AAC_packet_hash_unchanged=True,audio_packet_hash=old_hash,
        source_PCM_binding=plan['PCM_binding'],audio_PCM_samples=64000,native_AAC_decoded_samples=64512,AAC_native_tail_padding_samples=512,
        AAC_lossy_not_byte_equal_to_PCM=True,full_video_audio_decode_passed=True,decoded_frame30_binding=bind(NS+'/decoded_video_frame30_v1.png'),
        video_binding=bind(NS+'/first_trial_shared_layout_with_audio_v1.mp4'),review_sheet_bindings=sheets,
        max_head_hand_frame_displacement_metres=max_delta,displacement_not_quality_acceptance=True,mean_render_seconds_per_view=means,
        encode_and_check_elapsed_seconds=time.monotonic()-start,new_model_calls=0,new_updates=0,ratings=0,not_secure_blinding=True,
        encoder_pid=child.pid,encoder_birth=encoder_birth,encoder_returncode=code,encoder_exited_and_reaped=True,
        human_study_ready=False,coherence_assessed=False))
    print(json.dumps(dict(status='ONE_TRIAL_VIDEO_COMPLETE',video=NS+'/first_trial_shared_layout_with_audio_v1.mp4',max_head_hand_frame_delta_metres=max_delta,render_seconds_per_view=means)))
if __name__=='__main__':main()
