# -*- coding: utf-8 -*-
"""Build only the existing one-trial media and a minimal DEBUG-only browser package."""
from pathlib import Path
import hashlib,json,shutil,subprocess,time
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];NS='logs/c010_local_rehearsal_20261021';OUT=ROOT/NS;PACKAGE=OUT/'package'
FIRST='logs/c010_first_manifest_trial_20261021';PROTOCOL='logs/c010_coordination_pretest_protocol_retry1_20261021';SELF='assets/build_c010_local_rehearsal_v1.py'
def read(p):return json.loads((ROOT/p).read_text('utf8'))
def bind(p):
    p=Path(p);path=p if p.is_absolute() else ROOT/p;h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return dict(path=p.as_posix(),bytes=path.stat().st_size,sha256=h.hexdigest())
def check(b):assert bind(b['path'])==b,b['path']
def save(n,o):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(o,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
def main():
    assert not OUT.exists();started=time.monotonic();protocol=read(PROTOCOL+'/protocol_v1.json');prior=read(FIRST+'/current_handoff_and_result_v1.json');encoded=read(prior['encoding_binding']['path']);render=read(prior['render_binding']['path'])
    templates=[f'assets/c010_rehearsal/{n}' for n in ('index.html','style.css','app.js')]
    inputs=[bind(SELF),bind(PROTOCOL+'/protocol_v1.json')]+[prior[k] for k in ('video_binding','PCM_binding','encoding_binding','render_binding')]+[bind(p) for p in templates]
    for b in inputs+encoded['frame_bindings']:check(b)
    OUT.mkdir();PACKAGE.mkdir();(PACKAGE/'media').mkdir()
    media_name='v_'+hashlib.sha256(('C010_media_v1|'+prior['trial_id']).encode()).hexdigest()[:24]+'.mp4';destination=PACKAGE/'media'/media_name
    ffmpeg=shutil.which('ffmpeg');ffprobe=shutil.which('ffprobe');assert ffmpeg and ffprobe
    command=[ffmpeg,'-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1920x800','-r','15','-i','pipe:0','-i',str(ROOT/prior['video_binding']['path']),
        '-map','0:v:0','-map','1:a:0','-frames:v','60','-c:v','libx264','-threads','2','-crf','18','-pix_fmt','yuv420p','-c:a','copy','-t','4','-map_metadata','-1','-movflags','+faststart',str(destination)]
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',30);small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',22);rows={(r['frame'],r['side'],r['view']):r for r in render['rows']}
    with (OUT/'encoding_stderr_v1.txt').open('xb') as log:
        child=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=log)
        try:
            for frame in range(1,61):
                assert time.monotonic()-started<120 and not (OUT/'STOP.json').exists()
                layout=Image.new('RGB',(1920,800),'#20252c');draw=ImageDraw.Draw(layout)
                for side,base,label in (('left',0,'A'),('right',960,'B')):
                    draw.text((base+20,14),label,font=font,fill='white');draw.text((base+20,54),'Body',font=small,fill='#cad3dc');draw.text((base+500,54),'Face',font=small,fill='#cad3dc')
                    for kind,x,y,size in (('body',base,90,(480,600)),('face',base+480,150,(480,480))):
                        with Image.open(ROOT/rows[(frame,side,kind)]['path']) as image:
                            assert image.size==size;layout.paste(image,(x,y));assert layout.crop((x,y,x+size[0],y+size[1])).tobytes()==image.tobytes()
                draw.line((959,0,959,800),fill='#53616e',width=2)
                draw.text((20,724),'Compare how facial expressions and gestures work together.',font=small,fill='white')
                draw.text((20,762),'Choose A, B, about the same, or cannot judge.',font=small,fill='#cad3dc')
                if frame==1:layout.save(PACKAGE/'poster.png')
                child.stdin.write(layout.tobytes())
            child.stdin.close();code=child.wait(timeout=60);assert code==0
        finally:
            if child.poll() is None:child.kill();child.wait(timeout=15)
    def audio_hash(p):return subprocess.run([ffmpeg,'-v','error','-i',str(p),'-map','0:a:0','-c','copy','-f','hash','-hash','sha256','-'],capture_output=True,check=True,timeout=30).stdout.decode().strip()
    assert audio_hash(destination)==encoded['audio_packet_hash']
    probe=json.loads(subprocess.run([ffprobe,'-v','error','-count_frames','-show_streams','-show_format','-of','json',str(destination)],capture_output=True,check=True,timeout=30).stdout)
    v=next(s for s in probe['streams'] if s['codec_type']=='video');a=next(s for s in probe['streams'] if s['codec_type']=='audio')
    assert len(probe['streams'])==2 and int(v['nb_read_frames'])==60 and v['r_frame_rate']=='15/1' and (v['width'],v['height'])==(1920,800)
    assert float(probe['format']['duration'])==float(a['duration'])==4 and float(v['start_time'])==float(a['start_time'])==0
    subprocess.run([ffmpeg,'-v','error','-i',str(destination),'-f','null','-'],capture_output=True,check=True,timeout=30)
    subprocess.run([ffmpeg,'-v','error','-i',str(destination),'-vf','select=eq(n\,29)','-frames:v','1',str(OUT/'decoded_neutral_frame30_v1.png')],capture_output=True,check=True,timeout=30)
    for source in templates:shutil.copyfile(ROOT/source,PACKAGE/Path(source).name)
    config=dict(mode='DEBUG',trial_id=prior['trial_id'],protocol_sha256=bind(PROTOCOL+'/protocol_v1.json')['sha256'],media_sha256=bind(destination.relative_to(ROOT))['sha256'],
        media_path='/media/'+media_name,poster_path='/poster.png',duration_seconds=4,fps=15,question=protocol['question'],instructions=protocol['instructions'],choices=protocol['choices'])
    with (PACKAGE/'public_config.json').open('x',encoding='utf8') as f:json.dump(config,f,ensure_ascii=False,sort_keys=True)
    files=[bind(p.relative_to(ROOT)) for p in sorted(PACKAGE.rglob('*')) if p.is_file()]
    assert len(files)==6
    for name in ('index.html','style.css','app.js','public_config.json'):
        data=(PACKAGE/name).read_text('utf8');assert all(term not in data for term in ('matched_side','shuffled_gesture_seed','anchor_seed','capture_binding','answer_key','source_index','recipe'))
    for b in inputs+encoded['frame_bindings']:check(b)
    save('package_manifest_v1.json',dict(status='ONE_MEDIA_DEBUG_PACKAGE_BUILT_NOT_BROWSER_VERIFIED',input_bindings=inputs,package_files=files,
        media_binding=bind(destination.relative_to(ROOT)),protocol_binding=bind(PROTOCOL+'/protocol_v1.json'),trial_id=prior['trial_id'],
        neutral_footer_only_rendered_panels_exact_before_encoding=True,copied_AAC_packet_hash=audio_hash(destination),probe=probe,
        full_decode_passed=True,original_left_right_preserved=True,render_calls=0,new_model_calls=0,new_updates=0,human_responses=0,
        participant_release_ready=False,elapsed_seconds=time.monotonic()-started))
    print(json.dumps(dict(status='DEBUG_PACKAGE_BUILT',package=PACKAGE.relative_to(ROOT).as_posix(),media_bytes=destination.stat().st_size)))
if __name__=='__main__':main()
