# -*- coding: utf-8 -*-
"""Existing-PNG neutral same/different stimuli; CPU-only complete RGB/PCM checks."""
from pathlib import Path
import hashlib,json,shutil,subprocess,threading,time,wave
import numpy as np
import psutil
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1]
NS='logs/c010_E9_neutral_readability_package_20261021';OUT=ROOT/NS
SCOPE='logs/c010_E9_six_source_fixed_gesture_20261021/next_CPU_neutral_readability_package_plan_v1.json'
def read(p):return json.loads((ROOT/p).read_text('utf8'))
def bind(p):
    f=ROOT/p;h=hashlib.sha256()
    with f.open('rb') as s:
        for b in iter(lambda:s.read(1<<20),b''):h.update(b)
    return dict(path=p,bytes=f.stat().st_size,sha256=h.hexdigest())
def save(n,x):
    with (OUT/n).open('x',encoding='utf8') as s:json.dump(x,s,indent=2,ensure_ascii=False,allow_nan=False)
def rms(x):return float(np.sqrt(np.mean(x*x)))
def layout(images):
    canvas=Image.new('RGB',(960,560),'#20252c');d=ImageDraw.Draw(canvas)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',26)
    for i,a in enumerate(images):
        d.text((i*480+14,12),'A' if i==0 else 'B',font=font,fill='white');canvas.paste(Image.fromarray(a),(i*480,52))
    return canvas
def main():
    began=time.monotonic();assert not OUT.exists()
    assert psutil.virtual_memory().available>2<<30 and psutil.disk_usage(str(ROOT)).free>3<<30
    scope=read(SCOPE);assert scope['CPU_seconds']==480 and scope['RSS_limit_bytes']==1610612736
    prior=read(scope['execution_plan_binding']['path']);trials=scope['private_trials'];assert len(trials)==24
    assert len({t['trial_id'] for t in trials})==24
    for si in range(6):
        for gi in (1,2):
            subset=[t for t in trials if t['source_index']==si and t['gesture_index']==gi]
            assert len(subset)==2 and {t['private_answer'] for t in subset}=={'same','different'}
    assert sum(t['private_answer']=='same' and t['expression_indices_left_right'][0]==1 for t in trials)==6
    assert sum(t['private_answer']=='different' and t['expression_indices_left_right'][0]==1 for t in trials)==6
    inputs=prior['input_bindings']+[scope['execution_plan_binding'],scope['media_result_binding'],bind(SCOPE),bind('assets/build_c010_E9_neutral_readability_media_v1.py')]
    unique={b['path']:b for b in inputs}
    for b in unique.values():assert bind(b['path'])==b,b['path']
    pairs={(p['source_index'],p['gesture_index']):p for p in prior['pairs']}
    ffmpeg=shutil.which('ffmpeg');ffprobe=shutil.which('ffprobe');assert ffmpeg and ffprobe
    OUT.mkdir();(OUT/'public'/'media').mkdir(parents=True);(OUT/'private_masters').mkdir()
    save('execution_plan_v1.json',dict(status='FROZEN_BEFORE_NEUTRAL_MEDIA_EXPORT',scope_binding=bind(SCOPE),input_bindings=list(unique.values()),
        private_trials=trials,layout=[960,560],native_face=[480,480],face_y=[52,532],labels=['A','B'],footer=None,
        frames=60,fps=15,seconds_per_trial=4,review_frames=[1,30,60],CPU_seconds=480,RSS_limit_bytes=1610612736,
        STOP_file='STOP.json',threads=2,master_codec='FFV1/bgr0 PCM_s16le',view_codec='H264/yuv420p CRF12 AAC128k',
        new_render_calls=0,new_model_calls=0,new_updates=0,GPU_calls=0,human_responses=0))
    children=[];stop=[];done=threading.Event();peaks={'parent':0,'children':0,'combined':0}
    def guard():assert not stop and time.monotonic()-began<480 and not (OUT/'STOP.json').exists(),stop
    def watch():
        while not done.wait(.2):
            mem=psutil.Process().memory_info().rss;cr=0
            for row in list(children):
                try:
                    p=psutil.Process(row['child'].pid)
                    if row['birth'] is not None and p.create_time()==row['birth']:cr+=p.memory_info().rss
                except psutil.NoSuchProcess:pass
            for k,v in [('parent',mem),('children',cr),('combined',mem+cr)]:peaks[k]=max(peaks[k],v)
            reason='STOP' if (OUT/'STOP.json').exists() else ('480s cap' if time.monotonic()-began>480 else ('1.5GiB cap' if mem+cr>1610612736 else None))
            if reason:
                stop.append(reason)
                for row in list(children):
                    if row['child'].poll() is None:row['child'].kill()
                return
    monitor=threading.Thread(target=watch,daemon=True);monitor.start()
    def launch(cmd,label,**kw):
        guard();c=subprocess.Popen(cmd,**kw)
        try:birth=psutil.Process(c.pid).create_time()
        except psutil.NoSuchProcess:birth=None
        children.append(dict(child=c,birth=birth,label=label));return c
    def capture(cmd,label):
        c=launch(cmd,label,stdout=subprocess.PIPE,stderr=subprocess.PIPE);a,e=c.communicate(timeout=max(1,480-(time.monotonic()-began)))
        assert c.returncode==0,(label,e[-1000:]);guard();return a
    results=[];rows=[];probes=[];master_checks=[];stills=[]
    sheets={f:Image.new('RGB',(1280,1320),'#20252c') for f in (1,30,60)};font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
    try:
        for ti,trial in enumerate(trials):
            tid=trial['trial_id'];pair=pairs[trial['source_index'],trial['gesture_index']]
            expressions=trial['expression_indices_left_right'];assert (expressions[0]==expressions[1])==(trial['private_answer']=='same')
            streams=[pair['streams'][e-1] for e in expressions]
            def raw_at(frame):
                arrays=[]
                for stream in streams:
                    with Image.open(ROOT/stream['frames'][frame-1]['path']) as im:
                        assert im.mode=='RGB' and im.size==(480,480);arrays.append(np.asarray(im).copy())
                if trial['private_answer']=='same':assert np.array_equal(*arrays)
                return arrays
            with wave.open(str(ROOT/pair['PCM_binding']['path']),'rb') as w:
                assert (w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getnframes())==(1,2,16000,64000);pcm_original=w.readframes(64000)
            media={};hashes=[];audio={}
            for kind in ('master','view'):
                relative=NS+('/private_masters/'+tid+'.mkv' if kind=='master' else '/public/media/'+tid+'.mp4')
                cmd=[ffmpeg,'-v','error','-n','-filter_threads','2','-f','rawvideo','-pix_fmt','rgb24','-s','960x560','-r','15','-i','pipe:0',
                    '-i',str(ROOT/pair['PCM_binding']['path']),'-map','0:v:0','-map','1:a:0','-frames:v','60','-threads','2']
                cmd+=['-c:v','ffv1','-level','3','-slicecrc','1','-pix_fmt','bgr0','-c:a','pcm_s16le'] if kind=='master' else ['-c:v','libx264','-crf','12','-pix_fmt','yuv420p','-c:a','aac','-b:a','128k','-movflags','+faststart']
                cmd+=['-t','4','-map_metadata','-1',str(ROOT/relative)]
                with (OUT/f'{tid}_{kind}_encode_stderr_v1.txt').open('xb') as log:
                    c=launch(cmd,tid+'_'+kind+'_encode',stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=log)
                    for frame in range(1,61):
                        guard();content=layout(raw_at(frame)).tobytes();h=hashlib.sha256(content).hexdigest()
                        if kind=='master':hashes.append(h)
                        else:assert h==hashes[frame-1]
                        c.stdin.write(content)
                    c.stdin.close();assert c.wait(timeout=max(1,480-(time.monotonic()-began)))==0
                media[kind]=bind(relative)
                probe=json.loads(capture([ffprobe,'-v','error','-threads','2','-count_frames','-show_streams','-show_format','-of','json',str(ROOT/relative)],tid+'_'+kind+'_probe'))
                assert len(probe['streams'])==2;v=next(x for x in probe['streams'] if x['codec_type']=='video');a=next(x for x in probe['streams'] if x['codec_type']=='audio')
                assert (v['width'],v['height'],v['r_frame_rate'],int(v['nb_read_frames']))==(960,560,'15/1',60)
                assert float(probe['format']['duration'])==4 and float(v['start_time'])==float(a['start_time'])==0
                assert (a['sample_rate'],a['channels'])==('16000',1)
                assert (v['codec_name'],v['pix_fmt'],a['codec_name'])==(('ffv1','bgr0','pcm_s16le') if kind=='master' else ('h264','yuv420p','aac'))
                probes.append(dict(trial_id=tid,kind=kind,media_binding=media[kind],probe=probe))
                pcm=capture([ffmpeg,'-v','error','-hwaccel','none','-threads','2','-i',str(ROOT/relative),'-map','0:a:0','-threads','2','-f','s16le' if kind=='master' else 'f32le','pipe:1'],tid+'_'+kind+'_audio')
                if kind=='master':assert pcm==pcm_original
                else:assert len(pcm)%4==0 and 64000<=len(pcm)//4<=65024
                audio[kind]=dict(sha256=hashlib.sha256(pcm).hexdigest(),samples=len(pcm)//(2 if kind=='master' else 4))
                with (OUT/f'{tid}_{kind}_decode_stderr_v1.txt').open('xb') as log:
                    c=launch([ffmpeg,'-v','error','-hwaccel','none','-threads','2','-filter_threads','2','-i',str(ROOT/relative),'-map','0:v:0','-vsync','0','-frames:v','60','-threads','2','-f','rawvideo','-pix_fmt','rgb24','pipe:1'],tid+'_'+kind+'_decode',stdout=subprocess.PIPE,stderr=log)
                    for frame in range(1,61):
                        guard();content=c.stdout.read(960*560*3);assert len(content)==960*560*3;image=np.frombuffer(content,np.uint8).reshape(560,960,3)
                        raw=np.array(raw_at(frame),dtype=np.float32);decoded=np.array([image[52:532,:480],image[52:532,480:]],dtype=np.float32)
                        if kind=='master':
                            assert hashlib.sha256(content).hexdigest()==hashes[frame-1]
                            assert content==layout([a.astype(np.uint8) for a in raw]).tobytes() and np.array_equal(raw,decoded)
                            master_checks.append(dict(trial_id=tid,frame=frame,whole_RGB_equal=True,native_windows_equal=True))
                        for region,box in [('face_view_full',(0,0,480,480)),('near_face_fixed',(112,80,368,336))]:
                            x0,y0,x1,y1=box;rr=raw[:,y0:y1,x0:x1];dd=decoded[:,y0:y1,x0:x1];dr=rr[1]-rr[0];dm=dd[1]-dd[0]
                            rows.append(dict(trial_id=tid,source_index=trial['source_index'],speaker=trial['speaker'],condition=trial['private_answer'],kind=kind,frame=frame,region=region,
                                raw_difference_RMS=rms(dr),decoded_difference_RMS=rms(dm),contrast_residual_RMS=rms(dm-dr),single_image_codec_RMS=rms(dd-rr)))
                        if kind=='view' and frame in (1,30,60):
                            obj=Image.fromarray(image);x=(ti%4)*320;y=(ti//4)*220
                            sheets[frame].paste(obj.resize((320,187),Image.Resampling.LANCZOS),(x,y+28))
                            ImageDraw.Draw(sheets[frame]).text((x+4,y+4),f'{ti+1:02} | {tid[:8]} | frame{frame:02}',font=font,fill='white')
                            if frame==30:
                                filename=tid+'_decoded_frame030_v1.png';obj.save(OUT/filename);stills.append(bind(NS+'/'+filename))
                    assert c.stdout.read(1)==b'';c.stdout.close();assert c.wait(timeout=15)==0
            results.append(dict(**trial,media=media,audio=audio,input_layout_frame_SHA256=hashes))
            print(json.dumps(dict(trial=ti+1,of=24,elapsed_seconds=round(time.monotonic()-began,1))),flush=True)
        assert len(master_checks)==1440 and len(rows)==5760 and len(results)==24
        assert all(x['raw_difference_RMS']==0 for x in rows if x['condition']=='same')
        assert all(x['contrast_residual_RMS']==x['single_image_codec_RMS']==0 for x in rows if x['kind']=='master')
        for si in range(6):assert len({x['audio']['view']['sha256'] for x in results if x['source_index']==si})==1
        for b in unique.values():assert bind(b['path'])==b,b['path']
        summary=[]
        for condition in ('same','different'):
            for si in range(6):
                for region in ('face_view_full','near_face_fixed'):
                    sub=[x for x in rows if x['condition']==condition and x['source_index']==si and x['region']==region and x['kind']=='view'];assert len(sub)==120
                    summary.append(dict(source_index=si,condition=condition,region=region,**{k:float(np.sqrt(np.mean([x[k]**2 for x in sub]))) for k in ('raw_difference_RMS','decoded_difference_RMS','contrast_residual_RMS','single_image_codec_RMS')}))
        sheets_b=[]
        for frame,obj in sheets.items():
            filename=f'all24_fixed_frame{frame:03}_v1.png';obj.save(OUT/filename);sheets_b.append(bind(NS+'/'+filename))
        public_manifest=dict(package_id='c010-readability-local-v1',version=1,trials=[dict(trial_id=x['trial_id'],video='media/'+x['trial_id']+'.mp4',duration_seconds=4) for x in trials])
        save('public/trials.json',public_manifest)
        save('media_result_v1.json',dict(status='COMPLETE_24_NEUTRAL_MEDIA_PAIRS_ALL_RGB_PCM_AND_CONTROL_READBACK',execution_plan_binding=bind(NS+'/execution_plan_v1.json'),
            scope_binding=bind(SCOPE),builder_binding=bind('assets/build_c010_E9_neutral_readability_media_v1.py'),results=results,probes=probes,per_frame_rows=rows,
            summary=summary,lossless_frame_checks=master_checks,master_frames=1440,native_face_windows=2880,all_master_RGB_PCM_exact=True,
            same_control_raw_difference_zero=True,all6_within_source_AAC_tracks_equal=True,source_SHA_unchanged=True,
            review_sheet_bindings=sheets_b,decoded_still_bindings=stills,public_manifest_binding=bind(NS+'/public/trials.json'),
            seconds=time.monotonic()-began,new_render_calls=0,new_model_calls=0,new_updates=0,GPU_calls=0,human_responses=0,
            human_readability_or_coordination_accepted=False,human_study_ready=False))
    finally:
        for row in children:
            c=row['child']
            if c.poll() is None:c.kill();c.wait(timeout=15)
            for stream in (c.stdin,c.stdout,c.stderr):
                if stream and not stream.closed:stream.close()
        done.set();monitor.join(timeout=2)
        save('process_exit_v1.json',dict(processes=[dict(pid=x['child'].pid,birth=x['birth'],label=x['label'],returncode=x['child'].returncode,exited_and_reaped=x['child'].poll() is not None) for x in children],stop_reason=stop,peak_RSS_bytes=peaks,seconds=time.monotonic()-began))
    assert not stop;print(json.dumps(dict(status='COMPLETE_24_NEUTRAL_STIMULI',seconds=round(time.monotonic()-began,2),summary=summary)),flush=True)
if __name__=='__main__':main()
