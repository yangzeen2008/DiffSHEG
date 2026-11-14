# -*- coding: utf-8 -*-
"""CPU-only existing-PNG export, full RGB/PCM decode and fixed expression contrasts."""
from pathlib import Path
import hashlib,importlib.util,json,shutil,subprocess,threading,time,wave
import numpy as np
import psutil
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]
NS='logs/c010_E9_six_source_fixed_gesture_20261021';OUT=ROOT/NS
SCOPE='logs/c010_E9_six_source_image_signal_20261021/next_CPU_fixed_gesture_expression_export_plan_v1.json'
REF='assets/encode_c010_E9_Wayne22_fixed_gesture_v1.py'
def read(p):return json.loads((ROOT/p).read_text('utf8'))
def bind(p):
    f=ROOT/p;h=hashlib.sha256()
    with f.open('rb') as s:
        for b in iter(lambda:s.read(1<<20),b''):h.update(b)
    return dict(path=p,bytes=f.stat().st_size,sha256=h.hexdigest())
def save(n,x):
    with (OUT/n).open('x',encoding='utf8') as s:json.dump(x,s,ensure_ascii=False,indent=2,allow_nan=False)
def rms(x):return float(np.sqrt(np.mean(x*x)))
def main():
    began=time.monotonic();assert not OUT.exists()
    assert psutil.virtual_memory().available>2<<30 and psutil.disk_usage(str(ROOT)).free>2<<30
    scope=read(SCOPE);assert scope['CPU_seconds']==480 and scope['RSS_limit_bytes']==1610612736
    assert scope['frames']==list(range(1,61)) and scope['all_six_retained']
    manifest=read(scope['manifest_binding']['path']);baseline=read(scope['signal_result_binding']['path'])
    assert manifest['all_combinations_once'] and manifest['original_swapped_component_marginals_exact']
    assert all(x['max_error_m']==0 for x in manifest['head_hand_replay'])
    wp='logs/c010_E9_Wayne22_fixed_gesture_expression_20261021'
    we=read(wp+'/encoding_receipt_v1.json');wv=read(wp+'/verification_receipt_v1.json')
    assert wv['all120_master_frames_whole_RGB_bitwise_equal'] and wv['both_master_PCM_payloads_bitwise_equal_to_original']
    inputs=manifest['input_bindings']+manifest['protected_bindings']+[bind(SCOPE),scope['manifest_binding'],scope['signal_result_binding'],scope['reference_encoder_binding']]
    inputs += [bind('assets/export_c010_E9_six_source_fixed_gesture_v1.py'),bind(wp+'/encoding_receipt_v1.json'),bind(wp+'/verification_receipt_v1.json')]
    inputs += [b for x in we['results'] for b in x['media'].values()]
    unique={b['path']:b for b in inputs};assert len(unique)<=len(inputs)
    for b in unique.values():assert bind(b['path'])==b,b['path']
    spec=importlib.util.spec_from_file_location('reference_fixed_gesture',ROOT/REF);ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
    pairs=[]
    for source in manifest['sources']:
        ts=sorted([t for t in manifest['trials'] if t['source_index']==source['source_index']],key=lambda x:x['anchor'])
        assert len(ts)==2 and ts[0]['source_PCM_binding']==ts[1]['source_PCM_binding']
        for gi,seed in enumerate((144123,244123),1):
            streams=[]
            for ai,t in enumerate(ts):
                cell=next(c for c in t['cells'] if c['gesture_seed']==seed)
                assert cell['expression_seed']==(144123 if ai==0 else 244123)
                side='left' if cell['side']=='A' else 'right';base=Path(t['render_plan']['path']).parent/'frames'
                frames=[unique[(base/f'{side}_face_{f:03}.png').as_posix()] for f in range(1,61)]
                streams.append(dict(expression_seed=cell['expression_seed'],source_side=cell['side'],frames=frames))
            pair=dict(source_index=source['source_index'],name=source['name'],speaker=source['speaker'],gesture_index=gi,gesture_seed=seed,
                streams=streams,PCM_binding=ts[0]['source_PCM_binding'],quality_notes=source['quality_notes'],media={},input_layout_frame_hashes=[])
            if source['source_index']==0:
                old=next(p for p in we['results'] if p['gesture_index']==gi)
                pair['media']=old['media'];pair['input_layout_frame_hashes']=old['input_layout_frame_hashes']
            pairs.append(pair)
    ffmpeg=shutil.which('ffmpeg');ffprobe=shutil.which('ffprobe');assert ffmpeg and ffprobe
    OUT.mkdir()
    save('execution_plan_v1.json',dict(status='FROZEN_BEFORE_EXPORT',scope_binding=bind(SCOPE),input_bindings=list(unique.values()),pairs=pairs,
        new_pairs=10,reused_Wayne22_pairs=2,RGB_layout=[960,560],native_face=[480,480],face_y=[52,532],fps=15,frames=60,
        CPU_seconds=480,RSS_limit_bytes=1610612736,STOP_file='STOP.json',threads=2,selected_still_frames=[1,30,60],
        full_media_decode_including_reused_Wayne22=True,new_render_calls=0,new_model_calls=0,new_updates=0,ratings=0))
    children=[];done=threading.Event();stop=[];peaks={'parent':0,'children':0,'combined':0}
    def guard():
        assert not stop and time.monotonic()-began<480 and not (OUT/'STOP.json').exists(),stop
    def watch():
        while not done.wait(.2):
            mem=psutil.Process().memory_info().rss;cr=0
            for row in list(children):
                try:
                    p=psutil.Process(row['child'].pid)
                    if row['birth'] is not None and p.create_time()==row['birth']:cr+=p.memory_info().rss
                except psutil.NoSuchProcess:pass
            peaks['parent']=max(peaks['parent'],mem);peaks['children']=max(peaks['children'],cr);peaks['combined']=max(peaks['combined'],mem+cr)
            reason='STOP' if (OUT/'STOP.json').exists() else ('480s cap' if time.monotonic()-began>480 else ('1.5GiB cap' if mem+cr>1610612736 else None))
            if reason:
                stop.append(reason)
                for row in list(children):
                    if row['child'].poll() is None:row['child'].kill()
                return
    monitor=threading.Thread(target=watch,daemon=True);monitor.start()
    def launch(command,label,**kw):
        guard();c=subprocess.Popen(command,**kw)
        try:birth=psutil.Process(c.pid).create_time()
        except psutil.NoSuchProcess:birth=None
        children.append(dict(child=c,birth=birth,label=label));return c
    def capture(command,label):
        c=launch(command,label,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        stdout,stderr=c.communicate(timeout=max(1,480-(time.monotonic()-began)))
        assert c.returncode==0,(label,stderr[-1000:]);guard();return stdout
    results=[];rows=[];probes=[];master_checks=[];stills=[]
    sheets={g:Image.new('RGB',(960,1320),'#20252c') for g in (1,2)};font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
    try:
        for pair in pairs:
            si=pair['source_index'];gi=pair['gesture_index'];name=pair['name'];label=f'{name}_G{gi}'
            audio=pair['PCM_binding'];assert bind(audio['path'])==audio
            with wave.open(str(ROOT/audio['path']),'rb') as w:
                assert (w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getnframes())==(1,2,16000,64000)
                pcm_original=w.readframes(64000)
            if si>0:
                for kind in ('master','view'):
                    media_name=label+'_E1_vs_E2_'+('lossless_v1.mkv' if kind=='master' else 'view_v1.mp4')
                    command=[ffmpeg,'-v','error','-n','-filter_threads','2','-f','rawvideo','-pix_fmt','rgb24','-s','960x560','-r','15','-i','pipe:0',
                        '-i',str(ROOT/audio['path']),'-map','0:v:0','-map','1:a:0','-frames:v','60','-threads','2']
                    command += ['-c:v','ffv1','-level','3','-slicecrc','1','-pix_fmt','bgr0','-c:a','pcm_s16le'] if kind=='master' else ['-c:v','libx264','-crf','12','-pix_fmt','yuv420p','-c:a','aac','-b:a','128k','-movflags','+faststart']
                    command += ['-t','4','-map_metadata','-1',str(OUT/media_name)]
                    with (OUT/(label+'_'+kind+'_encode_stderr_v1.txt')).open('xb') as log:
                        c=launch(command,label+'_'+kind+'_encode',stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=log)
                        for frame in range(1,61):
                            guard();data=ref.layout(pair,frame).tobytes();sha=hashlib.sha256(data).hexdigest()
                            if kind=='master':pair['input_layout_frame_hashes'].append(dict(frame=frame,RGB24_SHA256=sha))
                            else:assert sha==pair['input_layout_frame_hashes'][frame-1]['RGB24_SHA256']
                            c.stdin.write(data)
                        c.stdin.close();assert c.wait(timeout=max(1,480-(time.monotonic()-began)))==0
                    pair['media'][kind]=bind(NS+'/'+media_name)
                print('ENCODED '+label,flush=True)
            pair_audio={}
            for kind in ('master','view'):
                media=pair['media'][kind];assert bind(media['path'])==media
                probe=json.loads(capture([ffprobe,'-v','error','-threads','2','-count_frames','-show_streams','-show_format','-of','json',str(ROOT/media['path'])],label+'_'+kind+'_probe'))
                assert len(probe['streams'])==2
                video=next(x for x in probe['streams'] if x['codec_type']=='video');audio_stream=next(x for x in probe['streams'] if x['codec_type']=='audio')
                assert (video['width'],video['height'],video['r_frame_rate'],int(video['nb_read_frames']))==(960,560,'15/1',60)
                assert float(probe['format']['duration'])==4 and float(video['start_time'])==float(audio_stream['start_time'])==0
                assert (audio_stream['sample_rate'],audio_stream['channels'])==('16000',1)
                if kind=='master':assert (video['codec_name'],video['pix_fmt'],audio_stream['codec_name'])==('ffv1','bgr0','pcm_s16le')
                else:assert (video['codec_name'],video['pix_fmt'],audio_stream['codec_name'])==('h264','yuv420p','aac')
                probes.append(dict(source_index=si,gesture_index=gi,kind=kind,media_binding=media,probe=probe))
                pcm=capture([ffmpeg,'-v','error','-hwaccel','none','-threads','2','-i',str(ROOT/media['path']),'-map','0:a:0','-threads','2','-f','s16le' if kind=='master' else 'f32le','pipe:1'],label+'_'+kind+'_audio')
                if kind=='master':assert pcm==pcm_original
                else:assert 64000<=len(pcm)//4<=65024 and len(pcm)%4==0
                pair_audio[kind]=dict(sha256=hashlib.sha256(pcm).hexdigest(),samples=len(pcm)//(2 if kind=='master' else 4),original_PCM_equal=(kind=='master'))
                with (OUT/(label+'_'+kind+'_decode_stderr_v1.txt')).open('xb') as log:
                    c=launch([ffmpeg,'-v','error','-hwaccel','none','-threads','2','-filter_threads','2','-i',str(ROOT/media['path']),'-map','0:v:0','-vsync','0','-frames:v','60','-threads','2','-f','rawvideo','-pix_fmt','rgb24','pipe:1'],label+'_'+kind+'_decode',stdout=subprocess.PIPE,stderr=log)
                    for frame in range(1,61):
                        guard();content=c.stdout.read(960*560*3);assert len(content)==960*560*3
                        image=np.frombuffer(content,np.uint8).reshape(560,960,3)
                        if kind=='master':
                            assert hashlib.sha256(content).hexdigest()==pair['input_layout_frame_hashes'][frame-1]['RGB24_SHA256']
                            # Recompose from current source PNGs as well as checking the encoding-time hash.
                            assert content==ref.layout(pair,frame).tobytes()
                            master_checks.append(dict(source_index=si,gesture_index=gi,frame=frame,whole_RGB_equal=True))
                        raw=[];decoded=[]
                        for ei,stream in enumerate(pair['streams']):
                            with Image.open(ROOT/stream['frames'][frame-1]['path']) as im:a=np.asarray(im).copy()
                            d=image[52:532,ei*480:(ei+1)*480]
                            assert a.shape==(480,480,3)
                            if kind=='master':assert np.array_equal(a,d)
                            raw.append(a.astype(np.float32));decoded.append(d.astype(np.float32))
                        raw=np.array(raw);decoded=np.array(decoded)
                        for region,box in [('face_view_full',(0,0,480,480)),('near_face_fixed',(112,80,368,336))]:
                            x0,y0,x1,y1=box;a=raw[:,y0:y1,x0:x1];d=decoded[:,y0:y1,x0:x1];dr=a[1]-a[0];dd=d[1]-d[0]
                            rows.append(dict(source_index=si,speaker=pair['speaker'],gesture_index=gi,kind=kind,frame=frame,region=region,
                                raw_expression_RMSE_RGB8=rms(dr),decoded_expression_RMSE_RGB8=rms(dd),contrast_residual_RMSE_RGB8=rms(dd-dr),single_image_codec_RMSE_RGB8=rms(d-a)))
                        if kind=='view' and frame in (1,30,60):
                            image_obj=Image.fromarray(image)
                            if frame==30:
                                filename=label+'_decoded_frame030_v1.png';image_obj.save(OUT/filename);stills.append(bind(NS+'/'+filename))
                            x=(1,30,60).index(frame)*320;y=si*220
                            sheets[gi].paste(image_obj.resize((320,187),Image.Resampling.LANCZOS),(x,y+28))
                            ImageDraw.Draw(sheets[gi]).text((x+4,y+5),f'{name} G{gi} frame{frame:02} | E1 / E2',font=font,fill='white')
                    assert c.stdout.read(1)==b'';c.stdout.close();assert c.wait(timeout=15)==0
                print('VERIFIED '+label+' '+kind,flush=True)
            results.append(dict(source_index=si,name=name,speaker=pair['speaker'],gesture_index=gi,gesture_seed=pair['gesture_seed'],media=pair['media'],audio=pair_audio,
                reused_existing_export=(si==0),same_gesture_and_head_pose=True,quality_notes=pair['quality_notes'],input_layout_frame_hashes=pair['input_layout_frame_hashes']))
        for b in unique.values():assert bind(b['path'])==b,b['path']
        assert len(master_checks)==720 and len(rows)==2880 and len(results)==12
        summary=[]
        for source in manifest['sources']:
            si=source['source_index'];ss=[]
            assert len({x['audio']['view']['sha256'] for x in results if x['source_index']==si})==1
            for region in ('face_view_full','near_face_fixed'):
                q=dict(region=region)
                for kind in ('master','view'):
                    rr=[x for x in rows if x['source_index']==si and x['region']==region and x['kind']==kind];assert len(rr)==120
                    q[kind]={k:float(np.sqrt(np.mean([x[k]**2 for x in rr]))) for k in ('raw_expression_RMSE_RGB8','decoded_expression_RMSE_RGB8','contrast_residual_RMSE_RGB8','single_image_codec_RMSE_RGB8')}
                before=next(q for q in baseline['sources'][si]['summary'] if q['region']==region)
                assert abs(q['master']['raw_expression_RMSE_RGB8']-before['raw_expression']['pooled_RMSE_RGB8'])<2e-5
                assert q['master']['contrast_residual_RMSE_RGB8']==q['master']['single_image_codec_RMSE_RGB8']==0
                q['previous_layout_CRF18_residual_RMSE_RGB8']=before['codec_contrast_residual_expression']['pooled_RMSE_RGB8']
                q['comparison_limitation']='Layout and CRF both changed; not a codec-parameter-only ablation, human visibility or quality result.';ss.append(q)
            summary.append(dict(source_index=si,name=source['name'],speaker=source['speaker'],summary=ss))
        sheet_bindings=[]
        for gi,sheet in sheets.items():
            filename=f'all6_G{gi}_fixed_frames_1_30_60_v1.png';sheet.save(OUT/filename);sheet_bindings.append(bind(NS+'/'+filename))
        save('result_v1.json',dict(status='COMPLETE_ALL12_FIXED_GESTURE_EXPRESSION_MEDIA_FULL_RGB_PCM_AND_MP4_READBACK',
            execution_plan_binding=bind(NS+'/execution_plan_v1.json'),scope_binding=bind(SCOPE),reference_script_binding=bind(REF),results=results,sources=summary,per_frame_rows=rows,
            probes=probes,lossless_frame_checks=master_checks,all720_master_frames_RGB_equal=True,new600_master_frames_RGB_equal=True,
            all1440_native_face_windows_equal=True,all12_master_PCM_equal=True,all6_within_source_AAC_tracks_equal=True,
            new_master_files=10,new_MP4_files=10,reused_master_files=2,reused_MP4_files=2,source_clips=6,speakers=4,frames_per_media=60,
            decoded_still_bindings=stills,review_sheet_bindings=sheet_bindings,input_SHA_unchanged=True,seconds=time.monotonic()-began,
            new_render_calls=0,new_model_calls=0,new_updates=0,GPU_calls=0,ratings=0,human_readability_or_coordination_accepted=False))
    finally:
        for row in children:
            c=row['child']
            if c.poll() is None:c.kill();c.wait(timeout=15)
            for stream in (c.stdin,c.stdout,c.stderr):
                if stream and not stream.closed:stream.close()
        done.set();monitor.join(timeout=2)
        save('process_exit_v1.json',dict(processes=[dict(pid=x['child'].pid,birth=x['birth'],label=x['label'],returncode=x['child'].returncode,exited_and_reaped=x['child'].poll() is not None) for x in children],
            stop_reason=stop,peak_RSS_bytes=peaks,seconds=time.monotonic()-began))
    assert not stop
    print(json.dumps(dict(status='COMPLETE_TEN_NEW_EXPORTS_AND_ALL12_READBACK',seconds=round(time.monotonic()-began,2),near_face=[dict(name=s['name'],**next(x for x in s['summary'] if x['region']=='near_face_fixed')) for s in summary])),flush=True)

if __name__=='__main__':main()
