# -*- coding: utf-8 -*-
"""Verify decoded RGB/PCM masters and numeric expression response in viewing MP4s."""
from pathlib import Path
import hashlib,json,shutil,subprocess,time,wave
import numpy as np
import psutil
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]
NS='logs/c010_E9_Wayne22_fixed_gesture_expression_20261021';OUT=ROOT/NS


def read(p):return json.loads((ROOT/p).read_text('utf8'))


def bind(p):
    f=ROOT/p;h=hashlib.sha256()
    with f.open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
    return dict(path=p,bytes=f.stat().st_size,sha256=h.hexdigest())


def save(n,o):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(o,f,ensure_ascii=False,indent=2,allow_nan=False)


def rms(a):return float(np.sqrt(np.mean(a*a)))


def main():
    start=time.monotonic();plan=read(NS+'/execution_plan_v1.json');encoded=read(NS+'/encoding_receipt_v1.json')
    for b in encoded['source_bindings']:assert bind(b['path'])==b
    ffmpeg=shutil.which('ffmpeg');ffprobe=shutil.which('ffprobe');assert ffmpeg and ffprobe
    with wave.open(str(ROOT/plan['PCM_binding']['path']),'rb') as w:original_pcm=w.readframes(w.getnframes())
    assert len(original_pcm)==128000
    rows=[];probes=[];children=[];master_audio=[];view_audio=[];sheets=[];still_bindings=[];master_frame_checks=[]
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
    try:
        for pair,result in zip(plan['pairs'],encoded['results']):
            gi=pair['gesture_index'];assert gi==result['gesture_index']
            for kind in ('master','view'):
                media=result['media'][kind];assert bind(media['path'])==media
                probe=json.loads(subprocess.run([ffprobe,'-v','error','-count_frames','-show_streams','-show_format','-of','json',str(ROOT/media['path'])],capture_output=True,check=True,timeout=20).stdout)
                video=next(s for s in probe['streams'] if s['codec_type']=='video');audio=next(s for s in probe['streams'] if s['codec_type']=='audio')
                assert len(probe['streams'])==2 and (video['width'],video['height'])==(960,560)
                assert video['r_frame_rate']=='15/1' and int(video['nb_read_frames'])==60
                assert float(probe['format']['duration'])==4 and float(video['start_time'])==float(audio['start_time'])==0
                assert audio['sample_rate']=='16000' and audio['channels']==1
                if kind=='master':assert video['codec_name']=='ffv1' and video['pix_fmt']=='bgr0' and audio['codec_name']=='pcm_s16le'
                else:assert video['codec_name']=='h264' and video['pix_fmt']=='yuv420p' and audio['codec_name']=='aac'
                probes.append(dict(gesture_index=gi,kind=kind,media_binding=media,probe=probe))
                if kind=='master':
                    pcm=subprocess.run([ffmpeg,'-v','error','-i',str(ROOT/media['path']),'-map','0:a:0','-f','s16le','pipe:1'],capture_output=True,check=True,timeout=20).stdout
                    assert pcm==original_pcm;master_audio.append(hashlib.sha256(pcm).hexdigest())
                else:
                    pcm=subprocess.run([ffmpeg,'-v','error','-i',str(ROOT/media['path']),'-map','0:a:0','-f','f32le','pipe:1'],capture_output=True,check=True,timeout=20).stdout
                    assert len(pcm)%4==0 and 64000<=len(pcm)//4<=65024;view_audio.append(pcm)
                with (OUT/f'G{gi}_{kind}_decode_stderr_v1.txt').open('xb') as log:
                    child=subprocess.Popen([ffmpeg,'-v','error','-hwaccel','none','-threads','2','-i',str(ROOT/media['path']),
                        '-map','0:v:0','-vsync','0','-frames:v','60','-f','rawvideo','-pix_fmt','rgb24','pipe:1'],stdout=subprocess.PIPE,stderr=log)
                    birth=psutil.Process(child.pid).create_time();children.append(dict(pid=child.pid,birth=birth,child=child,gesture_index=gi,kind=kind))
                    chunk_sheets=[Image.new('RGB',(1600,448),'#20252c') for _ in range(4)] if kind=='view' else []
                    peak=0
                    for frame in range(1,61):
                        assert time.monotonic()-start<180 and not (OUT/'STOP.json').exists()
                        try:peak=max(peak,psutil.Process(child.pid).memory_info().rss)
                        except psutil.NoSuchProcess:pass
                        assert peak<512<<20 and psutil.Process().memory_info().rss<512<<20
                        content=child.stdout.read(960*560*3);assert len(content)==960*560*3
                        image=np.frombuffer(content,np.uint8).reshape(560,960,3)
                        if kind=='master':assert hashlib.sha256(content).hexdigest()==result['input_layout_frame_hashes'][frame-1]['RGB24_SHA256']
                        raw=[];dec=[]
                        for ei,stream in enumerate(pair['streams']):
                            with Image.open(ROOT/stream['frames'][frame-1]['path']) as source:
                                a=np.asarray(source).copy();assert a.shape==(480,480,3)
                            d=image[52:532,ei*480:(ei+1)*480]
                            if kind=='master':assert np.array_equal(d,a)
                            raw.append(a.astype(np.float32));dec.append(d.astype(np.float32))
                        raw=np.array(raw);dec=np.array(dec)
                        for region,box in [('face_view_full',(0,0,480,480)),('near_face_fixed',(112,80,368,336))]:
                            x0,y0,x1,y1=box;a=raw[:,y0:y1,x0:x1];d=dec[:,y0:y1,x0:x1]
                            dr=a[1]-a[0];dd=d[1]-d[0]
                            rows.append(dict(gesture_index=gi,kind=kind,frame=frame,region=region,
                                raw_expression_RMSE_RGB8=rms(dr),decoded_expression_RMSE_RGB8=rms(dd),
                                contrast_residual_RMSE_RGB8=rms(dd-dr),single_image_codec_RMSE_RGB8=rms(d-a)))
                        if kind=='master':master_frame_checks.append(dict(gesture_index=gi,frame=frame,whole_RGB24_SHA256_equal=True,both_native_PNG_windows_bitwise_equal=True))
                        else:
                            image_obj=Image.fromarray(image)
                            if frame in (1,30,60):
                                name=f'G{gi}_decoded_view_frame_{frame:03}_v1.png';image_obj.save(OUT/name);still_bindings.append(bind(NS+'/'+name))
                            chunk=(frame-1)//15;j=(frame-1)%15;x=(j%5)*320;y=(j//5)*149
                            sheet=chunk_sheets[chunk];draw=ImageDraw.Draw(sheet)
                            draw.text((x+4,y+2),f'{frame:02} | E1 | E2 | fixed G{gi}',font=font,fill='white')
                            left=Image.fromarray(image[52:532,:480]);right=Image.fromarray(image[52:532,480:])
                            sheet.paste(left.resize((128,128),Image.Resampling.LANCZOS),(x+24,y+20))
                            sheet.paste(right.resize((128,128),Image.Resampling.LANCZOS),(x+164,y+20))
                    assert child.stdout.read(1)==b'';child.stdout.close();code=child.wait(timeout=15);assert code==0
                    children[-1]['peak_RSS_bytes']=peak
                    for i,sheet in enumerate(chunk_sheets):
                        name=f'G{gi}_all_frames_review_{i+1}_v1.png';sheet.save(OUT/name);sheets.append(bind(NS+'/'+name))
                print(f'VERIFIED_G{gi}_{kind}',flush=True)
    finally:
        for row in children:
            c=row['child']
            if c.poll() is None:c.kill();c.wait(timeout=15)
        save('verification_process_exit_v1.json',dict(processes=[dict(**{k:v for k,v in row.items() if k!='child'},returncode=row['child'].returncode,exited_and_reaped=row['child'].poll() is not None) for row in children],seconds=time.monotonic()-start))
    assert len(master_frame_checks)==120 and len(rows)==480 and len(master_audio)==2 and len(set(master_audio))==1
    assert view_audio[0]==view_audio[1]
    summary=[];previous=read('logs/c010_E9_Wayne22_image_signal_20261021/result_v1.json')
    for region in ('face_view_full','near_face_fixed'):
        s=dict(region=region)
        for kind in ('master','view'):
            selected=[row for row in rows if row['region']==region and row['kind']==kind]
            assert len(selected)==120
            s[kind]={key:float(np.sqrt(np.mean([row[key]**2 for row in selected]))) for key in (
                'raw_expression_RMSE_RGB8','decoded_expression_RMSE_RGB8','contrast_residual_RMSE_RGB8','single_image_codec_RMSE_RGB8')}
        old=next(row for row in previous['summary'] if row['region']==region)
        assert abs(s['master']['raw_expression_RMSE_RGB8']-old['raw_expression']['pooled_RMSE_RGB8'])<2e-5
        assert s['master']['contrast_residual_RMSE_RGB8']==0 and s['master']['single_image_codec_RMSE_RGB8']==0
        s['previous_CRf18_different_layout_contrast_residual_RMSE_RGB8']=old['codec_contrast_residual_expression']['pooled_RMSE_RGB8']
        s['comparison_limitation']='CRF and layout both changed; not a controlled codec-parameter ablation or human visibility proof.'
        summary.append(s)
    for b in encoded['source_bindings']:assert bind(b['path'])==b
    save('verification_receipt_v1.json',dict(status='PASS_ALL120_LOSSLESS_RGB_FRAMES_AND_PCM_WITH_VIEWING_COPY_READBACK',
        encoding_receipt_binding=bind(NS+'/encoding_receipt_v1.json'),execution_plan_binding=bind(NS+'/execution_plan_v1.json'),
        verifier_binding=bind('assets/verify_c010_E9_Wayne22_fixed_gesture_v1.py'),
        probes=probes,lossless_frame_checks=master_frame_checks,per_frame_rows=rows,summary=summary,
        all120_master_frames_whole_RGB_bitwise_equal=True,all240_native_PNG_crops_bitwise_equal=True,
        both_master_PCM_payloads_bitwise_equal_to_original=True,PCM_samples_per_master=64000,
        both_MP4_decoded_AAC_tracks_bitwise_equal=True,MP4_decoded_AAC_samples=len(view_audio[0])//4,
        review_sheet_bindings=sheets,decoded_still_bindings=still_bindings,source_PNGs_unchanged=True,
        seconds=time.monotonic()-start,new_model_calls=0,new_updates=0,render_calls=0,ratings=0,
        human_readability_or_coordination_accepted=False))
    print(json.dumps(dict(status='PASS_LOSSLESS_MASTERS_AND_VIEW_COPIES',seconds=time.monotonic()-start,summary=summary)))


if __name__=='__main__':main()
