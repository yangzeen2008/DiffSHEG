# -*- coding: utf-8 -*-
"""CPU read-only fixed-window contrast analysis of existing2x2 images and MP4s."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,threading,time
import numpy as np
import psutil
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
NS='logs/c010_E9_Wayne22_image_signal_20261021';OUT=ROOT/NS
BASES=('logs/c010_E9_Wayne22_pair_preview_20261021','logs/c010_E9_Wayne22_E2_pair_preview_20261021')
REGIONS={'body_full':('body',(0,0,480,600)), 'face_view_full':('face',(0,0,480,480)),
         'near_face_fixed':('face',(112,80,368,336))}
SELECTED=(1,30,60)


def read(p):return json.loads((ROOT/p).read_text('utf8'))


def bind(p):
    f=ROOT/p;h=hashlib.sha256()
    with f.open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
    return dict(path=p,bytes=f.stat().st_size,sha256=h.hexdigest())


def save(n,o):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(o,f,ensure_ascii=False,indent=2,allow_nan=False)


def descriptor(d):
    a=np.abs(d);pixel=a.mean(axis=-1)
    return dict(MAE_RGB8=float(a.mean()),RMSE_RGB8=float(np.sqrt(np.mean(d*d))),
        max_absolute_channel_RGB8=float(a.max()),pixel_mean_abs_P50_P90_P99_RGB8=np.quantile(pixel,[.5,.9,.99]).tolist(),
        nonzero_pixel_fraction=float(np.mean(np.any(d!=0,axis=-1))))


def main():
    start=time.monotonic();assert not OUT.exists() and psutil.virtual_memory().available>1<<30
    enc=[read(n+'/encoding_and_decode_receipt_v1.json') for n in BASES]
    plans=[read(n+'/render_plan_v1.json') for n in BASES]
    four_path=BASES[1]+'/four_composition_readback_v1.json';four=read(four_path)
    assert four['original_and_swapped_component_marginals_exact'] and four['same_gestures_bitwise_in_input_across_anchors']
    assert four['same_raw_and_applied_expression_within_each_anchor']
    assert all(x['max_position_error_m']==0 for x in four['head_hand_position_replay'])
    input_bindings=[bind('assets/audit_c010_E9_Wayne22_image_signal_v1.py'),bind(four_path)]
    for n,p,e in zip(BASES,plans,enc):
        input_bindings+=[bind(n+'/render_plan_v1.json'),bind(n+'/encoding_and_decode_receipt_v1.json')]
        for b in p['input_bindings']+[p['payload_binding']]+e['source_frame_bindings']+[e['video_binding']]:
            assert bind(b['path'])==b,b['path']
        input_bindings += e['source_frame_bindings']+[e['video_binding'],p['payload_binding']]
    OUT.mkdir()
    save('plan_v1.json',dict(status='FROZEN_BEFORE_PIXEL_STATISTICS',input_bindings=input_bindings,
        source='Wayne22 only, physical100:160, all60 frames',compositions=['E1G1','E1G2','E2G1','E2G2'],
        regions={k:dict(view=v[0],box_xyxy=v[1]) for k,v in REGIONS.items()},
        crop_selection='Fixed from previously inspected head location, before computing these statistics; not a tracked head mask or guaranteed complete head coverage.',
        selected_illustration_frames=list(SELECTED),heatmap_abs_mean_RGB8_range=[0,32],
        difference_rules=dict(expression='E2G1-E1G1 and E2G2-E1G2 at identical gestures.',
            gesture='E1G2-E1G1 and E2G2-E2G1 at identical expression parameters.',
            codec='Decoded RGB minus raw render RGB, and decoded contrast minus raw contrast.'),
        statistics='Numeric displayRGB8 differences; no inverse tone mapping, radiance or perceptual-distance claim. RMS pooled over two pairs and60 frames; frame rows retained.',
        limits=['Different intervention strengths are not calibrated; larger image differences do not prove masking or coordination.',
                'Same renderer seed is not an independent noise-control render; shape changes also affect low-sample rendering and denoising.',
                'Background and upper body enter these fixed rectangles; no silhouette mask or optical-flow alignment.',
                'Compression residual is a numeric readback, not a visibility/JND threshold.',
                'No new coherence or interaction metric, no significance test; one dependent clip only.'],
        CPU_seconds=120,parent_RSS_limit_bytes=512<<20,combined_decoder_RSS_limit_bytes=512<<20,
        new_model_calls=0,new_updates=0,render_calls=0,ratings=0))
    ffmpeg=shutil.which('ffmpeg');assert ffmpeg
    children=[];births=[];done=threading.Event();stop_reason=[];peaks=[0,0]
    def monitor():
        while not done.wait(.25):
            try:peaks[0]=max(peaks[0],psutil.Process().memory_info().rss)
            except psutil.NoSuchProcess:return
            decoder_rss=0
            for child in children:
                try:decoder_rss+=psutil.Process(child.pid).memory_info().rss
                except psutil.NoSuchProcess:pass
            peaks[1]=max(peaks[1],decoder_rss)
            reason=None
            if time.monotonic()-start>120:reason='120s cap'
            if peaks[0]>512<<20 or peaks[1]>512<<20:reason='512MiB parent or decoder cap'
            if (OUT/'STOP.json').exists():reason='STOP'
            if reason:
                stop_reason.append(reason)
                for child in children:
                    if child.poll() is None:child.kill()
                return
    rows=[];codec_rows=[];illustrations={};maps={};codes=[]
    try:
        for i,e in enumerate(enc):
            log=(OUT/f'decoder_{i+1}_stderr_v1.txt').open('xb')
            child=subprocess.Popen([ffmpeg,'-v','error','-hwaccel','none','-threads','2','-i',str(ROOT/e['video_binding']['path']),
                '-map','0:v:0','-vsync','0','-frames:v','60','-f','rawvideo','-pix_fmt','rgb24','pipe:1'],
                stdout=subprocess.PIPE,stderr=log)
            children.append(child);births.append(psutil.Process(child.pid).create_time());log.close()
        watchdog=threading.Thread(target=monitor,daemon=True);watchdog.start()
        size=1920*800*3
        for frame in range(1,61):
            assert time.monotonic()-start<120 and not stop_reason and not (OUT/'STOP.json').exists()
            raw=[];decoded=[]
            for n,child in zip(BASES,children):
                content=child.stdout.read(size);assert len(content)==size,(frame,len(content))
                full=np.frombuffer(content,np.uint8).reshape(800,1920,3)
                raw_variants=[];decoded_variants=[]
                for side,offset in [('left',0),('right',960)]:
                    rv={};dv={}
                    for view,x,y,shape in [('body',offset,90,(480,600)),('face',offset+480,150,(480,480))]:
                        with Image.open(ROOT/n/'frames'/f'{side}_{view}_{frame:03}.png') as image:
                            assert image.mode=='RGB' and image.size==shape
                            rv[view]=np.asarray(image).copy()
                        dv[view]=full[y:y+shape[1],x:x+shape[0]].copy()
                    raw_variants.append(rv);decoded_variants.append(dv)
                raw.append(raw_variants);decoded.append(decoded_variants)
            for region,(view,box) in REGIONS.items():
                x0,y0,x1,y1=box
                r=np.array([[v[view][y0:y1,x0:x1] for v in anchor] for anchor in raw],dtype=np.float32)
                d=np.array([[v[view][y0:y1,x0:x1] for v in anchor] for anchor in decoded],dtype=np.float32)
                contrasts={}
                for stage,a in [('raw',r),('decoded',d)]:
                    for effect,deltas in [('expression',a[1]-a[0]),('gesture',a[:,1]-a[:,0])]:
                        contrasts[stage,effect]=deltas
                        for pair in range(2):
                            rows.append(dict(frame=frame,region=region,stage=stage,effect=effect,pair=pair,**descriptor(deltas[pair])))
                        key=f'{region}_{stage}_{effect}_mean_square'
                        maps.setdefault(key,np.zeros(deltas.shape[1:3],np.float64))
                        maps[key]+=np.mean(deltas*deltas,axis=(0,3))/60
                for e in range(2):
                    for g in range(2):
                        codec_rows.append(dict(frame=frame,region=region,expression_index=e,gesture_index=g,
                            **descriptor(d[e,g]-r[e,g])))
                for effect in ('expression','gesture'):
                    for pair in range(2):
                        rows.append(dict(frame=frame,region=region,stage='codec_contrast_residual',effect=effect,pair=pair,
                            **descriptor(contrasts['decoded',effect][pair]-contrasts['raw',effect][pair])))
                if region=='near_face_fixed' and frame in SELECTED:
                    illustrations[f'frame{frame:03}_raw_four']=r.astype(np.uint8)
                    illustrations[f'frame{frame:03}_expression_abs_G1']=abs(r[1,0]-r[0,0]).mean(axis=-1)
                    illustrations[f'frame{frame:03}_gesture_abs_E1']=abs(r[0,1]-r[0,0]).mean(axis=-1)
            if frame%15==0:print('PIXEL_READBACK '+str(frame)+'/60',flush=True)
        for child in children:
            assert child.stdout.read(1)==b''
            child.stdout.close();codes.append(child.wait(timeout=15));assert codes[-1]==0
    finally:
        for child in children:
            if child.poll() is None:child.kill();child.wait(timeout=15)
        done.set()
        if 'watchdog' in locals():watchdog.join(timeout=2)
        save('decoder_process_exit_v1.json',dict(pids=[c.pid for c in children],births=births,returncodes=[c.returncode for c in children],
            processes_exited_and_reaped=all(c.poll() is not None for c in children),stop_reason=stop_reason,
            peak_parent_RSS_bytes=peaks[0],peak_combined_decoder_RSS_bytes=peaks[1],seconds=time.monotonic()-start))
    assert not stop_reason and codes==[0,0]
    summary=[]
    for region in REGIONS:
        s=dict(region=region)
        for stage in ('raw','decoded','codec_contrast_residual'):
            for effect in ('expression','gesture'):
                selected=[r for r in rows if r['region']==region and r['stage']==stage and r['effect']==effect]
                assert len(selected)==120
                s[stage+'_'+effect]=dict(pooled_RMSE_RGB8=float(np.sqrt(np.mean([r['RMSE_RGB8']**2 for r in selected]))),
                    mean_MAE_RGB8=float(np.mean([r['MAE_RGB8'] for r in selected])))
        codec=[r for r in codec_rows if r['region']==region]
        s['codec_single_image_RMSE_RGB8']=float(np.sqrt(np.mean([r['RMSE_RGB8']**2 for r in codec])))
        s['gesture_to_expression_RMS_ratio_raw']=s['raw_gesture']['pooled_RMSE_RGB8']/s['raw_expression']['pooled_RMSE_RGB8']
        s['decoded_to_raw_expression_RMS_ratio']=s['decoded_expression']['pooled_RMSE_RGB8']/s['raw_expression']['pooled_RMSE_RGB8']
        summary.append(s)
    for b in input_bindings:assert bind(b['path'])==b,b['path']
    with (OUT/'fixed_window_maps_and_examples_v1.npz').open('xb') as f:np.savez(f,**maps,**illustrations)
    save('result_v1.json',dict(status='COMPLETE_EXISTING_WAYNE22_RENDERED_IMAGE_SIGNAL_READBACK',
        input_bindings=input_bindings,plan_binding=bind(NS+'/plan_v1.json'),summary=summary,per_frame_contrasts=rows,
        per_frame_codec_errors=codec_rows,arrays_binding=bind(NS+'/fixed_window_maps_and_examples_v1.npz'),
        all60_frames_retained=True,raw_images_read=480,decoded_video_frames=120,
        limitations=read(NS+'/plan_v1.json')['limits'],independent_sources=1,
        input_SHA_unchanged=True,CPU_seconds=time.monotonic()-start,new_model_calls=0,new_updates=0,render_calls=0,ratings=0,
        perceptibility_or_coordination_accepted=False))
    print(json.dumps(dict(status='COMPLETE_EXISTING_IMAGE_SIGNAL_READBACK',seconds=time.monotonic()-start,summary=summary)))


if __name__=='__main__':main()
