# -*- coding: utf-8 -*-
"""CPU fixed-ROI readback of all existing six-source 2x2 pairings and MP4s."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,threading,time
os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
import numpy as np
import psutil
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
NS='logs/c010_E9_six_source_image_signal_20261021';OUT=ROOT/NS
ADMISSION='logs/c010_E9_six_source_material_delivery_20261021/next_CPU_signal_audit_plan_v1.json'
SELECTED=(1,30,60)

def read(p):return json.loads((ROOT/p).read_text('utf8'))
def bind(p):
    h=hashlib.sha256();f=ROOT/p
    with f.open('rb') as stream:
        for b in iter(lambda:stream.read(1<<20),b''):h.update(b)
    return dict(path=p,bytes=f.stat().st_size,sha256=h.hexdigest())
def check(b):assert bind(b['path'])==b,b['path']
def sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def save(n,d):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)
def descriptor(d):
    a=np.abs(d)
    return dict(RMSE_RGB8=float(np.sqrt(np.mean(d*d))),MAE_RGB8=float(a.mean()),max_absolute_channel_RGB8=float(a.max()))
def summarize(rows):
    result=[]
    for region in REGIONS:
        x=dict(region=region)
        for stage in ('raw','decoded','codec_contrast_residual'):
            for effect in ('expression','gesture'):
                a=[r for r in rows if r['region']==region and r['stage']==stage and r['effect']==effect];assert len(a)==120
                x[stage+'_'+effect]=dict(pooled_RMSE_RGB8=float(np.sqrt(np.mean([r['RMSE_RGB8']**2 for r in a]))),mean_MAE_RGB8=float(np.mean([r['MAE_RGB8'] for r in a])))
        e=x['raw_expression']['pooled_RMSE_RGB8'];assert e>0
        x['gesture_to_expression_RMS_ratio_raw']=x['raw_gesture']['pooled_RMSE_RGB8']/e
        x['codec_expression_residual_to_raw_expression_RMS_ratio']=x['codec_contrast_residual_expression']['pooled_RMSE_RGB8']/e
        x['decoded_to_raw_expression_RMS_ratio']=x['decoded_expression']['pooled_RMSE_RGB8']/e
        result.append(x)
    return result
REGIONS={}

def main():
    global REGIONS
    began=time.monotonic();assert not OUT.exists() and psutil.virtual_memory().available>2<<30
    admission=read(ADMISSION);assert admission['frames']==list(range(1,61)) and admission['CPU_seconds']==480 and admission['RSS_limit_bytes']==1610612736
    check(admission['manifest_binding']);check(admission['reference_script_binding'])
    m=read(admission['manifest_binding']['path']);assert (m['source_clips'],m['speakers'],m['anchor_trials'],m['compositions'])==(6,4,12,24)
    assert m['original_swapped_component_marginals_exact'] and m['all_combinations_once']
    assert all(x['max_error_m']==0 for x in m['head_hand_replay'])
    REGIONS={k:(v[0],tuple(v[1])) for k,v in admission['regions'].items()}
    assert REGIONS=={'body_full':('body',(0,0,480,600)),'face_view_full':('face',(0,0,480,480)),'near_face_fixed':('face',(112,80,368,336))}
    for b in m['input_bindings']:check(b)
    inputs=[bind(ADMISSION),admission['manifest_binding'],admission['reference_script_binding'],bind('assets/audit_c010_E9_six_source_image_signal_v1.py'),bind('logs/c010_E9_Wayne22_image_signal_20261021/result_v1.json')]
    OUT.mkdir()
    save('execution_plan_v1.json',dict(status='FROZEN_BEFORE_SIX_SOURCE_PIXEL_STATISTICS',input_bindings=inputs,admission=admission,
        E_G_axis_rule='Anchor seed identifies E; each side is reordered into G1=144123/G2=244123 using frozen manifest cells, irrespective of A/B or original/swapped label.',
        selected_illustration_frames=list(SELECTED),heatmap_abs_mean_RGB8_range=[0,32],heatmap_color='black to orange RGB(255,80,20)',
        statistics='RMS pooled over two matched pairs and all60 frames within a clip. Source-equal and speaker-equal descriptive summaries, no significance test or human JND threshold.',
        limitations=['Fixed rectangles contain background, neck or hands; not head tracking or silhouette masks.',
          'Gesture intervention includes head pose and occlusion. Intervention strengths are not calibrated; ratios cannot establish masking or coordination.',
          'Same renderer seed is not an independent noise-control render; low sampling and denoising remain.',
          'MP4 residual is numeric codec contamination, not a human visibility threshold. Lossless masters do not alter motion quality.',
          'Six dependent developer clips nested in four speakers; frames, seeds and trials do not add independent sources.'],
        CPU_seconds=480,combined_parent_and_decoder_RSS_limit_bytes=1610612736,decoder_threads=2,new_render_calls=0,new_model_calls=0,new_updates=0,ratings=0))
    ffmpeg=shutil.which('ffmpeg');assert ffmpeg
    children=[];births={};done=threading.Event();stop=[];peaks={'parent':0,'decoders':0,'combined':0}
    def monitor():
        while not done.wait(.25):
            try:parent=psutil.Process().memory_info().rss
            except psutil.NoSuchProcess:return
            rss=0
            for c in list(children):
                try:rss+=psutil.Process(c.pid).memory_info().rss
                except psutil.NoSuchProcess:pass
            peaks['parent']=max(peaks['parent'],parent);peaks['decoders']=max(peaks['decoders'],rss);peaks['combined']=max(peaks['combined'],parent+rss)
            reason=None
            if time.monotonic()-began>480:reason='480s cap'
            if parent+rss>1610612736:reason='1.5GiB combined RSS cap'
            if (OUT/'STOP.json').exists():reason='STOP'
            if reason:
                stop.append(reason)
                for c in list(children):
                    if c.poll() is None:c.kill()
                return
    watchdog=threading.Thread(target=monitor,daemon=True);watchdog.start()
    all_rows=[];codec_rows=[];sources=[];arrays={};axis=[];processes=[]
    try:
        for si,source in enumerate(m['sources']):
            ts=sorted((t for t in m['trials'] if t['source_index']==si),key=lambda t:t['anchor']);assert len(ts)==2
            enc=[read(t['view_receipt']['path']) for t in ts];plans=[read(t['render_plan']['path']) for t in ts]
            group=[];local=[];started=time.monotonic()
            for ai,t in enumerate(ts):
                check(t['view']);assert t['anchor']==ai+1
                order=sorted(t['cells'],key=lambda c:c['gesture_seed']);assert [c['gesture_seed'] for c in order]==[144123,244123]
                assert all(c['expression_seed']==(144123 if ai==0 else 244123) for c in order)
                axis.append(dict(source_index=si,anchor=ai+1,gesture_144123_side=order[0]['side'],gesture_244123_side=order[1]['side']))
                log=(OUT/f'decoder_source{si+1}_E{ai+1}_stderr_v1.txt').open('xb')
                c=subprocess.Popen([ffmpeg,'-v','error','-hwaccel','none','-threads','2','-i',str(ROOT/t['view']['path']),'-map','0:v:0','-vsync','0','-frames:v','60','-f','rawvideo','-pix_fmt','rgb24','pipe:1'],stdout=subprocess.PIPE,stderr=log)
                log.close();children.append(c);group.append(c);births[c.pid]=psutil.Process(c.pid).create_time()
            for frame in range(1,61):
                assert not stop and time.monotonic()-began<480 and not (OUT/'STOP.json').exists()
                raw=[];decoded=[]
                for ai,(t,c) in enumerate(zip(ts,group)):
                    content=c.stdout.read(1920*800*3);assert len(content)==1920*800*3,(si,frame,len(content),stop)
                    full=np.frombuffer(content,np.uint8).reshape(800,1920,3)
                    rv=[];dv=[]
                    for cell in sorted(t['cells'],key=lambda v:v['gesture_seed']):
                        side='left' if cell['side']=='A' else 'right';offset=0 if side=='left' else 960
                        rr={};dd={};base=Path(t['render_plan']['path']).parent
                        for view,x,y,shape in [('body',offset,90,(480,600)),('face',offset+480,150,(480,480))]:
                            with Image.open(ROOT/base/'frames'/f'{side}_{view}_{frame:03}.png') as im:
                                assert im.mode=='RGB' and im.size==shape;rr[view]=np.asarray(im).copy()
                            dd[view]=full[y:y+shape[1],x:x+shape[0]].copy()
                        rv.append(rr);dv.append(dd)
                    raw.append(rv);decoded.append(dv)
                for region,(view,(x0,y0,x1,y1)) in REGIONS.items():
                    r=np.array([[v[view][y0:y1,x0:x1] for v in anchor] for anchor in raw],dtype=np.float32)
                    d=np.array([[v[view][y0:y1,x0:x1] for v in anchor] for anchor in decoded],dtype=np.float32)
                    contrasts={}
                    for stage,a in [('raw',r),('decoded',d)]:
                        for effect,deltas in [('expression',a[1]-a[0]),('gesture',a[:,1]-a[:,0])]:
                            contrasts[stage,effect]=deltas
                            for pair in range(2):local.append(dict(source_index=si,speaker=source['speaker'],frame=frame,region=region,stage=stage,effect=effect,pair=pair,**descriptor(deltas[pair])))
                    for effect in ('expression','gesture'):
                        residual=contrasts['decoded',effect]-contrasts['raw',effect]
                        for pair in range(2):local.append(dict(source_index=si,speaker=source['speaker'],frame=frame,region=region,stage='codec_contrast_residual',effect=effect,pair=pair,**descriptor(residual[pair])))
                    for e in range(2):
                        for g in range(2):codec_rows.append(dict(source_index=si,frame=frame,region=region,expression_index=e,gesture_index=g,**descriptor(d[e,g]-r[e,g])))
                    if region=='near_face_fixed':
                        if frame in SELECTED:arrays[f'source{si}_frame{frame:03}_raw_four']=r.astype(np.uint8)
                        for key,deltas in list(contrasts.items())+[(('codec_contrast_residual',ef),contrasts['decoded',ef]-contrasts['raw',ef]) for ef in ('expression','gesture')]:
                            k=f'source{si}_{key[0]}_{key[1]}_near_face_mean_square'
                            arrays.setdefault(k,np.zeros(deltas.shape[1:3],np.float64));arrays[k]+=np.mean(deltas*deltas,axis=(0,3))/60
                if frame%20==0:print(json.dumps(dict(source=source['name'],frame=frame,of=60,elapsed=round(time.monotonic()-began,1))),flush=True)
            for c in group:
                assert c.stdout.read(1)==b'';c.stdout.close();assert c.wait(timeout=15)==0
                processes.append(dict(pid=c.pid,birth=births[c.pid],returncode=c.returncode,exited_and_reaped=True))
            summary=summarize(local)
            for entry in summary:
                cc=[x for x in codec_rows if x['source_index']==si and x['region']==entry['region']];assert len(cc)==240
                entry['codec_single_image_RMSE_RGB8']=float(np.sqrt(np.mean([x['RMSE_RGB8']**2 for x in cc])))
            if si==0:
                old=read('logs/c010_E9_Wayne22_image_signal_20261021/result_v1.json')
                for new in summary:
                    previous=next(x for x in old['summary'] if x['region']==new['region'])
                    for stage in ('raw','decoded','codec_contrast_residual'):
                        for effect in ('expression','gesture'):assert abs(new[stage+'_'+effect]['pooled_RMSE_RGB8']-previous[stage+'_'+effect]['pooled_RMSE_RGB8'])<1e-7
            all_rows+=local;sources.append(dict(source_index=si,name=source['name'],clip=source['clip'],speaker=source['speaker'],quality_notes=source['quality_notes'],summary=summary,CPU_seconds=time.monotonic()-started))
            print('SOURCE_COMPLETE '+source['name'],flush=True)
    finally:
        for c in children:
            if c.poll() is None:c.kill();c.wait(timeout=15)
        done.set();watchdog.join(timeout=2)
        save('decoder_process_exit_v1.json',dict(processes=[dict(pid=c.pid,birth=births[c.pid],returncode=c.returncode,exited_and_reaped=c.poll() is not None) for c in children],stop_reason=stop,peak_RSS_bytes=peaks,seconds=time.monotonic()-began))
    assert not stop and len(processes)==12 and len(all_rows)==12960 and len(codec_rows)==4320
    # Summarize squared RMS with equal clip weight within speakers, then equal speaker weight.
    speakers=[]
    for speaker in sorted({s['speaker'] for s in sources}):
        subset=[s for s in sources if s['speaker']==speaker];out=[]
        for region in REGIONS:
            entry=dict(region=region)
            for stage in ('raw','decoded','codec_contrast_residual'):
                for effect in ('expression','gesture'):
                    k=stage+'_'+effect;entry[k]=float(np.sqrt(np.mean([next(x for x in s['summary'] if x['region']==region)[k]['pooled_RMSE_RGB8']**2 for s in subset])))
            out.append(entry)
        speakers.append(dict(speaker=speaker,clip_count=len(subset),summary=out))
    aggregates=[]
    for region in REGIONS:
        a=dict(region=region,clip_equal={},speaker_equal={})
        for stage in ('raw','decoded','codec_contrast_residual'):
            for effect in ('expression','gesture'):
                k=stage+'_'+effect
                a['clip_equal'][k]=float(np.sqrt(np.mean([next(x for x in s['summary'] if x['region']==region)[k]['pooled_RMSE_RGB8']**2 for s in sources])))
                a['speaker_equal'][k]=float(np.sqrt(np.mean([next(x for x in s['summary'] if x['region']==region)[k]**2 for s in speakers])))
        aggregates.append(a)
    for b in inputs:check(b)
    for b in m['input_bindings']:check(b)
    with (OUT/'fixed_window_maps_and_examples_v1.npz').open('xb') as f:np.savez(f,**arrays)
    save('result_v1.json',dict(status='COMPLETE_SIX_SOURCE_FIXED_ROI_IMAGE_SIGNAL_AND_CODEC_READBACK',input_bindings=inputs,
        execution_plan_binding=bind(NS+'/execution_plan_v1.json'),manifest_binding=admission['manifest_binding'],sources=sources,speakers=speakers,aggregates=aggregates,
        axis_readback=axis,per_frame_contrasts=all_rows,per_frame_codec_errors=codec_rows,arrays_binding=bind(NS+'/fixed_window_maps_and_examples_v1.npz'),
        process_binding=bind(NS+'/decoder_process_exit_v1.json'),all60_frames_all_six_clips_retained=True,raw_PNGs_read=2880,decoded_MP4_frames=720,
        previous_Wayne22_numeric_regression_passed=True,source_clips=6,speaker_count=4,source_SHA_unchanged=True,CPU_seconds=time.monotonic()-began,
        limitations=read(NS+'/execution_plan_v1.json')['limitations'],new_render_calls=0,new_model_calls=0,new_updates=0,ratings=0,human_readability_or_coordination_accepted=False))
    print(json.dumps(dict(status='COMPLETE_SIX_SOURCE_IMAGE_SIGNAL_READBACK',seconds=round(time.monotonic()-began,2),near_face=[dict(name=s['name'],**next(x for x in s['summary'] if x['region']=='near_face_fixed')) for s in sources])),flush=True)

if __name__=='__main__':main()
