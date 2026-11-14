# -*- coding: utf-8 -*-
"""Independent frame30 replay plus fixed contrast plots; no render/model call."""
from pathlib import Path
import hashlib,json,shutil,subprocess
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

ROOT=Path(__file__).resolve().parents[1]
NS='logs/c010_E9_Wayne22_image_signal_20261021';OUT=ROOT/NS
BASES=('logs/c010_E9_Wayne22_pair_preview_20261021','logs/c010_E9_Wayne22_E2_pair_preview_20261021')


def read(p):return json.loads((ROOT/p).read_text('utf8'))


def bind(p):
    f=ROOT/p;h=hashlib.sha256()
    with f.open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
    return dict(path=p,bytes=f.stat().st_size,sha256=h.hexdigest())


def main():
    r=read(NS+'/result_v1.json');plan=read(NS+'/plan_v1.json')
    for b in r['input_bindings']+[r['plan_binding'],r['arrays_binding']]:assert bind(b['path'])==b
    ffmpeg=shutil.which('ffmpeg');assert ffmpeg
    decoded=[]
    for n in BASES:
        e=read(n+'/encoding_and_decode_receipt_v1.json')
        value=subprocess.run([ffmpeg,'-v','error','-hwaccel','none','-threads','2','-i',str(ROOT/e['video_binding']['path']),
            '-vf','select=eq(n\\,29)','-vsync','0','-frames:v','1','-f','rawvideo','-pix_fmt','rgb24','pipe:1'],
            capture_output=True,check=True,timeout=20).stdout
        assert len(value)==1920*800*3
        decoded.append(np.frombuffer(value,np.uint8).reshape(800,1920,3))
    replay=[]
    for region,spec in plan['regions'].items():
        view=spec['view'];x0,y0,x1,y1=spec['box_xyxy'];raw=[];dec=[]
        for n,full in zip(BASES,decoded):
            raw_sides=[];dec_sides=[]
            for side,base in [('left',0),('right',960)]:
                with Image.open(ROOT/n/'frames'/f'{side}_{view}_030.png') as image:
                    raw_sides.append(np.asarray(image)[y0:y1,x0:x1].astype(np.float64))
                ox,oy=(base,90) if view=='body' else (base+480,150)
                dec_sides.append(full[oy+y0:oy+y1,ox+x0:ox+x1].astype(np.float64))
            raw.append(raw_sides);dec.append(dec_sides)
        raw=np.asarray(raw);dec=np.asarray(dec)
        contrasts={}
        for stage,a in [('raw',raw),('decoded',dec)]:
            contrasts[stage,'expression']=a[1]-a[0]
            contrasts[stage,'gesture']=np.stack((a[0,1]-a[0,0],a[1,1]-a[1,0]))
        for effect in ('expression','gesture'):
            contrasts['codec_contrast_residual',effect]=contrasts['decoded',effect]-contrasts['raw',effect]
        for (stage,effect),deltas in contrasts.items():
            for pair in range(2):
                expected=next(row for row in r['per_frame_contrasts'] if row['frame']==30 and row['region']==region and row['stage']==stage and row['effect']==effect and row['pair']==pair)
                mae=float(np.abs(deltas[pair]).mean());rmse=float(np.sqrt(np.mean(deltas[pair]**2)))
                delta=max(abs(mae-expected['MAE_RGB8']),abs(rmse-expected['RMSE_RGB8']))
                assert delta<2e-5
                replay.append(dict(region=region,stage=stage,effect=effect,pair=pair,max_descriptor_error_RGB8=delta))
    # No outcome-selected illustration frames or scales.
    with np.load(ROOT/r['arrays_binding']['path'],allow_pickle=False) as z:
        fig,axes=plt.subplots(3,4,figsize=(12,9),layout='constrained')
        saturation=[]
        for row,frame in enumerate(plan['selected_illustration_frames']):
            images=z[f'frame{frame:03}_raw_four']
            e=z[f'frame{frame:03}_expression_abs_G1'];g=z[f'frame{frame:03}_gesture_abs_E1']
            for col,(value,title) in enumerate([(images[0,0],'E1/G1 raw'),(images[1,0],'E2/G1 raw'),
                    (e,'Only expression: |E2/G1-E1/G1|'),(g,'Only gesture: |E1/G2-E1/G1|')]):
                ax=axes[row,col]
                if col<2:ax.imshow(value,interpolation='nearest')
                else:
                    ax.imshow(value,cmap='magma',vmin=0,vmax=32,interpolation='nearest')
                    saturation.append(dict(frame=frame,effect='expression' if col==2 else 'gesture',fraction_abs_mean_at_or_above_display32=float(np.mean(value>=32))))
                ax.set_title(title,fontsize=9);ax.set_xticks([]);ax.set_yticks([])
                if col==0:ax.set_ylabel(f'Frame {frame:02}',fontsize=10)
        fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,32),cmap='magma'),ax=axes[:,2:].ravel().tolist(),shrink=.55,
            label='Mean absolute RGB8 difference (display saturates at32)')
        fig.suptitle('Existing Wayne22: fixed256px near-face window; all inputs unchanged\nFalse-color differences are amplified diagnostics, not visible color or coordination scores',fontsize=11)
        p=OUT/'fixed_near_face_difference_examples_v1.png';assert not p.exists();fig.savefig(p,dpi=150);plt.close(fig)
    fig,axes=plt.subplots(3,1,figsize=(11,8),sharex=True,layout='constrained')
    titles={'near_face_fixed':'Fixed near-face256x256','face_view_full':'Full face view480x480 (also shoulders/hands/background)',
            'body_full':'Full body view480x600 (also fixed lower body/background)'}
    for ax,region in zip(axes,('near_face_fixed','face_view_full','body_full')):
        for stage,style in [('raw','-'),('decoded','--')]:
            for effect,color in [('expression','#2468b0'),('gesture','#cc6d28')]:
                values=[]
                for frame in range(1,61):
                    rows=[x for x in r['per_frame_contrasts'] if x['region']==region and x['frame']==frame and x['stage']==stage and x['effect']==effect]
                    assert len(rows)==2
                    values.append(np.sqrt(np.mean([x['RMSE_RGB8']**2 for x in rows])))
                ax.plot(np.arange(60)/15,values,style,color=color,label=effect+' / '+stage,lw=1.5)
        ax.set_title(titles[region],fontsize=10);ax.set_ylabel('RGB8 difference RMS');ax.grid(alpha=.25)
    axes[0].legend(ncol=2,fontsize=9);axes[-1].set_xlabel('Same source timestamp (seconds); no temporal derivatives')
    fig.suptitle('Same-frame image contrasts across compositions\nWhole-window gesture contrast includes head displacement and occlusion; not evidence of masking or coherence',fontsize=11)
    p=OUT/'all60_fixed_window_contrasts_v1.png';assert not p.exists();fig.savefig(p,dpi=150);plt.close(fig)
    result=dict(status='PASS_INDEPENDENT_FRAME30_RGB64_REPLAY_AND_FIXED_DIAGNOSTIC_PLOTS',
        result_binding=bind(NS+'/result_v1.json'),source_binding=bind('assets/review_c010_E9_Wayne22_image_signal_v1.py'),
        independent_replay=replay,max_replay_error_RGB8=max(row['max_descriptor_error_RGB8'] for row in replay),
        engineering_tolerance_RGB8=2e-5,tolerance_is_not_quality_gate=True,heatmap_saturation=saturation,
        plot_bindings=[bind(NS+'/'+name) for name in ('fixed_near_face_difference_examples_v1.png','all60_fixed_window_contrasts_v1.png')],
        plot_visual_review_pending=True,frames_cherry_picked=False,perceptibility_or_coordination_accepted=False)
    with (OUT/'independent_readback_and_plots_v1.json').open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(dict(status=result['status'],max_replay_error_RGB8=result['max_replay_error_RGB8'])))


if __name__=='__main__':main()
