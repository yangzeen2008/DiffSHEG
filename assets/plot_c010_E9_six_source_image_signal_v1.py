# -*- coding: utf-8 -*-
"""Static scientific plots and fixed-frame ROI examples from the completed readback."""
from pathlib import Path
import json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];NS='logs/c010_E9_six_source_image_signal_20261021';OUT=ROOT/NS

def bind(p):
    f=ROOT/p;return dict(path=p,bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest())
def main():
    result=json.loads((OUT/'result_v1.json').read_text('utf8'));assert result['all60_frames_all_six_clips_retained']
    rows=result['per_frame_contrasts'];plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    fig,axes=plt.subplots(6,2,figsize=(13,17),sharex=True,constrained_layout=True)
    plotted=[]
    for si,s in enumerate(result['sources']):
        for col,region in enumerate(('near_face_fixed','face_view_full')):
            ax=axes[si,col]
            for stage,label,color,style in [('raw','Raw expression','#2b6cb0','-'),('decoded','MP4 expression','#238b45','--'),('codec_contrast_residual','Codec contrast residual','#d66a17',':')]:
                a=[r for r in rows if r['source_index']==si and r['region']==region and r['effect']=='expression' and r['stage']==stage]
                curve=[float(np.sqrt(np.mean([r['RMSE_RGB8']**2 for r in a if r['frame']==f]))) for f in range(1,61)]
                assert len(a)==120
                ax.plot(range(1,61),curve,label=label,color=color,linestyle=style,linewidth=1.35)
                plotted.append(dict(source_index=si,region=region,stage=stage,curve_RMSE_RGB8=curve))
            ax.set_title(f"{s['name']} | "+('fixed near-face 256x256' if col==0 else 'full face view 480x480'))
            ax.set_ylabel('RGB8 contrast RMS');ax.grid(alpha=.2);ax.set_ylim(bottom=0)
            if si==0:ax.legend(fontsize=8)
            if si==5:ax.set_xlabel('Fixed frame index (dependent frames, no independent n=60)')
    fig.suptitle('Same-gesture expression response and MP4 contrast contamination | all six fixed clips\nRMS over G1/G2 each frame; no human visibility threshold or coordination score',fontsize=13)
    path=OUT/'all60_expression_and_codec_curves_v1.png';assert not path.exists();fig.savefig(path,dpi=150);plt.close(fig)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',21);small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',17)
    panel=Image.new('RGB',(1536,1935),'#20252c');d=ImageDraw.Draw(panel)
    titles=('E1/G1 raw','E2/G1 raw','E1/G2 raw','E2/G2 raw','abs dE at G1','abs dE at G2')
    d.text((10,8),'Fixed frame30, same 256x256 rectangle | heatmaps mean abs RGB8 0..32 | diagnostic only',font=font,fill='white')
    with np.load(OUT/'fixed_window_maps_and_examples_v1.npz',allow_pickle=False) as z:
        for si,s in enumerate(result['sources']):
            y=45+si*310;d.text((8,y),s['name']+' | pose/occlusion retained',font=font,fill='#e2b86d')
            r=z[f'source{si}_frame030_raw_four'];assert r.shape==(2,2,256,256,3)
            cells=[r[0,0],r[1,0],r[0,1],r[1,1]]
            for g in (0,1):
                delta=np.abs(r[1,g].astype(float)-r[0,g].astype(float)).mean(axis=-1)
                scale=np.clip(delta/32,0,1);cells.append((scale[...,None]*np.array([255,80,20])).astype(np.uint8))
            for ci,cell in enumerate(cells):
                d.text((ci*256+5,y+30),titles[ci],font=small,fill='white');panel.paste(Image.fromarray(cell),(ci*256,y+52))
    path2=OUT/'fixed_frame30_expression_contact_sheet_v1.png';assert not path2.exists();panel.save(path2)
    receipt=dict(status='PLOTTED_FROZEN_ALL_FRAME_METRICS_AND_FRAME30_ROIS',result_binding=bind(NS+'/result_v1.json'),
        arrays_binding=bind(NS+'/fixed_window_maps_and_examples_v1.npz'),script_binding=bind('assets/plot_c010_E9_six_source_image_signal_v1.py'),
        figure_bindings=[bind(NS+'/all60_expression_and_codec_curves_v1.png'),bind(NS+'/fixed_frame30_expression_contact_sheet_v1.png')],
        curves=plotted,selected_illustration_frame=30,all60_frame_statistics=True,heatmap_abs_mean_RGB8_range=[0,32],
        adaptive_cropping=False,render_calls=0,new_model_calls=0,new_updates=0,ratings=0,human_readability_or_coordination_accepted=False)
    with (OUT/'figure_receipt_v1.json').open('x',encoding='utf8') as f:json.dump(receipt,f,ensure_ascii=False,indent=2,allow_nan=False)
    print('PLOTTED SIX_SOURCE_FIXED_ROI_RESPONSE')

if __name__=='__main__':main()
