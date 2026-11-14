# -*- coding: utf-8 -*-
"""All8 saved-output CPU skeleton/audio previews, no inference or model import."""
from pathlib import Path
import ast,importlib.util,json,math,subprocess,time,warnings
ROOT=Path(__file__).absolute().parents[1]
s=importlib.util.spec_from_file_location('e262_analysis',ROOT/'assets/analyze_e262_open_val_residuals_v1.py');c=importlib.util.module_from_spec(s);s.loader.exec_module(c)
def main():
    start=time.monotonic();p=c.load(c.NS+'/protocol_v1.json');diagnosis=c.load(c.NS+'/residual_metrics_v1.json')
    import numpy as np
    from scipy.spatial.transform import Rotation
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.animation import FFMpegWriter
    for x in p['inputs']+p['sources']+list(p['tools'].values()):c.r.verify(x)
    bank,data=c.read_data(p);channels=c.literals('datasets/beat_bvh_layout.py','CANONICAL_SPINE_NECK_141_CHANNELS');facial=c.literals('utils/deployment_contract.py','FACIAL_CHANNELS');face_idx=[facial.index(n) for n in p['fixed_facial_channels']]
    tree=ast.parse((ROOT/'assets/render_v5_memorization_review.py').read_bytes());nodes=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in ('skeleton','fk')];assert len(nodes)==2
    helpers=dict(np=np,Rotation=Rotation);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(ROOT/'assets/render_v5_memorization_review.py'),'exec'),helpers)
    ffmpeg=p['tools']['ffmpeg']['binding']['path'];ffprobe=p['tools']['ffprobe']['binding']['path'];matplotlib.rcParams['animation.ffmpeg_path']=ffmpeg
    def budget():assert time.monotonic()-start<180 and c.rss()<2<<30 and c.export_bytes()+(1<<20)<=32<<20
    def run(args,limit=20):
        remaining=180-(time.monotonic()-start);assert remaining>0
        out=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=min(limit,remaining));assert out.returncode==0,out.stderr.decode('utf8','replace')[-1200:];return out.stdout
    colors=dict(GT='#59677a',reference='#2478b5',candidate='#cc7828');labels=dict(GT='Original GT',reference='Joint RK4/50',candidate='Expression50 / gesture25')
    previews=[];poses_for_sheets={};warnings_seen=[]
    for ci,clip in enumerate(p['clips']):
        media=p['raw_sources'][ci]['paths'];assert p['raw_sources'][ci]['clip']==clip
        lines=(ROOT/media['bvh']).read_text('utf8').splitlines();mi=lines.index('MOTION');rawfps=1/float(lines[mi+2].split(':',1)[1]);assert abs(rawfps-120)/120<1e-3
        source_indices=np.rint(np.arange(100,280)/15*120).astype(np.int64);sampled=np.asarray([[float(v) for v in lines[mi+3+i].split()] for i in source_indices]);assert sampled.shape==(180,228)
        skeleton=helpers['skeleton'](lines[:mi]);edges=[(n['parent'],i) for i,n in enumerate(skeleton) if n['parent']>=0]
        gt=bank['raw_gt_axis_angle'][ci,:180].reshape(180,47,3);alignment=float(np.rad2deg((Rotation.from_euler('XYZ',sampled[:,channels].reshape(-1,3),degrees=True).inv()*Rotation.from_rotvec(gt.reshape(-1,3))).magnitude()).max());assert alignment<.001
        projected={};faces={}
        for pair in p['pairs']:
            seed=pair['seed']
            for variant in ('GT','reference','candidate'):
                aa=gt if variant=='GT' else data[variant,seed]['aa'][ci];faces[variant,seed]=bank['raw_gt_face'][ci,:180] if variant=='GT' else data[variant,seed]['face'][ci]
                values=np.repeat(sampled[:1],180,axis=0)
                with warnings.catch_warnings(record=True) as observed:values[:,channels]=Rotation.from_rotvec(aa.reshape(-1,3)).as_euler('XYZ',degrees=True).reshape(180,141)
                warnings_seen.extend(str(x.message) for x in observed)
                positions=helpers['fk'](skeleton,values);projected[variant,seed]=np.stack((positions[:,:,0]+.3*positions[:,:,2],positions[:,:,1]+.15*positions[:,:,2]),axis=-1)
        allxy=np.concatenate(list(projected.values()));low=allxy.min(axis=(0,1));high=allxy.max(axis=(0,1));pad=np.maximum((high-low)*.06,1)
        limits=(low-pad,high+pad);coeff=np.concatenate([x[:,face_idx].ravel() for x in faces.values()]);face_limits=(min(-.02,float(coeff.min())-.03),max(1.02,float(coeff.max())+.03))
        for pair in p['pairs']:
            seed=pair['seed'];name=clip.split('_')[1]+'_'+str(seed);fig,axes=plt.subplots(2,3,figsize=(10,6),dpi=90,gridspec_kw={'height_ratios':[3,1.4]})
            fig.subplots_adjust(left=.06,right=.98,bottom=.21,top=.85,hspace=.25,wspace=.22);title=fig.suptitle('',fontsize=12);artists=[]
            for col,variant in enumerate(('GT','reference','candidate')):
                ax=axes[0,col];ax.set_xlim(limits[0][0],limits[1][0]);ax.set_ylim(limits[0][1],limits[1][1]);ax.set_aspect('equal');ax.axis('off');ax.set_title(labels[variant],color=colors[variant],fontsize=11)
                line=LineCollection([],colors=colors[variant],linewidths=1.6);ax.add_collection(line)
                ax=axes[1,col];bars=ax.bar(range(4),[0]*4,color=colors[variant]);ax.set_ylim(*face_limits);ax.set_xticks(range(4));ax.set_xticklabels(p['fixed_facial_channels'],rotation=38,ha='right',fontsize=7);ax.axhline(0,color='#888',lw=.5);ax.axhline(1,color='#aaa',ls=':',lw=.6);ax.set_ylabel('raw coefficient' if col==0 else '',fontsize=8);artists.append((variant,line,bars))
            fig.text(.05,.025,'Fixed root/legs and common camera | raw coefficients, no face mesh | no smoothing | open development',fontsize=8)
            def frame(t):
                title.set_text(f'{clip} | seed {seed} | frame {t:03d}/179 | source {(100+t)/15:.3f}s')
                for variant,line,bars in artists:
                    xy=projected[variant,seed][t];line.set_segments([xy[[a,b]] for a,b in edges])
                    for bar,value in zip(bars,faces[variant,seed][t,face_idx]):bar.set_height(float(value))
            frame(90);poster=c.OUT/(name+'_mid_v1.png');assert not poster.exists();fig.savefig(poster,dpi=120);budget()
            silent=c.OUT/(name+'_silent_v1.mp4');assert not silent.exists();writer=FFMpegWriter(fps=15,codec='libx264',extra_args=['-crf','23','-pix_fmt','yuv420p','-threads','2'])
            with writer.saving(fig,str(silent),dpi=90):
                for t in range(180):frame(t);writer.grab_frame();budget()
            plt.close(fig);video=c.OUT/(name+'_gt50branch_v1.mp4');assert not video.exists()
            run([ffmpeg,'-hide_banner','-loglevel','error','-n','-i',str(silent),'-ss',str(100/15),'-t','12','-i',str(ROOT/media['wave']),'-map','0:v:0','-map','1:a:0','-c:v','copy','-c:a','aac','-b:a','128k','-shortest','-movflags','+faststart',str(video)])
            probe=json.loads(run([ffprobe,'-v','error','-count_frames','-show_streams','-show_format','-of','json',str(video)]));v=next(x for x in probe['streams'] if x['codec_type']=='video');audio=next(x for x in probe['streams'] if x['codec_type']=='audio')
            assert v['nb_read_frames']=='180' and v['avg_frame_rate']=='15/1' and abs(float(probe['format']['duration'])-12)<.1
            run([ffmpeg,'-hide_banner','-loglevel','error','-i',str(video),'-f','null','-']);budget()
            previews.append(dict(clip=clip,seed=seed,video_binding=c.r.snapshot(video)['binding'],silent_binding=c.r.snapshot(silent)['binding'],poster_binding=c.r.snapshot(poster)['binding'],video_frames=180,fps=15,duration_seconds=float(probe['format']['duration']),audio_codec=audio['codec_name'],source_audio_binding=next(x['binding'] for x in p['inputs'] if x['binding']['path']==media['wave']),audio_start_seconds=100/15,full_audio_video_decode_passed=True,GT_BVH_alignment_max_deg=alignment,source_indices=source_indices.tolist(),camera_limits=[x.tolist() for x in limits],coefficient_axis_limits=list(face_limits),same_camera_across_methods_and_seeds=True))
            poses_for_sheets[ci,seed]=dict(edges=edges,projected={v:projected[v,seed][90] for v in ('GT','reference','candidate')},limits=limits)
    sheet_bindings=[]
    for pair in p['pairs']:
        seed=pair['seed'];fig,axes=plt.subplots(4,3,figsize=(10,15),constrained_layout=True)
        for ci,clip in enumerate(p['clips']):
            z=poses_for_sheets[ci,seed]
            for col,v in enumerate(('GT','reference','candidate')):
                ax=axes[ci,col];xy=z['projected'][v];ax.add_collection(LineCollection([xy[[a,b]] for a,b in z['edges']],colors=colors[v],linewidths=1.3));ax.set_xlim(z['limits'][0][0],z['limits'][1][0]);ax.set_ylim(z['limits'][0][1],z['limits'][1][1]);ax.set_aspect('equal');ax.axis('off');ax.set_title(clip.split('_')[1].title()+' | '+labels[v],fontsize=10)
        fig.suptitle(f'All four clips, seed {seed}: fixed midpoint frame90\nCommon root/legs, actual modeled rotations; not full-body locomotion or perception evaluation',fontsize=11)
        path=c.OUT/f'contact_seed{seed}_v1.png';assert not path.exists();fig.savefig(path,dpi=120);plt.close(fig);sheet_bindings.append(c.r.snapshot(path)['binding']);budget()
    fig,axes=plt.subplots(4,2,figsize=(13,12),constrained_layout=True)
    for ci,clip in enumerate(p['clips']):
        for col,pair in enumerate(p['pairs']):
            seed=pair['seed'];rows=[x for x in diagnosis['per_frame_rows'] if x['clip']==clip and x['seed']==seed];ax=axes[ci,col]
            for variant,color in [('reference',colors['reference']),('candidate',colors['candidate'])]:
                ax.plot(np.arange(180)/15,[x['arm_'+variant+'_RMS_deg'] for x in rows],color=color,label=labels[variant],lw=1.2)
            for lo,hi in p['commit_blocks'][1:]:ax.axvline(lo/15,color='#999',lw=.5,ls=':')
            ax.set_title(f'{clip.split("_")[1].title()} seed{seed}');ax.set_ylabel('Arm SO3 RMS error (deg)');ax.set_xlabel('clip seconds');ax.set_xlim(0,12);ax.grid(alpha=.15)
    axes[0,0].legend(fontsize=8);fig.suptitle('All8 complete trajectories; dotted lines are new commit blocks\nError changes and history feedback remain observational, not a causal diagnosis',fontsize=12)
    path=c.OUT/'all8_arm_error_timeline_v1.png';assert not path.exists();fig.savefig(path,dpi=120);plt.close(fig);timeline=c.r.snapshot(path)['binding'];budget()
    for x in p['inputs']+p['sources']+list(p['tools'].values()):c.r.verify(x)
    assert len(previews)==8
    receipt=dict(status='COMPLETE_ALL8_ORIGINAL_BVH_AUDIO_PREVIEWS',source_snapshot=c.r.snapshot('assets/render_e262_open_val_previews_v1.py'),protocol_binding=c.r.snapshot(c.NS+'/protocol_v1.json')['binding'],diagnosis_binding=c.r.snapshot(c.NS+'/residual_metrics_v1.json')['binding'],preview_rows=previews,contact_sheet_bindings=sheet_bindings,timeline_binding=timeline,all8_pairs_retained=True,frame_selection_fixed_at90_not_quality_ranked=True,unmodeled_root_and_legs_fixed=True,raw_coefficients_no_face_mesh=True,no_temporal_smoothing=True,GT_alignment_tolerance_deg=.001,numerical_tolerance_not_scientific_margin=True,euler_conversion_warnings=sorted(set(warnings_seen)),elapsed_seconds=time.monotonic()-start,peak_rss_bytes=c.rss(),OS_hard_limit_claim=False,model_calls=0,cuda_calls=0,optimizer_updates=0,independent_review=False,training_admission='NO_GO')
    print(json.dumps(dict(status=receipt['status'],binding=c.save('render_receipt_v1.json',receipt),previews=8,seconds=receipt['elapsed_seconds'],peak_rss=receipt['peak_rss_bytes'])))
if __name__=='__main__':main()
