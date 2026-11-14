"""CPU original-BVH FK preview of saved E251 outputs; no model imports."""
from pathlib import Path
import ast,hashlib,importlib.util,json,math,shutil,subprocess,time,warnings
ROOT=Path(__file__).absolute().parents[1]
spec=importlib.util.spec_from_file_location('e252_cpu',ROOT/'assets/analyze_e252_solomon_drift_v1.py')
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
OUT=c.OUT;NS=c.NS

def main():
    started=time.monotonic()
    import numpy as np
    from scipy.spatial.transform import Rotation
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.animation import FFMpegWriter
    p=json.loads((OUT/'protocol_v1.json').read_bytes());d=json.loads((OUT/'drift_metrics_v1.json').read_bytes())
    for r in p['inputs']+p['sources']:c.verify(r)
    def budget():
        c.require(time.monotonic()-started<p['render_seconds'] and c.rss()<p['host_rss_bytes'],'Original observed rendering deadline/RSS')
        c.require(sum(x.stat().st_size for x in OUT.iterdir() if x.is_file())+p['reserve_bytes']<=p['raw_export_bytes'],'Export cap')
    def run(args,timeout=30):
        remaining=p['render_seconds']-(time.monotonic()-started)
        c.require(remaining>0,'Remaining render time')
        r=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=min(timeout,remaining))
        c.require(r.returncode==0,'Media subprocess: '+r.stderr.decode('utf8','replace')[-1800:]);return r.stdout
    ffmpeg=shutil.which('ffmpeg');ffprobe=shutil.which('ffprobe');c.require(ffmpeg and ffprobe,'Existing media tools')
    rows={r['binding']['path']:r for r in p['inputs']};media=p['preview']['source_alignment']['paths']
    src=ROOT/media['bvh'];lines=src.read_text('utf8').splitlines();mi=lines.index('MOTION')
    source_indices=p['preview']['source_alignment']['motion_alignment']['selected_source_indices'][:180]
    sampled=np.array([[float(v) for v in lines[mi+3+index].split()] for index in source_indices])
    c.require(sampled.shape==(180,228),'Actual aligned BVH samples')
    tree=ast.parse((ROOT/'assets/render_v5_memorization_review.py').read_bytes())
    ns={'np':np,'Rotation':Rotation}
    funcs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('skeleton','fk')]
    c.require(len(funcs)==2,'Actual FK helper functions')
    exec(compile(ast.Module(body=funcs,type_ignores=[]),str(ROOT/'assets/render_v5_memorization_review.py'),'exec'),ns)
    nodes=ns['skeleton'](lines[:mi]);channels=c.literals('datasets/beat_bvh_layout.py','CANONICAL_SPINE_NECK_141_CHANNELS')
    bankrow=next(r for r in p['inputs'] if r['binding']['path'].endswith('/bank/inputs.npz'))
    with np.load(ROOT/bankrow['binding']['path'],allow_pickle=False) as z:
        bank={k:z[k].astype(np.float64) for k in ('aa_mean','aa_std','face_mean','face_std','raw_gt_axis_angle','raw_gt_face')}
    ci=p['selected_clip_index'];seed=p['selected_seed']
    aa={'GT':bank['raw_gt_axis_angle'][ci,:180].reshape(180,47,3)}
    face={'GT':bank['raw_gt_face'][ci,:180]}
    for steps in (50,25):
        x=np.load(ROOT/c.OLD/f'committed_{steps}_{seed}.npy',allow_pickle=False)[ci].astype(np.float64)
        aa[f'RK4/{steps}']=(x[:,:141]*bank['aa_std']+bank['aa_mean']).reshape(180,47,3)
        face[f'RK4/{steps}']=x[:,141:]*bank['face_std']+bank['face_mean']
    source_rot=Rotation.from_euler('XYZ',sampled[:,channels].reshape(-1,3),degrees=True)
    gt_rot=Rotation.from_rotvec(aa['GT'].reshape(-1,3))
    alignment_deg=float((source_rot.inv()*gt_rot).magnitude().max()*180/math.pi)
    c.require(alignment_deg<.001,'GT rotations match actual BVH; numeric alignment tolerance only')
    positions={};euler_warnings=[]
    for label,angles in aa.items():
        values=np.repeat(sampled[:1],180,axis=0)
        with warnings.catch_warnings(record=True) as caught:
            values[:,channels]=Rotation.from_rotvec(angles.reshape(-1,3)).as_euler('XYZ',degrees=True).reshape(180,141)
        euler_warnings.extend(str(w.message) for w in caught)
        positions[label]=ns['fk'](nodes,values)
    projected={k:np.stack((v[:,:,0]+.3*v[:,:,2],v[:,:,1]+.15*v[:,:,2]),axis=-1) for k,v in positions.items()}
    edges=[(n['parent'],i) for i,n in enumerate(nodes) if n['parent']>=0]
    allxy=np.concatenate(list(projected.values()));low=allxy.min(axis=(0,1));high=allxy.max(axis=(0,1));pad=(high-low)*.06
    selected=d['selected_case'];names=[r['channel'] for r in selected['top_mouth_channels'][:6]]
    facial=c.literals('utils/deployment_contract.py','FACIAL_CHANNELS');ch=[facial.index(n) for n in names]
    allcoeff=np.concatenate([v[:,ch].ravel() for v in face.values()]);yrange=(min(-.02,float(allcoeff.min())-.03),max(1.02,float(allcoeff.max())+.03))
    fig,axes=plt.subplots(2,3,figsize=(12,7),dpi=100,gridspec_kw={'height_ratios':[3,1.6]})
    fig.subplots_adjust(left=.05,right=.98,bottom=.16,top=.87,hspace=.25,wspace=.2)
    header=fig.suptitle('',fontsize=13);artists=[];colors={'GT':'#555555','RK4/50':'#2376b7','RK4/25':'#d67c20'}
    for i,label in enumerate(aa):
        ax=axes[0,i];ax.set_xlim(low[0]-pad[0],high[0]+pad[0]);ax.set_ylim(low[1]-pad[1],high[1]+pad[1]);ax.set_aspect('equal');ax.axis('off');ax.set_title(label,color=colors[label],fontsize=15)
        lc=LineCollection([],colors=colors[label],linewidths=1.7);ax.add_collection(lc)
        ba=axes[1,i];bars=ba.bar(np.arange(6),np.zeros(6),color=colors[label]);ba.set_ylim(*yrange);ba.set_xticks(np.arange(6));ba.set_xticklabels(names,rotation=48,ha='right',fontsize=8);ba.axhline(0,color='#aaa',ls=':',lw=.7);ba.axhline(1,color='#aaa',ls=':',lw=.7);ba.set_ylabel('raw coefficient' if i==0 else '');ba.grid(axis='y',alpha=.2)
        artists.append((label,lc,bars))
    fig.text(.05,.025,'Solomon | seed 144123 | common fixed root/legs and camera | expression coefficients (no face mesh) | exploratory',fontsize=9)
    def frame(t):
        header.set_text(f'Committed frame {t:03d}/179 | clip time {t/15:.3f}s | source time {(100+t)/15:.3f}s')
        for label,lc,bars in artists:
            xy=projected[label][t];lc.set_segments([[xy[a],xy[b]] for a,b in edges])
            for bar,value in zip(bars,face[label][t,ch]):bar.set_height(float(value))
    for t,title in ((0,'cold'),(selected['peak_excess_frame'],'peak'),(179,'last')):
        frame(t);fig.savefig(OUT/f'preview_{title}_v1.png',dpi=120);budget()
    silent=OUT/'preview_silent_v1.mp4';c.require(not silent.exists(),'Fresh video')
    writer=FFMpegWriter(fps=15,codec='libx264',extra_args=['-crf','22','-pix_fmt','yuv420p','-threads','2'])
    with writer.saving(fig,str(silent),dpi=100):
        for t in range(180):frame(t);writer.grab_frame();budget()
    plt.close(fig)
    video=OUT/'solomon_gt_50_25_v1.mp4'
    run([ffmpeg,'-hide_banner','-loglevel','error','-n','-i',str(silent),'-ss',str(100/15),'-t','12','-i',str(ROOT/media['wave']),'-map','0:v:0','-map','1:a:0','-c:v','copy','-c:a','aac','-b:a','128k','-shortest','-movflags','+faststart',str(video)])
    probe=json.loads(run([ffprobe,'-v','error','-count_frames','-show_streams','-show_format','-of','json',str(video)]))
    vs=next(s for s in probe['streams'] if s['codec_type']=='video');audio=next(s for s in probe['streams'] if s['codec_type']=='audio')
    c.require(vs['nb_read_frames']=='180' and vs['avg_frame_rate']=='15/1' and abs(float(probe['format']['duration'])-12)<.1,'Decoded video length/frame count')
    run([ffmpeg,'-hide_banner','-v','error','-i',str(video),'-f','null','-']);budget()
    rows=[r for r in d['per_frame_rows'] if r['clip']==p['selected_clip'] and r['seed']==seed]
    blocks=selected['top_blocks'];blocks=sorted(blocks,key=lambda r:r['window_index'])
    histories=[r for r in d['history_rows'] if r['clip']==p['selected_clip'] and r['seed']==seed]
    fig,ax=plt.subplots(3,1,figsize=(12,8),dpi=120,constrained_layout=True)
    times=np.arange(180)/15
    for steps in (50,25):ax[0].plot(times,[r[f'mouth_RMSE{steps}'] for r in rows],label=f'RK4/{steps}',color=colors[f'RK4/{steps}'])
    ax[0].legend();ax[0].set_ylabel('mouth/jaw RMSE');ax[0].set_title('Solomon, seed 144123: all committed frames and signed block contributions')
    centers=[(r['frame_start']+r['frame_end_exclusive'])/30 for r in blocks];vals=[r['mouth_SSE_excess'] for r in blocks]
    ax[1].bar(centers,vals,width=[(r['frame_end_exclusive']-r['frame_start'])/15*.9 for r in blocks],color=['#d67c20' if x>=0 else '#2376b7' for x in vals]);ax[1].axhline(0,color='#333',lw=.8);ax[1].set_ylabel('SSE25 - SSE50')
    ax[2].plot([r['window_index'] for r in histories[1:]],[r['prefix_mouth_discrepancy_rmse'] for r in histories[1:]],marker='o',label='saved prefix gap');ax[2].set_ylabel('prefix mouth RMSE\n25 vs 50');ax[2].set_xlabel('window index (own previous 20 frames)');ax[2].legend()
    for a in ax[:2]:
        a.set_xlim(0,12);a.set_xlabel('committed clip time (s)')
        for start in p['commit_blocks'][1:]:a.axvline(start[0]/15,color='#999',lw=.5,ls=':')
    for a in ax:a.grid(alpha=.2)
    fig.savefig(OUT/'drift_timeline_v1.png');plt.close(fig);budget()
    outputs=[c.snapshot(NS+'/'+name)['binding'] for name in ('preview_cold_v1.png','preview_peak_v1.png','preview_last_v1.png','preview_silent_v1.mp4','solomon_gt_50_25_v1.mp4','drift_timeline_v1.png')]
    for r in p['inputs']+p['sources']:c.verify(r)
    budget()
    receipt=dict(status='COMPLETE_ORIGINAL_BVH_CPU_PREVIEW',protocol_binding=c.snapshot(NS+'/protocol_v1.json')['binding'],drift_binding=c.snapshot(NS+'/drift_metrics_v1.json')['binding'],artifact_bindings=outputs,original_GT_BVH_alignment_max_deg=alignment_deg,GT_alignment_tolerance_deg=.001,tolerance_role='numeric source alignment only; no scientific acceptance margin',preview_selected_frame=selected['peak_excess_frame'],source_frame_indices=source_indices,source_offsets_and_hierarchy=True,common_fixed_root_legs_unmodeled_joints=True,expression_is_raw_coefficients_no_face_mesh=True,coefficient_channels=names,coefficient_axis_range=list(yrange),projection='x+.3z, y+.15z; fixed common limits',video_frame_count=180,video_fps=15,video_duration_seconds=float(probe['format']['duration']),audio_codec=audio['codec_name'],audio_source_start_seconds=100/15,full_video_audio_decode_passed=True,euler_conversion_warnings=euler_warnings,elapsed_seconds=time.monotonic()-started,peak_rss_bytes=c.rss(),OS_hard_timeout=False,model_calls=0,cuda_calls=0,optimizer_updates=0,independent_review=False,training_admission='NO_GO')
    print(json.dumps(dict(status=receipt['status'],receipt_binding=c.save('render_receipt_v1.json',receipt),elapsed_seconds=receipt['elapsed_seconds'],alignment_deg=alignment_deg)))
if __name__=='__main__':main()
