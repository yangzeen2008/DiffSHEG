"""E141 normal-speed, source-bound body/wrist-local hand comparison."""
import json
import shutil
import subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.animation import FFMpegWriter
from scipy.spatial.transform import Rotation
import soundfile as sf
import analyze_v5_hand_field_regression as a
import render_v5_memorization_review as v
from datasets.beat_bvh_layout import CANONICAL_SPINE_NECK_141_CHANNELS


def main():
    bank=dict(np.load(a.SOURCE/'evaluation_data.npz',allow_pickle=False))
    provenance=a.read(a.ROOT/'paper-workbench/records/2026-09-25-val-source-index-map.json')
    temporal=a.read(a.ROOT/'data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/val/temporal_alignment_manifest.json')
    outputs=[('GT',bank['target']),('E9',np.load(a.SOURCE/'e9_rolling.npy')),
             ('E140',np.load(a.SOURCE/'gesture_only_rolling.npy'))]
    ffmpeg=shutil.which('ffmpeg');assert ffmpeg
    matplotlib.rcParams['animation.ffmpeg_path']=ffmpeg
    results=[]
    # Both supports from the frozen E140 failures, selected before visual review.
    for ci in (3,4):
        start=a.STARTS[ci]
        row=next(r for r in provenance['clips'] if r['first_index']<=start<r['end_index_exclusive'])
        clip=next(c for c in temporal['clips'] if c['source']['motion_path'].replace('\\','/').endswith('/'+row['clip']+'.bvh'))
        source=a.ROOT/clip['source']['motion_path']
        hierarchy,raw,fps=v.read_full_bvh(source)
        frame_start=(start-row['first_index'])*10+20
        source_frames=v.source_frames_at_15fps(raw,fps,frame_start,200)
        nodes=v.skeleton(hierarchy);channels=np.array(CANONICAL_SPINE_NECK_141_CHANNELS)
        body=[];hands={'RightHand':[],'LeftHand':[]};labels=[]
        for label,data in outputs:
            joined=data[ci,:,20:30].reshape(200,192)
            aa=joined[:,:141]*np.maximum(bank['aa_std'],.01)+bank['aa_mean']
            rot=Rotation.from_rotvec(aa.reshape(-1,3))
            if label=='GT':
                truth=Rotation.from_euler('XYZ',source_frames[:,channels].reshape(-1,3),degrees=True)
                max_error=float(np.rad2deg((truth.inv()*rot).magnitude()).max());assert max_error<.001
            full=np.repeat(source_frames[:1],200,axis=0)
            full[:,channels]=rot.as_euler('XYZ',degrees=True).reshape(200,141)
            body.append(v.fk(nodes,full));labels.append(label)
            # Preserve only intrinsic finger channels for a stable wrist-local
            # comparison. This is a diagnostic coordinate view, not a repair.
            local=full.copy()
            finger_channels=[ch for node in nodes if node['name'].startswith(('RightHand','LeftHand'))
                             and node['name'] not in ('RightHand','LeftHand') for _,ch in node['channels']]
            all_rot=[ch for node in nodes for name,ch in node['channels'] if name.endswith('rotation')]
            local[:,list(set(all_rot)-set(finger_channels))]=0
            pos=v.fk(nodes,local)
            for side in hands:
                root=next(i for i,n in enumerate(nodes) if n['name']==side)
                ids=[]
                for i,n in enumerate(nodes):
                    parent=i
                    while parent>=0 and parent!=root:parent=nodes[parent]['parent']
                    if parent==root:ids.append(i)
                q=pos[:,ids]-pos[:,root:root+1]
                hands[side].append((q,ids))
        fig,axes=plt.subplots(3,3,figsize=(12,10),layout='constrained',facecolor='#f7f8fa')
        records=[]
        colors=['#aa711c','#526575','#d46330']
        for rr,kind in enumerate(('body','RightHand','LeftHand')):
            points=[p if kind=='body' else hands[kind][k][0] for k,p in enumerate(body)]
            if kind=='body':
                projected=[np.stack((p[:,:,0]+.25*p[:,:,2],p[:,:,1]),-1) for p in points]
                edges=[(n['parent'],i) for i,n in enumerate(nodes) if n['parent']>=0]
            else:
                # Looking down the hand's local Z axis with a small depth component.
                projected=[np.stack((p[:,:,0]+.35*p[:,:,2],p[:,:,1]+.2*p[:,:,2]),-1) for p in points]
                ids=hands[kind][0][1];lookup={x:i for i,x in enumerate(ids)}
                edges=[(lookup[nodes[i]['parent']],lookup[i]) for i in ids if nodes[i]['parent'] in lookup]
            allp=np.concatenate(projected);lo=allp.min((0,1));hi=allp.max((0,1));pad=max(float((hi-lo).max())*.08,1)
            for k,(label,q,color) in enumerate(zip(labels,projected,colors)):
                ax=axes[rr,k];lc=LineCollection([],colors=color,linewidths=1.5 if rr==0 else 2)
                ax.add_collection(lc);ax.set_xlim(lo[0]-pad,hi[0]+pad);ax.set_ylim(lo[1]-pad,hi[1]+pad)
                ax.set_aspect('equal');ax.axis('off');ax.set_title(f'{label} | {kind}')
                records.append((lc,q,edges))
        title=fig.suptitle('')
        fig.text(.5,.004,'15 fps / real time | wrist-local hand views | fixed root and legs | no face mesh or post-processing',ha='center',fontsize=9)
        silent=a.OUT/f'clip{start}_hands_silent.mp4'
        assert not silent.exists()
        with FFMpegWriter(fps=15,codec='libx264',extra_args=['-crf','19','-pix_fmt','yuv420p','-threads','2']).saving(fig,str(silent),100) as writer:
            for frame in range(200):
                for lc,q,edges in records:lc.set_segments([q[frame,[x,y]] for x,y in edges])
                title.set_text(f'E140 residual hand failures | known clip {start} | {frame/15:.2f}s')
                writer.grab_frame()
                if frame in (0,60,150):fig.savefig(a.OUT/f'clip{start}_frame{frame}.png',dpi=100)
        plt.close(fig)
        audio,rate=sf.read(source.with_suffix('.wav'),dtype='float32')
        assert rate==clip['source']['audio_sample_rate'] and len(audio)==clip['source']['audio_samples']
        offset=round(frame_start/15*rate);wav=a.OUT/f'clip{start}_audio.wav'
        sf.write(wav,audio[offset:offset+round(200/15*rate)],rate)
        final=a.OUT/f'clip{start}_hands.mp4'
        subprocess.run([ffmpeg,'-hide_banner','-loglevel','error','-n','-i',str(silent),'-i',str(wav),'-c:v','copy','-c:a','aac','-shortest',str(final)],check=True)
        subprocess.run([ffmpeg,'-hide_banner','-loglevel','error','-i',str(final),'-f','null','-'],check=True)
        results.append({'start':start,'source':str(source),'start_frame_15fps':frame_start,'gt_rotation_max_error_deg':max_error,'frames':200,'fps':15,'decode':'PASS','video':final.name})
        print(json.dumps(results[-1]),flush=True)
    (a.OUT/'visual_metadata.json').write_text(json.dumps({'clips':results,'source_sha256':a.sha(__import__('pathlib').Path(__file__)),
        'limits':'Both E140 failure-support clips (3000 first window and4000 rolling). Diagnostic skeleton projection, not full mesh, independent/blind naturalness or hand-contact assessment.'},indent=2),encoding='utf-8')


if __name__=='__main__':main()
