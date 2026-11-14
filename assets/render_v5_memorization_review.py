"""CPU-only paired stick-skeleton video, with cached GT checked against source BVH."""
from pathlib import Path
import argparse
import json
import math
import shutil
import numpy as np
from scipy.spatial.transform import Rotation
import soundfile as sf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.animation import FFMpegWriter
import subprocess
import run_v5_memorization_benchmark as b
from sync_v1_bvh_export import read_full_bvh, source_frames_at_15fps
from datasets.beat_bvh_layout import CANONICAL_SPINE_NECK_141_CHANNELS


def skeleton(hierarchy):
    nodes=[]; stack=[]; pending=None; channel_count=0
    for line in hierarchy:
        words=line.strip().split()
        if not words:continue
        if words[0] in ('ROOT','JOINT') or words[:2]==['End','Site']:
            name=words[1] if words[0]!='End' else f'end_{len(nodes)}'
            pending=len(nodes)
            nodes.append({'name':name,'parent':stack[-1] if stack else -1,'channels':[], 'offset':None})
        elif words[0]=='{':stack.append(pending)
        elif words[0]=='}':stack.pop()
        elif words[0]=='OFFSET':nodes[stack[-1]]['offset']=np.array(words[1:],float)
        elif words[0]=='CHANNELS':
            names=words[2:]; nodes[stack[-1]]['channels']=list(zip(names,range(channel_count,channel_count+len(names))))
            channel_count+=len(names)
    assert channel_count==228
    return nodes


def fk(nodes,values):
    positions=np.zeros((len(values),len(nodes),3))
    matrices=np.repeat(np.eye(3)[None,None],len(values),axis=0)
    matrices=np.repeat(matrices,len(nodes),axis=1)
    for i,node in enumerate(nodes):
        local=np.repeat(node['offset'][None],len(values),axis=0)
        angles=[]; axes=[]
        for name,index in node['channels']:
            if name.endswith('position'):local[:,'XYZ'.index(name[0])]+=values[:,index]
            else:angles.append(values[:,index]); axes.append(name[0])
        rot=Rotation.from_euler(''.join(axes),np.array(angles).T,degrees=True).as_matrix() if angles else np.repeat(np.eye(3)[None],len(values),axis=0)
        parent=node['parent']
        if parent<0:positions[:,i]=local;matrices[:,i]=rot
        else:
            positions[:,i]=positions[:,parent]+np.einsum('bij,bj->bi',matrices[:,parent],local)
            matrices[:,i]=matrices[:,parent]@rot
    return positions


def main(out=b.OUT, previous_dir=None, step=None):
    report_path=out/'report.json'
    if report_path.exists():
        report=json.loads(report_path.read_text())
    else:
        # The paired seen assessment is immutable while the final held-out check runs.
        expected_step=2048 if step is None else step
        seen=json.loads((out/f'seen_step{expected_step:04d}_report.json').read_text())
        assert seen['step']==expected_step and seen['split']=='seen'
        report={'updates':seen['step']}
    if step is not None:assert report['updates']==step
    protocol=json.loads((out/'protocol.json').read_text())
    bank=dict(np.load(out/'data.npz',allow_pickle=False))
    outputs=np.load(out/f"seen_step{report['updates']:04d}_outputs.npz",allow_pickle=False)
    temporal=json.loads((b.CACHE/'temporal_alignment_manifest.json').read_text())
    count=0; clips=[]
    for clip in temporal['clips']:
        n=(int(clip['target_frames'])//15*15-34)//10+1
        clips.append((count,count+n,clip));count+=n
    assert count==38468, 'Train source-map count needs separate investigation'
    selected=protocol['selection']['seen'][0]
    start=selected['start']
    first,last,clip=next(c for c in clips if c[0]<=start<c[1])
    assert selected['indices'][-1]<last
    source=b.ROOT/clip['source']['motion_path']
    hierarchy,raw,fps=read_full_bvh(source)
    start_frame=(start-first)*10
    frames=20+b.WINDOWS*10
    source_frames=source_frames_at_15fps(raw,fps,start_frame,frames)
    channels=np.array(CANONICAL_SPINE_NECK_141_CHANNELS)
    variants=[]
    errors=None
    seed=b.SEEDS[0]
    entries=[('真实动作 GT',outputs,'target')]
    if previous_dir is not None:
        previous=json.loads((previous_dir/'report.json').read_text())
        old_outputs=np.load(previous_dir/f"seen_step{previous['updates']:04d}_outputs.npz",allow_pickle=False)
        np.testing.assert_array_equal(old_outputs['target'],outputs['target'])
        previous_label = '原学习率' if previous.get('branch')=='control' else f"{previous['updates']}步"
        entries.append((f"{previous_label} · 自身历史",old_outputs,f'rolling_{seed}'))
    current_label = '低学习率' if report.get('branch')=='low_lr' else f"{report['updates']}步"
    entries.extend([(f"{current_label} · 真实历史",outputs,f'teacher_{seed}'),
                    (f"{current_label} · 自身历史",outputs,f'rolling_{seed}')])
    for label,arrays,key in entries:
        windows=arrays[key][:,0]
        joined=np.concatenate([windows[0,:20],windows[:,20:30].reshape(-1,192)])
        aa=joined[:,:141]*np.maximum(bank['aa_std'],.01)+bank['aa_mean']
        rotations=Rotation.from_rotvec(aa.reshape(-1,3))
        degrees=rotations.as_euler('XYZ',degrees=True).reshape(frames,141)
        if key=='target':
            original=Rotation.from_euler('XYZ',source_frames[:,channels].reshape(-1,3),degrees=True)
            errors=np.rad2deg((original.inv()*rotations).magnitude())
            assert float(errors.max())<.001, f'GT source binding error {errors.max()}'
        # Same root/legs/reference skeleton for all variants; only modeled channels move.
        full=np.repeat(source_frames[:1],frames,axis=0)
        full[:,channels]=degrees
        variants.append((label,full))
    nodes=skeleton(hierarchy)
    points=[fk(nodes,values) for _,values in variants]
    # Common front three-quarter projection, with no temporal filtering.
    projected=[np.stack((p[:,:,0]+.25*p[:,:,2],p[:,:,1]),axis=-1) for p in points]
    allp=np.concatenate(projected,axis=0)
    minimum=allp.min(axis=(0,1));maximum=allp.max(axis=(0,1))
    edges=[(n['parent'],i) for i,n in enumerate(nodes) if n['parent']>=0]
    colors=['#e99b37','#8794a5','#478bc7','#c8659b'] if previous_dir is not None else ['#e99b37','#478bc7','#c8659b']
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
    fig,axes=plt.subplots(1,len(variants),figsize=(4*len(variants),6),facecolor='#f7f8fa')
    lines=[]
    for ax,(label,_),color in zip(axes,variants,colors):
        lc=LineCollection([],colors=color,linewidths=1.6);ax.add_collection(lc);lines.append(lc)
        ax.set_xlim(minimum[0]-12,maximum[0]+12);ax.set_ylim(minimum[1]-10,maximum[1]+12)
        ax.set_aspect('equal');ax.axis('off');ax.set_title(label,color=color,fontsize=16)
    title=fig.suptitle('',fontsize=14)
    fig.text(.5,.03,'已见训练片段 · 同一音频 · 无平滑/限速 · 根与下半身固定 · 骨架诊断，不评价面部观感',ha='center',fontsize=10)
    ffmpeg=shutil.which('ffmpeg');assert ffmpeg
    matplotlib.rcParams['animation.ffmpeg_path']=ffmpeg
    video=out/'seen_chain0_comparison_silent.mp4'
    writer=FFMpegWriter(fps=15,codec='libx264',extra_args=['-crf','19','-pix_fmt','yuv420p','-threads','2'])
    with writer.saving(fig,str(video),100):
        for frame in range(frames):
            for lc,p in zip(lines,projected):lc.set_segments([p[frame,[a,c]] for a,c in edges])
            title.set_text(f"v5能力测试 · {report['updates']}次更新 · {frame/15:.2f}秒")
            writer.grab_frame()
    plt.close(fig)
    audio_source=source.with_suffix('.wav')
    audio,rate=sf.read(audio_source,dtype='float32')
    assert rate==clip['source']['audio_sample_rate']
    assert len(audio)==clip['source']['audio_samples']
    offset=round(start_frame/15*rate);audio=audio[offset:offset+round(frames/15*rate)]
    sf.write(out/'seen_chain0_audio.wav',audio,rate)
    final=out/'seen_chain0_comparison.mp4'
    subprocess.run([ffmpeg,'-hide_banner','-loglevel','error','-n','-i',str(video),'-i',str(out/'seen_chain0_audio.wav'),
        '-c:v','copy','-c:a','aac','-shortest',str(final)],check=True)
    (out/'visual_metadata.json').write_text(json.dumps({'source':str(source),'audio_source':str(audio_source),'source_frame_15fps':start_frame,
        'frames':frames,'seed':seed,'chain':0,'gt_source_max_error_deg':float(errors.max()),
        'previous_directory':str(previous_dir) if previous_dir is not None else None,
        'limitations':'One preselected seen train chain/seed; fixed root and legs; no facial mesh; not a blind quality assessment.'},indent=2),encoding='utf-8')
    print(str(final))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output-dir',type=Path,default=b.OUT)
    parser.add_argument('--previous-dir',type=Path)
    parser.add_argument('--step',type=int)
    args=parser.parse_args()
    main(args.output_dir,args.previous_dir,args.step)
