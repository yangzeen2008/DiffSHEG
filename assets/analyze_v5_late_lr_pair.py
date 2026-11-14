"""CPU-only E095 verification/metrics and fixed-chain video; inherited metrics."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import run_v5_late_lr_pair as r
import run_v5_memorization_benchmark as b
import numpy as np
import torch
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = r.OUT
LABELS = ('e9', 'control', 'low_lr')
MODES = ('teacher', 'rolling')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rms(x):
    return float(np.sqrt(np.mean(np.square(x), dtype=np.float64)))


def ratio(a, c):
    return a/max(c, 1e-10)


def metrics(prediction, target, bank):
    # Input [chains,20,34,192]; keep chain boundaries out of differences.
    flat_p, flat_g = prediction.reshape(-1,34,192), target.reshape(-1,34,192)
    score = b.score(flat_p, flat_g, bank)
    score.pop('pass')  # The tiny-memorization gates are not production admission.
    p, g = b.rotations(prediction, bank), b.rotations(target, bank)
    pv, gv = b.velocity(p[:,:,20:30]), b.velocity(g[:,:,20:30])
    for names, indices in (('arm', b.ARMS), ('finger', b.FINGERS)):
        for label, n in (('speed',0), ('acceleration',1), ('jerk',2)):
            a, c = np.diff(pv,n=n,axis=2), np.diff(gv,n=n,axis=2)
            score[names+'_'+label] = rms(a[...,indices,:])
            score['gt_'+names+'_'+label] = rms(c[...,indices,:])
            score[names+'_'+label+'_ratio'] = ratio(rms(a[...,indices,:]),rms(c[...,indices,:]))
        # Only conditioned windows have a prefix boundary; first is unconditional.
        aj = np.diff(b.velocity(p[:,1:]),n=2,axis=2)
        cj = np.diff(b.velocity(g[:,1:]),n=2,axis=2)
        score['boundary_'+names+'_jerk'] = rms(aj[:,:,17:20,indices,:])
        score['gt_boundary_'+names+'_jerk'] = rms(cj[:,:,17:20,indices,:])
        score['boundary_'+names+'_jerk_ratio'] = ratio(score['boundary_'+names+'_jerk'],score['gt_boundary_'+names+'_jerk'])
    pp, gg = p[:,:,20:30].reshape(len(p),200,47,3,3), g[:,:,20:30].reshape(len(g),200,47,3,3)
    for name, indices in (('arm',b.ARMS), ('finger',b.FINGERS)):
        a, c = np.diff(b.velocity(pp),n=2,axis=1), np.diff(b.velocity(gg),n=2,axis=1)
        score['stitched_'+name+'_jerk_ratio'] = ratio(rms(a[...,indices,:]),rms(c[...,indices,:]))
    face_p = prediction[:,:,20:30,141:]*bank['face_std']+bank['face_mean']
    face_g = target[:,:,20:30,141:]*bank['face_std']+bank['face_mean']
    # ARKit51 order: jawForward through mouthUpperUpRight, indices22..48.
    mouth = list(range(22,49))
    score['mouth_jaw_rmse'] = rms((face_p-face_g)[...,mouth])
    score['jaw_open_rmse'] = rms((face_p-face_g)[...,24])
    score['face_outside_0_1_rate'] = float(np.mean((face_p<0)|(face_p>1)))
    for name, columns in (('face', list(range(51))), ('mouth_jaw',mouth)):
        for label,n in (('speed',1),('jerk',3)):
            a,c = np.diff(face_p,n=n,axis=2),np.diff(face_g,n=n,axis=2)
            score[name+'_'+label+'_ratio'] = ratio(rms(a[...,columns]),rms(c[...,columns]))
    return score


def analyze():
    torch.set_num_threads(2)
    protocol, report = read(OUT/'protocol.json'), read(OUT/'report.json')
    assert report['status'] == 'COMPLETE_PENDING_OFFLINE_METRICS'
    assert r.sources() == protocol['source_hashes']
    assert r.cache_bindings() == protocol['cache_bindings']
    assert report['elapsed_seconds'] <= protocol['max_total_seconds']
    assert report['peak_allocated_mib'] <= 8192
    assert r.digest(r.PARENT) == protocol['parent_sha256']
    orders = np.load(OUT/'epoch_orders.npy')
    assert r.digest(OUT/'epoch_orders.npy') == protocol['epoch_orders_sha256']
    for ei, order in enumerate(orders):
        assert np.array_equal(order,torch.randperm(38468,generator=torch.Generator().manual_seed(r.PERM_SEED+ei+10)).numpy())
    verification = {'status':'PASS','extra_updates_or_sampling':0,'cpu_only':True,
                    'checkpoint_model_and_adam_hashes':True,'branches':{}}
    for label, lr in r.BRANCHES.items():
        entry = report['endpoints'][label]
        assert entry['training_seconds'] <= r.TRAIN_SECONDS
        path = Path(entry['path'])
        assert r.digest(path) == entry['sha256']
        state = torch.load(str(path), map_location='cpu', mmap=True)
        assert r.nested_hash(state['encoder']) == entry['model_sha256']
        assert r.nested_hash(state['opt_encoder']) == entry['adam_sha256']
        assert {int(v['step']) for v in state['opt_encoder']['state'].values()} == {2265}
        assert {g['lr'] for g in state['opt_encoder']['param_groups']} == {lr}
        assert state['ep'] == 14 and state['total_it'] == 4515
        config = read(OUT/'config.json')
        allowed = {'name','save_root','model_dir','meta_dir','lr','reset_lr','resume','num_epochs','device','ckpt'}
        differences = {k for k in config if state['config'][k] != config[k]}
        assert differences <= allowed, differences
        del state
        logs = [json.loads(s) for s in (OUT/label/'training.jsonl').read_text().splitlines()]
        assert len(logs) == 1505
        steps = 1510
        for offset,row in enumerate(logs):
            ei,i = divmod(offset,301);epoch=ei+10
            assert (row['epoch'],row['microbatch']) == (epoch,i)
            count=min(128,38468-i*128)
            div,step=r.accumulation_batch_plan(i,38468,128,2,count)
            steps += int(step)
            assert (row['batch_count'],row['loss_divisor'],row['optimizer_step'],row['adam_step']) == (count,div,step,steps)
            assert row['rng_seed'] == r.TRAIN_SEED+epoch*1000+i
            assert all(np.isfinite(v) for v in row['losses'].values())
        assert steps == 2265
        restore = read(OUT/label/'restore.json')
        assert restore['model_sha256'] == protocol['parent_model_sha256']
        assert restore['adam_sha256_before_lr'] == protocol['parent_adam_sha256']
        assert restore['actual_lr'] == [lr] and restore['adam_steps'] == [1510]
        assert read(OUT/label/'first_update.json')['clipped_gradient_sha256'] == read(OUT/'smoke.json')['clipped_gradient_sha256']
        verification['branches'][label]={'verified_microbatches':len(logs),'additional_updates':755,
            'sample_visits':sum(x['batch_count'] for x in logs),'numerical_config_changes':['lr'],
            'training_seconds':entry['training_seconds']}
    assert r.digest(OUT/'evaluation_data.npz') == report['evaluation_data_sha256']
    bank = dict(np.load(OUT/'evaluation_data.npz', allow_pickle=False))
    for relative,expected in protocol['reference_hashes'].items():
        assert r.digest(r.REFERENCE/relative) == expected
    with np.load(r.REFERENCE/'evaluation_data.npz') as reference:
        for key in bank: np.testing.assert_array_equal(bank[key],reference[key])
    replay = read(OUT/'parent_replay.json')
    assert replay['status']=='PASS_EXACT' and replay['model_adam_unchanged'] and replay['seconds']<=180
    for mode in MODES:
        assert r.digest(OUT/('e9_'+mode+'.npy')) == protocol['reference_hashes']['control_'+mode+'.npy']
    target = bank['target']
    assert target.shape == (5,20,34,192)
    result = {'scope':'Known100 full-cache regression; one seed; no independent confirmation or production approval',
        'aggregation':'Global RMS over equal physical support; separate per-chain descriptive results. No significance or new admission gates.',
        'support':'20 committed10-frame windows per chain; first chain prefix excluded; boundary metrics exclude unconditional first window.',
        'models':{}, 'paired_low_lr_vs_control':{}}
    for label in LABELS:
        assert report['evaluation'][label]['seconds'] <= r.EVAL_SECONDS
        result['models'][label] = {}
        modes = {}
        for mode in MODES:
            file=OUT/(label+'_'+mode+'.npy')
            assert r.digest(file) == report['evaluation'][label]['outputs'][mode]
            pred=np.load(file);modes[mode]=pred
            assert pred.shape==target.shape and np.isfinite(pred).all()
            expected = target[:,1:,:20] if mode=='teacher' else pred[:,:-1,10:30]
            np.testing.assert_array_equal(pred[:,1:,:20],expected)
            result['models'][label][mode]={'global':metrics(pred,target,bank),
                'chains':[{'start':start,'metrics':metrics(pred[ci:ci+1],target[ci:ci+1],bank)}
                          for ci,start in enumerate(r.STARTS)]}
        np.testing.assert_array_equal(modes['teacher'][:,0],modes['rolling'][:,0])
    for mode in MODES:
        low=result['models']['low_lr'][mode]; control=result['models']['control'][mode]
        result['paired_low_lr_vs_control'][mode]={'global_percent_change':
            {k:100*(ratio(v,control['global'][k])-1) for k,v in low['global'].items() if not k.startswith('gt_')},
            'chains':[{'start':a['start'],'arm_jerk_change_percent':100*(ratio(a['metrics']['arm_jerk'],c['metrics']['arm_jerk'])-1),
                       'pose_error_change_percent':100*(ratio(a['metrics']['arm_pose_rms_deg'],c['metrics']['arm_pose_rms_deg'])-1),
                       'face_error_change_percent':100*(ratio(a['metrics']['face_rmse'],c['metrics']['face_rmse'])-1)}
                      for a,c in zip(low['chains'],control['chains'])]}
    verification.update(verified_output_windows=600,verified_chain_mode_cases=30,source_unchanged=True,
                        reserved_candidate_chains_not_in_indices=True,within_budgets=True,
                        new_endpoint_windows=400,reused_baseline_windows=200,parent_replay_windows=15,
                        parent_replay_exact=True)
    result['amplitude_context'] = {
        'definition':'Predeclared descriptive (J/V)/(Jgt/Vgt)=jerk_ratio/speed_ratio; not a quality gate or proof of pure amplitude scaling.',
        'models':{label:{mode:result['models'][label][mode]['global']['arm_jerk_ratio']/result['models'][label][mode]['global']['arm_speed_ratio'] for mode in MODES} for label in LABELS}}
    r.write('verification.json',verification)
    r.write('summary.json',result)
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10})
    fig,axs=plt.subplots(2,2,figsize=(12,8),facecolor='white')
    for ax,key,title in zip(axs.flat,
        ('arm_jerk_ratio','arm_pose_rms_deg','arm_excursion_ratio','face_rmse'),
        ('手臂段内 jerk / GT','手臂姿态 RMS（度）','窗口动作幅度 / GT','表情系数 RMSE')):
        x=np.arange(3)
        for j,(mode,name,color) in enumerate((('teacher','真实历史','#438ac4'),('rolling','自身历史','#bd668e'))):
            values=[result['models'][label][mode]['global'][key] for label in LABELS]
            ax.bar(x+(j-.5)*.34,values,.32,label=name,color=color)
            for xi,v in zip(x+(j-.5)*.34,values): ax.text(xi,v,f'{v:.3f}',ha='center',va='bottom',fontsize=9)
        if 'ratio' in key:ax.axhline(1,color='#777',ls='--',lw=1)
        ax.set_title(title);ax.set_xticks(x,['起点 E9','追加5轮\n维持 LR 2e-4','追加5轮\n延后降至 2e-5'])
        ax.margins(y=.22);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.16)
    axs[0,0].legend(frameon=False)
    fig.suptitle('从 E9 出发的降学习率对照：同一权重与完整 Adam 起点',fontsize=16)
    fig.text(.5,.015,'原100验证窗 · 五条链 · 继承同一随机流 · RK4/50 · 无平滑/限速 · 已知回归集，非独立泛化确认',ha='center',fontsize=10)
    fig.tight_layout(rect=[0,.045,1,.95]);fig.savefig(OUT/'full_cache_lr_comparison.png',dpi=160);plt.close(fig)
    print(json.dumps({'verification':verification,'global':{k:{m:result['models'][k][m]['global'] for m in MODES} for k in LABELS}},indent=2))


def video():
    import render_v5_memorization_review as v
    import soundfile as sf
    from matplotlib.collections import LineCollection
    from matplotlib.animation import FFMpegWriter
    from datasets.beat_bvh_layout import CANONICAL_SPINE_NECK_141_CHANNELS
    bank=dict(np.load(OUT/'evaluation_data.npz',allow_pickle=False))
    temporal=read(r.CACHE/'val/temporal_alignment_manifest.json')
    clip=temporal['clips'][0]
    source=r.ROOT/clip['source']['motion_path']
    hierarchy,raw,fps=v.read_full_bvh(source)
    # Preselected validation chain0 starts at index0. Only committed frames20..219.
    frames=200
    source_frames=v.source_frames_at_15fps(raw,fps,20,frames)
    channels=np.array(CANONICAL_SPINE_NECK_141_CHANNELS)
    entries=[('真实动作 GT',bank['target'][0])]+[(name,np.load(OUT/(label+'_rolling.npy'))[0])
        for label,name in [('e9','起点 E9'),('control','追加5轮 · 维持学习率'),('low_lr','追加5轮 · 延后降学习率')]]
    variants=[];maximum_error=None
    for label,windows in entries:
        joined=windows[:,20:30].reshape(frames,192)
        aa=joined[:,:141]*bank['aa_std']+bank['aa_mean']
        rotations=Rotation.from_rotvec(aa.reshape(-1,3))
        if label=='真实动作 GT':
            original=Rotation.from_euler('XYZ',source_frames[:,channels].reshape(-1,3),degrees=True)
            maximum_error=float(np.rad2deg((original.inv()*rotations).magnitude()).max())
            assert maximum_error<.001
        full=np.repeat(source_frames[:1],frames,axis=0)
        full[:,channels]=rotations.as_euler('XYZ',degrees=True).reshape(frames,141)
        variants.append((label,full))
    nodes=v.skeleton(hierarchy)
    points=[v.fk(nodes,values) for _,values in variants]
    projected=[np.stack((p[:,:,0]+.25*p[:,:,2],p[:,:,1]),axis=-1) for p in points]
    allp=np.concatenate(projected);minimum=allp.min(axis=(0,1));maximum=allp.max(axis=(0,1))
    edges=[(n['parent'],i) for i,n in enumerate(nodes) if n['parent']>=0]
    colors=['#d99030','#89939e','#438ac4','#bd668e']
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
    fig,axes=plt.subplots(1,4,figsize=(16,6),facecolor='#f7f8fa')
    lines=[]
    for ax,(label,_),color in zip(axes,variants,colors):
        lc=LineCollection([],colors=color,linewidths=1.6);ax.add_collection(lc);lines.append(lc)
        ax.set_xlim(minimum[0]-12,maximum[0]+12);ax.set_ylim(minimum[1]-10,maximum[1]+12)
        ax.set_aspect('equal');ax.axis('off');ax.set_title(label,color=color,fontsize=15)
    title=fig.suptitle('',fontsize=14)
    fig.text(.5,.03,'原验证链0 · 三模型均为自身历史 · 仅提交区 · 无平滑/限速 · 根与下半身固定 · 不评价面部观感',ha='center',fontsize=10)
    ffmpeg=shutil.which('ffmpeg');assert ffmpeg
    matplotlib.rcParams['animation.ffmpeg_path']=ffmpeg
    silent=OUT/'val_chain0_silent.mp4'
    assert not silent.exists()
    writer=FFMpegWriter(fps=15,codec='libx264',extra_args=['-crf','19','-pix_fmt','yuv420p','-threads','2'])
    with writer.saving(fig,str(silent),100):
        for frame in range(frames):
            for lc,p in zip(lines,projected):lc.set_segments([p[frame,[a,c]] for a,c in edges])
            title.set_text(f'E9之后降LR配对 · 同一音频 · {frame/15:.2f}秒')
            writer.grab_frame()
            if frame in (0,75,150):fig.savefig(OUT/f'video_frame_{frame:03}.png',dpi=100)
    plt.close(fig)
    audio,rate=sf.read(source.with_suffix('.wav'),dtype='float32')
    assert rate==clip['source']['audio_sample_rate'] and len(audio)==clip['source']['audio_samples']
    start=round(20/15*rate);audio=audio[start:start+round(frames/15*rate)]
    wav=OUT/'val_chain0_audio.wav';sf.write(wav,audio,rate)
    final=OUT/'val_chain0_comparison.mp4'
    subprocess.run([ffmpeg,'-hide_banner','-loglevel','error','-n','-i',str(silent),'-i',str(wav),
        '-c:v','copy','-c:a','aac','-shortest',str(final)],check=True)
    subprocess.run([ffmpeg,'-hide_banner','-loglevel','error','-i',str(final),'-f','null','-'],check=True)
    r.write('visual_metadata.json',{'source':str(source),'frames':frames,'start_frame_15fps':20,
        'chain_start':0,'gt_source_max_rotation_error_deg':maximum_error,'full_decode':'PASS',
        'limits':'Fixed preselected known validation chain0; labeled diagnostic, no face mesh, fixed root/legs; not blind perceptual evidence.'})
    print(str(final))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('analyze','video'))
    (analyze if parser.parse_args().action=='analyze' else video)()
