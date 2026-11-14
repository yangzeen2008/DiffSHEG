# -*- coding: utf-8 -*-
"""Reconcile eight source audio segments into the frozen48 trial assignments."""
from pathlib import Path
import hashlib,json,wave
import psutil
ROOT=Path(__file__).resolve().parents[1];NS='logs/c010_remaining_sources_audio_20261021';OUT=ROOT/NS
OLD='logs/c010_existing_pairing_readiness_retry1_20261021';FIRST='logs/c010_fixed_pair_audio_alignment_20261021'
SELF='assets/publish_c010_remaining_sources_audio_v1.py';RECORD='paper-workbench/records/2026-10-21-c010-eight-source-audio-correspondence.md'
def read(p):return json.loads((ROOT/p).read_text('utf8'))
def bind(p):
    path=ROOT/p;h=hashlib.sha256()
    with path.open('rb') as f:
        for c in iter(lambda:f.read(1<<20),b''):h.update(c)
    return dict(path=p,bytes=path.stat().st_size,sha256=h.hexdigest())
def check(b):assert bind(b['path'])==b,b['path']
def save(name,obj):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
    return bind(NS+'/'+name)
def main():
    plan=read(NS+'/alignment_plan_v1.json');result=read(NS+'/alignment_result_v1.json');process=read(NS+'/CPU_process_exit_v1.json')
    assert result['status']=='PASS_SEVEN_FIXED_SOURCE_CORRESPONDENCES' and result['sources_passed']==7 and result['sources_failed']==0
    assert process['returncode']==0 and process['process_exited_and_reaped']
    try:assert abs(psutil.Process(process['pid']).create_time()-process['birth'])>.01
    except psutil.NoSuchProcess:pass
    for b in plan['input_bindings']:check(b)
    first=read(FIRST+'/alignment_result_v1.json');first_plan=read(FIRST+'/alignment_plan_v1.json')
    assert first['status']=='PASS_EXACT_CACHE_BVH_WAV_CORRESPONDENCE' and first['motion_audio_source_correspondence_verified']
    for b in first_plan['input_bindings']:check(b)
    public=read(OLD+'/trial_metadata_v1.json');key=read(OLD+'/private_component_provenance_and_answer_key_v1.json');answers={a['trial_id']:a for a in key['answer_key']}
    assert len(public['trials'])==len(answers)==48
    by_source={0:dict(source_index=0,clip=first['clip'],PCM_binding=first['segment_binding'],alignment_binding=bind(FIRST+'/alignment_result_v1.json'),wav_binding=first_plan['wav_binding'],
        pose_max_error_degrees=first['pose_max_error_degrees'],record_indices=first['record_indices'],wav_start_sample=first['wav_start_sample'],wav_end_sample_exclusive=first['wav_end_sample_exclusive'])}
    for r in result['results']:
        s=r['source_index'];source=next(a for a in plan['sources'] if a['source_index']==s)
        by_source[s]=dict(source_index=s,clip=r['clip'],PCM_binding=r['PCM_binding'],alignment_binding=bind(NS+f'/source_{s:02}_alignment_v1.json'),wav_binding=source['wav_binding'],
            pose_max_error_degrees=r['pose_max_error_degrees'],record_indices=r['record_indices'],wav_start_sample=r['wav_start_sample'],wav_end_sample_exclusive=r['wav_end_sample_exclusive'])
    assert sorted(by_source)==list(range(8))
    for s,r in by_source.items():
        check(r['PCM_binding']);check(r['wav_binding']);assert r['wav_start_sample']==106666 and r['wav_end_sample_exclusive']==170666
        with wave.open(str(ROOT/r['wav_binding']['path']),'rb') as f:f.setpos(106666);raw=f.readframes(64000)
        with wave.open(str(ROOT/r['PCM_binding']['path']),'rb') as f:
            assert (f.getnchannels(),f.getsampwidth(),f.getframerate(),f.getnframes())==(1,2,16000,64000)
            assert f.readframes(64000)==raw and len(raw)==128000
        r['PCM_payload_sha256']=hashlib.sha256(raw).hexdigest()
    group_map={};rows=[]
    for trial in public['trials']:
        a=answers[trial['trial_id']];s=a['source_index'];group=trial['source_group'];assert a['clip']==by_source[s]['clip']
        if group in group_map:assert group_map[group]==s
        group_map[group]=s
        rows.append(dict(trial_id=trial['trial_id'],source_group=group,audio_component='a_'+hashlib.sha256(group.encode()).hexdigest()[:20],
            PCM_binding=by_source[s]['PCM_binding'],frames=60,fps=15,PCM_samples=64000,PCM_sample_rate=16000,duration_seconds=4,
            audio_shared_across_left_right=True,original_alternatives=trial['alternatives'],audio_muxed=False,rendered=False))
    assert len(group_map)==8 and len(set(group_map.values()))==8
    for group in group_map:assert sum(r['source_group']==group for r in rows)==6
    assert [r['trial_id'] for r in rows]==[r['trial_id'] for r in public['trials']]
    assert sum(a['matched_side']=='left' for a in answers.values())==24
    audio_manifest=save('all_eight_source_audio_manifest_v1.json',dict(status='EIGHT_SOURCE_PCM_CORRESPONDENCE_VERIFIED',sources=[by_source[s] for s in range(8)],
        source_groups=group_map,statistical_sources=8,speakers=4,training_initializations=1,new_PCM_exports=7,reused_PCM_exports=1,total_unique_PCM_seconds=32,
        all_PCM_payloads_exact_original=True,no_offset_search=True,no_resampling=True,no_loudness_normalization=True,source_correspondence_only=True,perceptual_lip_sync_verified=False))
    trial_binding=save('trial_audio_bindings_v1.json',dict(status='EXISTING_TRIAL_AUDIO_BINDINGS_NOT_MUXED_MEDIA',trial_count=48,trials=rows,
        original_trial_metadata_binding=bind(OLD+'/trial_metadata_v1.json'),original_order_and_alternatives_preserved=True,
        no_matched_side_or_method_label_added=True,not_secure_blinding=True,audio_muxed=False,human_study_ready=False))
    max_error=max(r['pose_max_error_degrees'] for r in by_source.values())
    table='\n'.join(f"| {s} | {r['clip']} | {r['pose_max_error_degrees']:.9g} |" for s,r in sorted(by_source.items()))
    next_task='One end-to-end shared-layout trial from the first frozen trial row t_0586655e84135c411edc, source0/zero/E1: actual60-frame body+face views of both alternatives (240 CPU images), preserve original left/right allocation, mux verified source0 PCM and decode/check. Bind the three external textures before rendering. No48-trial batch, new model outputs,training or ratings.'
    text=f'''# C-010：八源音频真实对应补齐与48对清单接入

**新增七源全部通过，加上此前首源，现在八个开发源片均完成缓存/BVH/WAV真实对应；七份新4秒PCM已导出并逐字节回读，48对原顺序和左右分配保持。未新增模型输出、渲染、训练或评分。**

## 实际核验

本轮只读剩余七源的28条已暴露开发缓存记录。每条先核对原E580导出回执中的pickle长度和SHA，再反序列化；未取训练记录或holdout。9GB级LMDB只读、无预读，前后文件身份一致，环境已关闭，不声称给整个数据库做了SHA核验。

七源每个四窗口的36266个波形采样均与原16kHz单声道PCM WAV按预定位置逐样本完全一致；缓存Mel与原generation bank完全相同，34帧AA/face与原scoring bank完全相同。四窗精确重建各64帧参考链，共448帧；47关节反归一化轴角与120fps原BVH第800、808……1304行的固定canonical141通道数值对应通过。

| 源序号 | 源片 | 参考姿态最大差（度） |
|---|---|---:|
{table}

八源整体最大差{max_error:.9g}度，远低于事先固定的0.001度数值身份容差；这不是生成质量阈值。GT只用于来源/时间对应，未替换已有动作或表情，未重提Mel/HuBERT或运行神经模型。

## 固定时刻与PCM

七源均沿原缓存编号预先确定15fps第100帧起点，没有搜索最佳偏移。已提交输出的窗口0前30帧加窗口1/2/3的20:30段，严格覆盖第100:160帧，60帧/4秒。声音均截原WAV第106666:170666采样，64000点/128000字节PCM；floor误差约−41.67微秒，小于一个采样，没有重采样、拉伸、音量归一化、降噪或人为时间平移。

每份WAV均再次从原文件定点读取并逐字节复核。共八份唯一音频32秒，七份本轮新增、首源四秒复用；总WAV大小{sum(r['PCM_binding']['bytes'] for r in by_source.values()):,}字节。[八源PCM与证据索引](../../{NS}/all_eight_source_audio_manifest_v1.json)。

## 接回原48对

[48对音频绑定](../../{NS}/trial_audio_bindings_v1.json)沿用原匿名试次ID、顺序、source_group和两边组件引用；每源同一音频供六试次/左右两备选共享，原配对左/右仍24/24。这里只把音频证据接入清单，没有新增或覆盖原试次元数据，没有把音频绑定标成已经mux的视频，也不是可公开的安全盲评发布包。

统计单位仍是八源、四说话人、一个训练初态；48试次不是48独立源。缓存和WAV同时间不等于生成口型同步、动作语义适配、人的可辨率或原配对更协调。本轮没有此类主张，原E580/E583负结果保持。

实际CPU进程{process['elapsed_seconds']:.3f}秒；采样到的进程峰值RSS{process['peak_RSS_bytes']/2**20:.1f}MiB，worker内部观测峰值{result['CPU_peak_RSS_bytes']/2**20:.1f}MiB（观测点不同），进程和数据库已关闭。论文正文未改。

## 下一项

取原48对清单第一行`t_0586655e84135c411edc`做一个完整端到端试次：首源zero方法/E1锚点，保持原左右分配，60帧×两备选×身体/脸部，共240张CPU图，接入已核验源音频并完整解码/复核。沿用共同镜头与统一相对灯光，启动前补绑定三张外部TGA。选择由旧清单首行决定，不按结果挑选；不启动48对整批、新模型调用、训练或人评。
'''
    with (ROOT/RECORD).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    handoff=save('current_handoff_and_result_v1.json',dict(status='EIGHT_SOURCE_AUDIO_CORRESPONDENCE_AND48_TRIAL_BINDINGS_COMPLETE',
        new_sources_verified=7,total_sources_verified=8,new_selected_records=28,new_reference_frames=448,new_PCM_exports=7,
        maximum_pose_identity_error_degrees=max_error,all_PCM_byte_exact=True,original_trial_order_and_alternatives_preserved=True,
        matched_side_counts=dict(left=24,right=24),plan_binding=bind(NS+'/alignment_plan_v1.json'),result_binding=bind(NS+'/alignment_result_v1.json'),
        process_binding=bind(NS+'/CPU_process_exit_v1.json'),all_source_audio_manifest_binding=audio_manifest,trial_audio_binding=trial_binding,record_binding=bind(RECORD),
        new_model_calls=0,new_updates=0,render_calls=0,ratings=0,full_batch_started=False,human_study_ready=False,perceptual_lip_sync_verified=False,
        coherence_assessed=False,training_ready=False,manuscript_edited=False,remaining_audio_alignment_sources=0,next_task=next_task))
    notice='> **2026-10-21 C-010八源音频对应补齐**：新增七源28记录/448参考帧全部通过缓存/BVH/WAV固定时刻复核，七份4秒PCM逐字节保持；八源现已齐，48对顺序及左右24/24保持。下一仅旧清单首行的完整共同布局有声试次，不扩整批/训练/人评。见[证据与音频索引]({link})。'
    old='- 当前唯一下一项为CPU核验其余七个已暴露源片的缓存波形/Mel/姿态与原WAV/BVH在预定第100帧起点的真实对应，导出七份4秒PCM；不搜索对齐偏移，不渲染、调用模型、训练、读取holdout或评分。'
    new='- [x] `P1` 七源28记录/448参考帧实际对应全部通过，七份4秒PCM逐字节回读，八源齐并接回48对原顺序/左右分配。[证据与索引](records/2026-10-21-c010-eight-source-audio-correspondence.md)。\n- 当前唯一下一项为原48对清单首行的完整共同布局有声试次：zero首源E1、原左右分配、60帧/两备选/两视图共240张CPU图，预先绑定外部贴图并完整编码解码复核；不扩48对整批、新模型输出、训练或人评。'
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;raw=path.read_bytes();nl=b'\r\n' if b'\r\n' in raw else b'\n';line=notice.format(link=('../' if name.startswith('paper-workbench/') else '')+RECORD).encode()+nl+nl
        if name=='PROGRESS.md':raw=line+raw
        else:
            cut=raw.index(nl)+len(nl);raw=raw[:cut]+nl+line+raw[cut:]
        if name=='paper-workbench/tasks.md':
            assert raw.count(old.encode())==1;raw=raw.replace(old.encode(),new.replace('\n',nl.decode()).encode(),1)
        path.write_bytes(raw)
    for b in plan['input_bindings']:check(b)
    for r in by_source.values():check(r['PCM_binding']);check(r['wav_binding'])
    save('publication_v1.json',dict(source_binding=bind(SELF),handoff_binding=handoff,record_binding=bind(RECORD),all_inputs_unchanged=True))
    print(json.dumps(dict(status='EIGHT_SOURCE_AUDIO_AND48_TRIAL_BINDINGS_COMPLETE',sources=8,max_error_degrees=max_error,new_PCM_exports=7)))
if __name__=='__main__':main()
