# -*- coding: utf-8 -*-
"""Publish the existing-output material index, exact audit, and one next CPU task."""
from pathlib import Path
import hashlib,json,psutil
ROOT=Path(__file__).resolve().parents[1]
NS='logs/c010_E9_six_source_material_delivery_20261021';OUT=ROOT/NS
RECORD='paper-workbench/records/2026-10-21-c010-E9-six-source-material-index.md'

def read(p):return json.loads((ROOT/p).read_text('utf8'))
def bind(p):
    f=ROOT/p;h=hashlib.sha256()
    with f.open('rb') as stream:
        for b in iter(lambda:stream.read(1<<20),b''):h.update(b)
    return dict(path=p,bytes=f.stat().st_size,sha256=h.hexdigest())
def save(n,d):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)
def gone(p):
    try:return psutil.Process(p['pid']).create_time()!=p['birth']
    except psutil.NoSuchProcess:return True

def main():
    m=read(NS+'/six_source_manifest_and_readback_v1.json');v=read(NS+'/agent_visual_review_v1.json')
    assert m['status']=='PASS_SIX_SOURCE_TWELVE_TRIAL_MEDIA_AND_COMPONENT_AUDIT'
    assert (m['source_clips'],m['speakers'],m['anchor_trials'],m['compositions'],m['same_layout_FFV1_PCM_masters'])==(6,4,12,24,12)
    assert v['both_new_decoded_frame30_inspected'] and not v['human_readability_or_coordination_accepted']
    for b in m['input_bindings']+v['reviewed_bindings']:assert bind(b['path'])==b,b['path']
    assert all(gone(p) for p in m['processes'])
    prior_visual=[]
    roots=['logs/c010_E9_Wayne22_pair_preview_20261021','logs/c010_E9_Wayne22_E2_pair_preview_20261021']
    roots += ['logs/c010_E9_'+s['name']+'_two_anchor_20261021' for s in m['sources'][1:]]
    for n in roots:
        p=n+'/agent_visual_review_v1.json';a=read(p)
        images=a.get('inspected_bindings',a.get('reviewed_image_bindings',[]));assert images
        for b in images:assert bind(b['path'])==b
        prior_visual.append(bind(p))
    next_plan=dict(status='PREPARED_CPU_SIGNAL_AUDIT_NOT_EXECUTED',manifest_binding=bind(NS+'/six_source_manifest_and_readback_v1.json'),
        purpose='Measure same-gesture expression contrasts and MP4 contrast residuals across all six fixed clips; report pose/occlusion confounding without human readability or coordination acceptance.',
        reference_script_binding=bind('assets/audit_c010_E9_Wayne22_image_signal_v1.py'),
        frames=list(range(1,61)),sources=6,speakers=4,trials=12,drop_or_rank_sources=False,
        regions={'body_full':['body',[0,0,480,600]],'face_view_full':['face',[0,0,480,480]],'near_face_fixed':['face',[112,80,368,336]]},
        contrasts=['E1 minus E2 at each same gesture seed','G1 minus G2 at each same expression seed','decoded MP4 contrast minus source-PNG contrast'],
        summaries='Per clip and per speaker first; frames, seeds and raters do not add independent sources. Pixel head/gesture contrasts include pose and occlusion.',
        hardware='CPU only; stream decode existing MP4s, two ffmpeg threads; no master re-encoding or model/render calls',
        CPU_seconds=480,RSS_limit_bytes=int(1.5*2**30),STOP_file='STOP.json',
        human_acceptance_threshold=None,human_readability_pass_claim=False,new_render_calls=0,new_model_calls=0,new_updates=0,ratings=0)
    rows=[]
    for s in m['sources']:
        ts=[t for t in m['trials'] if t['source_index']==s['source_index']];assert len(ts)==2
        views=' / '.join(f"[E{t['anchor']}·原配{t['original_side']}](../../{t['view']['path']})" for t in ts)
        masters=' / '.join(f"[E{t['anchor']}](../../{t['master']['path']})" for t in ts)
        q=s['quality_notes'];speaker=('Wayne','Scott','Solomon','Lawrence')[s['speaker']]
        rows.append(f"| {s['source_index']+1} | {s['name']} | {speaker} | {views} | {masters} | {q['amplitude_GT_ratio']:.3f} | {q['hand_acceleration_GT_ratios']['LeftHand']:.2f} / {q['hand_acceleration_GT_ratios']['RightHand']:.2f} |")
    text='''# C-010：六源配对诊断材料总清单

**六个固定片段、四位说话人的12题原配／交换对照及12份同规格无损母版已齐备。以下是统一入口；本轮仅复用已有PNG补首源母版和CPU读回，没有新增人物渲染、模型调用、GPU或训练。**

播放副本为原速有声MP4，便于查看；FFV1/PCM母版用于逐像素和原音频核验。E1/E2是表情锚点，每题左右表情相同，动作分别来自两种子；“原配A/B”直接标明对应位置，因此这里仍是开发诊断版，不是参与者盲评版。

| 顺序 | 固定片段 | 说话人 | 两题原速MP4 | 配对无损母版 | 幅度 / GT | 左 / 右手加速度 / GT |
| --- | --- | --- | --- | --- | ---: | ---: |
'''+ '\n'.join(rows)+f'''

表中数值来自此前已冻结的同段原骨架诊断，未用新渲染重新估计。Scott101与Solomon57的低幅度、Lawrence108的高幅度以及全六源的残余抖动均保留，没有筛掉片段、平滑、改速或调整幅度。

## 完成了什么

统一材料为身体480×600与脸部480×480原生图组成的1920×800画面，每题60帧、15fps、原速4秒，第100–159帧。六源共2880张原始PNG、720个配对母版帧；所有源共用场景、相机、显示映射、灯光和渲染种子。根腿固定、灰色诊断人物、低采样、表情限幅以及手部／头部姿态的显示限制保留。

每源四个E/G组合各出现一次；原配与交换使用的原表情、显示表情和身体旋转组件及次数完全相同。12题原配位置A侧6题、B侧6题。六源跨锚点同侧头部和双手轨迹共36项最大读回误差均为0。像素边际不要求相同，手势组件包含头、躯干、手臂、手和手指，头姿与遮挡会改变脸部像素。

本轮补齐Wayne22两份身体＋脸部配对FFV1/bgr0、PCM_s16le母版。120个整帧本轮逐帧解码，RGB与拼版输入完全相同，原128000字节PCM也相同；第1/30/60帧与旧视频保存的拼版图逐像素一致。此前的两份“固定同一手势、仅更换表情”的脸部无损对照是另一用途，继续保留。

其余600个母版帧已在各源先前完整解码核验，本轮重算媒体SHA、全部原图SHA并复核相应逐帧RGB/PCM凭证；没有把本轮工作称为重新解码了全部720个母版帧。六源12份MP4音轨本轮均重新解码，每源的两份解码AAC逐字节相同；AAC含填充64512点，原PCM为64000点，两者不称无损等同。六个原PCM裁片均与原始WAV指定区间逐字节相同。

两幅新母版解码第30帧本轮已查看：身体、头部、标签和原配侧可核对。先前七份视觉记录及其中图像SHA也已复核，沿用已有全帧表检查；本轮没有宣称重新人工查看了全部六源2880张图或完整动态观看、听感、口型同步验收。

## 这与主线的关系

材料使C-010“保持组件边际不变，只改变表情与动作的配对关系”成为可实际比较、可复核的对照。**材料齐备不代表协调收益已经成立。** 当前仍没有可读性、自然度或协调偏好评分，也没有新的训练效果结论；旧E9未验收和E580/E583的PILOT_NOT_PROMISING保持。

样本是6个固定开发片段、4位说话人。Scott与Lawrence各有两个片段，后续须按片段／说话人层级处理；60帧、两种子、12题和24组合都不能当成新增独立说话人或独立实验样本。

当前剩余的实质问题是：相同动作下的表情差异是否足够明显，头姿／遮挡变化是否混淆比较，MP4压缩是否改变了细微表情信号。下一项仅做CPU固定区域图像响应与编码残差复核：沿用Wayne22已使用的三个固定区域和全部60帧，覆盖全部六源，不挑片段、不追踪裁剪，不以像素指标代替人类可读性或协调性结论。

## 核验入口

- [六源12题媒体及组件总清单／完整读回](../../{NS}/six_source_manifest_and_readback_v1.json)
- [本轮CPU执行计划](../../{NS}/execution_plan_v1.json)
- [新母版视觉检查与先前记录边界](../../{NS}/agent_visual_review_v1.json)
- [下一项固定区域CPU复核计划：尚未执行](../../{NS}/next_CPU_signal_audit_plan_v1.json)

本轮两份母版编码约12.6秒，总审计{m['elapsed_seconds']:.2f}秒；3056个输入／媒体绑定复核通过，所有相关渲染、编码及解码进程身份均已确认退出。论文正文、实验正文和原48题预试协议SHA保持。
'''
    old='- 当前唯一下一项为CPU六源材料总清单及首源配对母版补齐：仅复用既有PNG制作Wayne22两份同规格原配／交换FFV1/PCM母版，审计六源12题24组合、原配/交换组件次数、A/B平衡及片段/说话人层级；不新增人物渲染、模型生成、GPU、训练、招募或评分。'
    assert (ROOT/'paper-workbench/tasks.md').read_text('utf8').count(old)==1
    save('next_CPU_signal_audit_plan_v1.json',next_plan)
    with (ROOT/RECORD).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    notice='> **2026-10-21 C-010六源材料CPU收尾完成**：12题/24组合、12份同规格配对母版齐备；2880张PNG、原始音频及组件次数复核，原配A/B各6，6片段/4说话人。未判协调收益；下一只CPU表情信号及编码残差复核。见[六源视频总入口]({link})。'
    new='- [x] `P1` 六源材料总清单及Wayne22配对母版补齐：12题24组合/12母版、2880原PNG及原PCM核验，原配A/B各6，6片段/4说话人，进程退出；无新增渲染或评分。[统一视频与证据](records/2026-10-21-c010-E9-six-source-material-index.md)。\n- 当前唯一下一项为CPU六源固定区域表情信号及MP4编码残差复核：沿用已固定身体/脸部/近脸区域和全部60帧，比较同动作表情差异及同表情动作差异，按片段/说话人汇总并保留头姿/遮挡混淆；不新增渲染、模型生成、GPU、训练、招募或评分，不以像素数值判人类可读性。'
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        p=ROOT/name;data=p.read_bytes();nl=b'\r\n' if b'\r\n' in data else b'\n'
        line=notice.format(link=('../' if name.startswith('paper-workbench/') else '')+RECORD).encode()+nl+nl
        if name=='PROGRESS.md':data=line+data
        else:
            cut=data.index(nl)+len(nl);data=data[:cut]+nl+line+data[cut:]
        if name=='paper-workbench/tasks.md':data=data.replace(old.encode(),new.replace('\n',nl.decode()).encode(),1)
        p.write_bytes(data)
    for b in m['protected_bindings']:assert bind(b['path'])==b
    save('current_handoff_and_result_v1.json',dict(status='SIX_SOURCE_PAIRED_MEDIA_AND_SAME_LAYOUT_MASTERS_COMPLETE',
        record_binding=bind(RECORD),manifest_binding=bind(NS+'/six_source_manifest_and_readback_v1.json'),visual_binding=bind(NS+'/agent_visual_review_v1.json'),
        publisher_binding=bind('assets/publish_c010_E9_six_source_materials_v1.py'),next_plan_binding=bind(NS+'/next_CPU_signal_audit_plan_v1.json'),
        prior_visual_bindings=prior_visual,protected_bindings=m['protected_bindings'],sources=6,speakers=4,trials=12,compositions=24,MP4_files=12,FFV1_PCM_masters=12,
        source_PNGs=2880,master_frames=720,Wayne22_pairing_masters_pending=False,owned_processes_gone=True,new_render_calls=0,new_model_calls=0,new_updates=0,ratings=0,
        human_study_ready=False,quality_accepted=False,next_task='CPU-only six-source same-gesture expression signal and MP4 contrast-residual audit in fixed ROIs and all60 frames; no render, model calls, training or ratings.'))
    print('PUBLISHED SIX_SOURCE_PAIRED_MEDIA_AND_SAME_LAYOUT_MASTERS_COMPLETE')

if __name__=='__main__':main()
