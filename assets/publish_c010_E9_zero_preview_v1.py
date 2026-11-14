# -*- coding: utf-8 -*-
"""Deliver one inspected diagnostic video; retain the failed first attempt."""
from pathlib import Path
import hashlib,json,math
import numpy as np

ROOT=Path(__file__).resolve().parents[1];NS='logs/c010_E9_zero_same_source_preview_retry1_20261021';OUT=ROOT/NS
RECORD='paper-workbench/records/2026-10-21-c010-E9-zero-character-preview.md'


def read(p):return json.loads((ROOT/p).read_text('utf8'))


def bind(p):
    f=ROOT/p;h=hashlib.sha256()
    with f.open('rb') as stream:
        for b in iter(lambda:stream.read(1<<20),b''):h.update(b)
    return dict(path=p,bytes=f.stat().st_size,sha256=h.hexdigest())


def check(b):assert bind(b['path'])==b,b['path']


def save(n,obj):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    plan=read(NS+'/render_plan_v1.json');r=read(NS+'/render_receipt_v1.json');process=read(NS+'/CPU_process_exit_v1.json');encoded=read(NS+'/encoding_and_decode_receipt_v1.json');visual=read(NS+'/agent_visual_review_v1.json')
    assert r['rendered_images']==240 and process['returncode']==0 and process['process_exited_and_reaped']
    assert visual['all240_images_represented_in_inspected_sheets'] and visual['decoded_frame30_inspected'] and not visual['human_naturalness_accepted']
    for b in plan['input_bindings']+[plan['payload_binding']]+encoded['source_frame_bindings']+[encoded['video_binding']]:check(b)
    obs=r['head_hand_observations'];display=[]
    for side in ('left','right'):
        rows=sorted((x for x in obs if x['side']==side),key=lambda x:x['frame']);assert [x['frame'] for x in rows]==list(range(1,61))
        for bone in ('Bip01 Head','Bip01 L Hand','Bip01 R Hand'):
            pts=np.array([x['head_and_hands'][bone] for x in rows]);steps=np.linalg.norm(np.diff(pts,axis=0),axis=1)
            display.append(dict(side=side,bone=bone,median_frame_step_m=float(np.median(steps)),max_frame_step_m=float(steps.max())))
    save('rendered_rig_motion_readback_v1.json',dict(status='ACTUAL_RENDERED_RIG_DESCRIPTORS',rows=display,quality_threshold=False))
    text=f'''# C-010：同段旧E9与当前zero人物诊断预览

**已交付一段真实人物并排有声视频：左侧当前240步zero，右侧已有E9参照；Lawrence108相同100–159物理帧、60帧/15fps/4秒。只复用已有模型输出，CPU渲染240张图，无新生成或训练。**

## 查看

- [4秒人物并排视频](../../{NS}/E9_vs_zero_same_source_4s_v1.mp4)
- [实际解码第30帧](../../{NS}/decoded_video_frame30_v1.png)
- 全帧图表：[1–15](../../{NS}/all_frames_review_sheet_1_v1.png)、[16–30](../../{NS}/all_frames_review_sheet_2_v1.png)、[31–45](../../{NS}/all_frames_review_sheet_3_v1.png)、[46–60](../../{NS}/all_frames_review_sheet_4_v1.png)
- [同段原始骨架的数字对照](2026-10-21-c010-existing-E9-motion-comparison.md)

两侧固定取原种子列表第一项144123，各自的脸部和手势均来自自己的输出；E9与当前批宽分别2/8，相同名义种子不等于相同噪声张量。本片明确标明来源，是基础动作诊断，不作为配对协调性盲评、公式收益或训练步数因果证明。

## 显示与媒体核验

渲染前真实评估120姿态、240个身体/脸部投影；共同镜头下最小NDC边距为{r['minimum_NDC_margin']:.6f}，没有追踪或逐侧缩放。原型/材质、三盏相对灯光、AgX、身体480×600/脸部480×480保持；四采样/八采样、Cycles CPU四线程。外部三张TGA在启动前固定SHA并结束复核。

43映射目标骨骼接入原47建模关节的全局旋转，腿与根固定。头部没有封顶、缩放、平滑或稳定，帧序和速度保持。原脸部51系数仍按既有显示约定裁剪0–1，eyeWide乘0.25/封顶0.20；这只是既有显示映射，不是原系数无变换的人评。

实际映射角误差最大{r['max_mapped_angle_error_radians']:.9g}弧度，脸部值误差最大{r['max_face_value_error']:.9g}。全部240图均用于编码前无缩放的拼版，逐块像素回读一致；最终H.264有损，不声称解码后逐像素相同。视频/音轨均0起点/4秒，60帧/15fps，完整音视频解码通过。

使用本段已核验64000采样、16kHz单声道PCM作为声音输入；本次编码AAC，原PCM不变，AAC有损且原生解码含编码尾填充，不能声称AAC解码与PCM逐字节一致。实际解码采样数为{encoded['AAC_decoded_samples']}。[编码与媒体证据](../../{NS}/encoding_and_decode_receipt_v1.json)。

四份全帧表及完整分辨率的实际解码第30帧已经查看；这里只接受素材完整、共同取景和显示接线。没有人的自然度评分或协调性结果。此前单源数字已经显示旧E9较当前短训连续，但相对GT仍有额外抖动；本片保留这些问题，没有通过后处理掩盖。

## 执行与资源

修正版渲染进程{process['elapsed_seconds']:.2f}秒，峰值RSS{process['peak_RSS_bytes']/2**20:.1f}MiB，已退出并回收；编码进程亦已退出。未开启GPU服务器或调用生成模型，模型更新/人评均0，原输入结束SHA保持。

首版在进度日志的elapsed_seconds字段重名处停止，控制器finally关闭并回收子进程；旧5完整帧与部分第6帧保留。[失败记录](../../logs/c010_E9_zero_same_source_preview_20261021/failed_attempt_v1.json)。第二版只修进度键与原子进度文件写入，使用独立目录从同一固定输入完整重做，未拼接失败尝试的帧或更改姿态/显示方案。

## 下一项

只做CPU既有E9六个公开源的固定前60帧复核：保留两个种子及全部源，沿用同尺度连续性、幅度与同段GT检查，判断这种基础质量差距是否超出本次单例；不挑好看的片段、不新增模型输出、训练、GPU、人物整批渲染或人评。E9不是新算法结果，E580/E583的负结论和默认推理保持，论文正文不变。
'''
    with (ROOT/RECORD).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    notice='> **2026-10-21 C-010同段人物对照交付**：Lawrence108/先验seed144123，左当前zero、右旧E9，完成240张CPU图/4秒原速有声视频、全帧几何及解码复核；未平滑或新生成，不判自然度/协调性通过。下一只CPU核对旧E9六源固定前60帧。见[视频与记录]({link})。'
    old='- 当前唯一下一项为一次CPU同段人物诊断预览：Lawrence108/先验seed144123，既有E9参照与当前zero，原4秒声音、共同镜头/灯光/材质，先全帧几何检查再渲染编码；不调用模型、训练、扩其余47对、评分或改默认。'
    new='- [x] `P1` 完成同段Lawrence108的既有E9与当前zero人物并排预览，240张CPU图/4秒原速有声媒体与全帧几何/解码复核；无自然度或协调性评分。[视频与记录](records/2026-10-21-c010-E9-zero-character-preview.md)。\n- 当前唯一下一项为CPU复核旧E9六个已公开源各固定前60帧：保留两个种子、同段GT、全部源，检查连续性/幅度与保真度；不选更好片段、不新增生成、GPU、训练、人物整批渲染或人评。'
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        p=ROOT/name;raw=p.read_bytes();nl=b'\r\n' if b'\r\n' in raw else b'\n';line=notice.format(link=('../' if name.startswith('paper-workbench/') else '')+RECORD).encode()+nl+nl
        if name=='PROGRESS.md':raw=line+raw
        else:
            cut=raw.index(nl)+len(nl);raw=raw[:cut]+nl+line+raw[cut:]
        if name=='paper-workbench/tasks.md':
            assert raw.count(old.encode())==1;raw=raw.replace(old.encode(),new.replace('\n',nl.decode()).encode(),1)
        p.write_bytes(raw)
    save('current_handoff_and_result_v1.json',dict(status='ONE_EXISTING_E9_ZERO_CHARACTER_DIAGNOSTIC_VIDEO_COMPLETE',
        video_binding=encoded['video_binding'],record_binding=bind(RECORD),render_plan_binding=bind(NS+'/render_plan_v1.json'),
        render_binding=bind(NS+'/render_receipt_v1.json'),encoding_binding=bind(NS+'/encoding_and_decode_receipt_v1.json'),
        process_binding=bind(NS+'/CPU_process_exit_v1.json'),visual_review_binding=bind(NS+'/agent_visual_review_v1.json'),
        publisher_binding=bind('assets/publish_c010_E9_zero_preview_v1.py'),frames=60,fps=15,duration_seconds=4,rendered_images=240,
        new_model_calls=0,new_updates=0,ratings=0,quality_fixed=False,human_study_ready=False,matched_noise=False,
        next_task='CPU only: all six previously exposed E9 sources, fixed first60 frames, both seeds, reference and amplitude/continuity checks.'))
    print('PUBLISHED ONE_EXISTING_E9_ZERO_CHARACTER_DIAGNOSTIC_VIDEO_COMPLETE')


if __name__=='__main__':main()
