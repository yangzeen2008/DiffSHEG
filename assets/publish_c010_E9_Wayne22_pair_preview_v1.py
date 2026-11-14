# -*- coding: utf-8 -*-
"""Deliver one inspected pairing diagnostic without claiming coordination benefit."""
from pathlib import Path
import hashlib
import json

import numpy as np
import psutil

ROOT=Path(__file__).resolve().parents[1]
NS='logs/c010_E9_Wayne22_pair_preview_20261021'
OUT=ROOT/NS
RECORD='paper-workbench/records/2026-10-21-c010-E9-Wayne22-pair-preview.md'


def read(p):return json.loads((ROOT/p).read_text('utf8'))


def bind(p):
    path=Path(p)
    if not path.is_absolute():path=ROOT/path
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return dict(path=p,bytes=path.stat().st_size,sha256=h.hexdigest())


def save(n,obj):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    plan=read(NS+'/render_plan_v1.json')
    r=read(NS+'/render_receipt_v1.json')
    process=read(NS+'/CPU_process_exit_v1.json')
    encoded=read(NS+'/encoding_and_decode_receipt_v1.json')
    visual=read(NS+'/agent_visual_review_v1.json')
    assert r['status']=='COMPLETE_EXISTING_E9_WAYNE22_PAIR_240_IMAGES'
    assert r['rendered_images']==240 and process['returncode']==0 and process['process_exited_and_reaped']
    assert visual['all240_images_represented_in_inspected_sheets'] and visual['decoded_frame30_inspected']
    assert not visual['human_readability_accepted'] and not visual['coordination_preference_assessed']
    assert not psutil.pid_exists(process['pid']) or psutil.Process(process['pid']).create_time()!=process['birth']
    for b in plan['input_bindings']+[plan['payload_binding']]+encoded['source_frame_bindings']+[encoded['video_binding']]:
        assert bind(b['path'])==b,b['path']
    old='- 当前唯一下一项为固定Wayne22/首锚点原配与交换的一次CPU人物诊断预览：新执行器显式读取本源层级，保持原60帧/15fps/共同相机灯光与声音，完成全帧及解码目检和资源回收；不整批渲染、新模型生成、GPU、训练、招募或评分。'
    assert (ROOT/'paper-workbench/tasks.md').read_text('utf8').count(old)==1
    assert not (ROOT/RECORD).exists()
    protected=read('logs/c010_E9_display_transfer_20261021/current_handoff_and_result_v1.json')['protected_bindings']
    for b in protected:assert bind(b['path'])==b
    with np.load(ROOT/plan['payload_binding']['path'],allow_pickle=False) as z:
        assert np.array_equal(z['raw_faces'][0],z['raw_faces'][1])
        assert np.array_equal(z['display_faces'][0],z['display_faces'][1])
        assert not np.array_equal(z['quaternions'][0],z['quaternions'][1])
    displayed=[]
    for side in ('left','right'):
        rows=sorted((row for row in r['head_hand_observations'] if row['side']==side),key=lambda row:row['frame'])
        assert [row['frame'] for row in rows]==list(range(1,61))
        for bone in ('Bip01 Head','Bip01 L Hand','Bip01 R Hand'):
            points=np.array([row['head_and_hands'][bone] for row in rows])
            step=np.linalg.norm(np.diff(points,axis=0),axis=1)
            displayed.append(dict(side=side,bone=bone,median_frame_step_m=float(np.median(step)),
                max_frame_step_m=float(step.max()),quality_threshold=False))
    save('rendered_rig_motion_readback_v1.json',dict(status='ACTUAL_RENDERED_RIG_DESCRIPTORS',rows=displayed,
        same_expression_all60_frames=True,head_pose_from_each_gesture_seed=True,quality_or_coordination_accepted=False))
    text=f'''# C-010：Wayne22原配/交换单例人物视频

**已有E9的首源Wayne22完成原配/交换并排有声视频：A为E1/G1，B为E1/G2，固定同一份表情和音频，只有身体动作种子改变。60帧/15fps/4秒，240张CPU人物图完成并用于编码；这是素材诊断，不是人评或协调性收益。**

- [4秒原配/交换视频](../../{NS}/Wayne22_original_vs_swapped_4s_v1.mp4)
- [实际解码第30帧](../../{NS}/decoded_video_frame30_v1.png)
- 全帧表：[1–15](../../{NS}/all_frames_review_sheet_1_v1.png)、[16–30](../../{NS}/all_frames_review_sheet_2_v1.png)、[31–45](../../{NS}/all_frames_review_sheet_3_v1.png)、[46–60](../../{NS}/all_frames_review_sheet_4_v1.png)

## 对照与显示

源片1_wayne_0_22_22，物理帧100–159。表情E1固定seed144123；A身体G1为144123，B身体G2为244123。两侧原始51系数及限幅后的51键逐元素相同，头部姿态随身体一侧改变。因头姿、遮挡而出现的脸部像素差异不能误称表情参数改变。当前视频有来源标签，不是盲评材料。

新执行器显式读取本源88节点层级，没有沿用旧E9-vs-zero脚本写死的Lawrence108源。47建模关节经原43目标骨骼映射；根和腿固定，保留既有身体长度、轴向与未直接映射关节的限制。相同角色、材质、三盏灯、相机、AgX显示、480×600身体和480×480脸部视图；身体4采样、脸部8采样，CPU4线程。头部无封顶、缩放、平滑，表情仍按既有clip[0,1]与eyeWide×0.25/封顶0.20处理。

全部120姿态/240投影在渲染前通过；本次最小相机余量{r['minimum_NDC_margin']:.6f}。实际映射角误差最大{r['max_mapped_angle_error_radians']:.9g}弧度、表情键值误差最大{r['max_face_value_error']:.9g}，只用于接线检查。240张图都进入未缩放拼版，逐块像素检查一致，最终H.264编码有损。

## 时间、声音与检查边界

媒体1920×800、60帧/15fps，声画均0起点、4秒，没有改播放速度。音频来自已与旧缓存逐窗比对的Wayne22原始WAV第106666:170666采样，64000点/16kHz/单声道PCM；本次封装AAC有损，完整解码通过，原生解码含尾填充共{encoded['AAC_decoded_samples']}采样，不声称解码PCM逐字节相同。

四份全帧表以及实际解码第30帧已查看，接受素材完整、共同取景和接线；这不等于完整动态人类观看实验，也不等于自然度、口型同步或协调性通过。[视觉检查的具体限制](../../{NS}/agent_visual_review_v1.json)。

前轮检测的残余抖动未被修掉。两侧身体种子本身可能有不同流畅度或动作强度，单一E1锚点不能排除“只是喜欢某份手势”的解释。若后续比较偏好，必须补齐既定反锚点E2/G2与E2/G1，并按同源两锚点聚合；不能从本片判原配更好。

## 资源及下一项

本次CPU渲染{process['elapsed_seconds']:.2f}秒，记录峰值RSS {process['peak_RSS_bytes']/2**20:.1f}MiB；编码{encoded['elapsed_seconds']:.2f}秒。所属后台渲染及编码进程均已退出并回收，原场景和全部固定输入SHA保持，无新模型调用、GPU任务或训练更新。

下一只补同一Wayne22的反锚点E2诊断：固定表达seed244123，原配身体244123与交换身体144123，沿用本片共同显示/声音/时间，完成后核对两锚点四组合是否保持同一边际材料。先处理本源完整交叉，不扩其余五源，不招募/评分。

E9仍不是已验收基线；六源少动/残余抖动备注、E580/E583的PILOT_NOT_PROMISING、旧48题协议及论文正文均保持。人评材料尚未就绪。

- [固定输入与显示方案](../../{NS}/render_plan_v1.json)
- [240图及真实人物测量收据](../../{NS}/render_receipt_v1.json)
- [完整音视频编码与解码收据](../../{NS}/encoding_and_decode_receipt_v1.json)
- [后台进程退出与资源记录](../../{NS}/CPU_process_exit_v1.json)
'''
    with (ROOT/RECORD).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    notice='> **2026-10-21 C-010首源原配/交换视频完成**：Wayne22同表情/同音频、原配E1/G1与交换E1/G2，60帧/15fps/4秒；240张CPU人物图、共同相机和全帧/解码检查完成。尚无协调性偏好结论；下一只补本源反锚点E2。见[视频与边界]({link})。'
    new='- [x] `P1` 固定Wayne22首锚点完成原配/交换单例人物有声视频，显式本源层级、240张CPU图、全帧及解码目检和资源回收；不判协调性收益。[视频与边界](records/2026-10-21-c010-E9-Wayne22-pair-preview.md)。\n- 当前唯一下一项为同一Wayne22的反锚点E2单例CPU诊断：固定表情244123，原配身体244123与交换身体144123，保持本片时间/声音/相机/灯光，核对两锚点四组合边际并回收资源；不扩其余五源、新模型生成、GPU、训练、招募或评分。'
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;raw=path.read_bytes();nl=b'\r\n' if b'\r\n' in raw else b'\n'
        line=notice.format(link=('../' if name.startswith('paper-workbench/') else '')+RECORD).encode()+nl+nl
        if name=='PROGRESS.md':raw=line+raw
        else:
            cut=raw.index(nl)+len(nl);raw=raw[:cut]+nl+line+raw[cut:]
        if name=='paper-workbench/tasks.md':
            assert raw.count(old.encode())==1
            raw=raw.replace(old.encode(),new.replace('\n',nl.decode()).encode(),1)
        path.write_bytes(raw)
    for b in protected:assert bind(b['path'])==b
    save('current_handoff_and_result_v1.json',dict(status='ONE_E9_WAYNE22_ORIGINAL_SWAPPED_DIAGNOSTIC_VIDEO_COMPLETE',
        video_binding=encoded['video_binding'],record_binding=bind(RECORD),render_plan_binding=bind(NS+'/render_plan_v1.json'),
        render_binding=bind(NS+'/render_receipt_v1.json'),encoding_binding=bind(NS+'/encoding_and_decode_receipt_v1.json'),
        process_binding=bind(NS+'/CPU_process_exit_v1.json'),visual_review_binding=bind(NS+'/agent_visual_review_v1.json'),
        publisher_binding=bind('assets/publish_c010_E9_Wayne22_pair_preview_v1.py'),protected_bindings=protected,
        frames=60,fps=15,duration_seconds=4,rendered_images=240,new_model_calls=0,new_updates=0,ratings=0,
        human_study_ready=False,quality_accepted=False,coordination_preference_assessed=False,
        next_task='Only same-source Wayne22 E2 reverse-anchor CPU preview, fixed expression244123; audit full2x2 marginal identity, no other-source expansion.'))
    print('PUBLISHED ONE_E9_WAYNE22_ORIGINAL_SWAPPED_DIAGNOSTIC_VIDEO_COMPLETE')


if __name__=='__main__':main()
