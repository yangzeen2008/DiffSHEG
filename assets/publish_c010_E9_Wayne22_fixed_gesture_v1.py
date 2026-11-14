# -*- coding: utf-8 -*-
"""Deliver existing-image expression diagnostics with verified lossless masters."""
from pathlib import Path
import hashlib,json
import psutil

ROOT=Path(__file__).resolve().parents[1]
NS='logs/c010_E9_Wayne22_fixed_gesture_expression_20261021';OUT=ROOT/NS
RECORD='paper-workbench/records/2026-10-21-c010-E9-Wayne22-fixed-gesture-expression.md'


def read(p):return json.loads((ROOT/p).read_text('utf8'))


def bind(p):
    f=ROOT/p;h=hashlib.sha256()
    with f.open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
    return dict(path=p,bytes=f.stat().st_size,sha256=h.hexdigest())


def main():
    encoded=read(NS+'/encoding_receipt_v1.json');verified=read(NS+'/verification_receipt_v1.json')
    visual=read(NS+'/agent_visual_review_v1.json');plan=read(NS+'/execution_plan_v1.json')
    previous=read('logs/c010_E9_Wayne22_image_signal_20261021/current_handoff_and_result_v1.json')
    protected=previous['protected_bindings']
    for b in encoded['source_bindings']+protected+[verified['encoding_receipt_binding'],verified['execution_plan_binding'],verified['verifier_binding']]+verified['review_sheet_bindings']+verified['decoded_still_bindings']:
        assert bind(b['path'])==b,b['path']
    assert verified['all120_master_frames_whole_RGB_bitwise_equal'] and verified['all240_native_PNG_crops_bitwise_equal']
    assert verified['both_master_PCM_payloads_bitwise_equal_to_original'] and verified['both_MP4_decoded_AAC_tracks_bitwise_equal']
    assert visual['all8_sheets_and_both_decoded_frame30_images_inspected'] and not visual['human_readability_or_coordination_accepted']
    for row in encoded['results']:
        for b in row['media'].values():assert bind(b['path'])==b
        for process in row['processes']:
            assert not psutil.pid_exists(process['pid']) or psutil.Process(process['pid']).create_time()!=process['birth']
    for process in read(NS+'/verification_process_exit_v1.json')['processes']:
        assert process['returncode']==0 and process['exited_and_reaped']
        assert not psutil.pid_exists(process['pid']) or psutil.Process(process['pid']).create_time()!=process['birth']
    near=next(s for s in verified['summary'] if s['region']=='near_face_fixed')
    full=next(s for s in verified['summary'] if s['region']=='face_view_full')
    links=[]
    for result in encoded['results']:
        g=result['gesture_index']
        links.append(f"- 固定G{g}：[原速MP4对照](../../{result['media']['view']['path']})、[无损RGB/PCM母版](../../{result['media']['master']['path']})、[解码第30帧](../../{NS}/G{g}_decoded_view_frame_030_v1.png)")
    text='''# C-010：同一段动作下的E1/E2表情原速对照

**两组4秒对照已经交付。每组左右共用同一段随时间变化的手势、头部和身体动作，仅更换表情；不是把整段动作冻结。无损母版共120帧逐帧RGB、240个原始PNG窗口及两份PCM音频，全部逐字节核验一致。**

'''+ '\n'.join(links)+f'''

## 输入与显示保持

只复用既有Wayne22四组合的240张脸部PNG，没有Blender或网络计算。G1种子144123、G2种子244123；每组左侧E1/144123，右侧E2/244123。第100–159物理帧/60帧/15fps/4秒、同一64000点16kHz单声道音频保持，原生480×480脸部视图无缩放地排到960×560画布中，标签位于图片外。

脸部视图仍包含部分肩、手和背景；它不是重新渲染的头部特写。既有clip/eyeWide映射、低采样渲染、灰色诊断人物、根腿固定以及旧E9少动/残余抖动等限制均保留。没有放大动作、平滑、追踪裁剪或改速度。

## 实际媒体核验

FFV1/bgr0 Matroska母版直接保留RGB，音轨为原PCM。120个解码整帧SHA与拼版输入一致，240个脸部窗口与源PNG逐像素一致；两份母版解码音频均与原128000字节PCM相同。每份均60帧/15fps、容器4秒，声画0起点，完整流解码通过。

MP4播放副本使用H.264/yuv420p、CRF12和AAC；它仍然有损，不能称RGB或PCM无损。两份MP4实际AAC解码音轨彼此相同，含尾填充共{verified['MP4_decoded_AAC_samples']}点，与原64000点PCM的区别保留。

| 固定区域 | 原始表情差分RMS | 母版表情差分残差 | MP4表情差分RMS | MP4表情差分残差 |
| --- | ---: | ---: | ---: | ---: |
| 全脸视图480×480 | {full['master']['raw_expression_RMSE_RGB8']:.3f} | 0 | {full['view']['decoded_expression_RMSE_RGB8']:.3f} | {full['view']['contrast_residual_RMSE_RGB8']:.3f} |
| 固定近脸256×256 | {near['master']['raw_expression_RMSE_RGB8']:.3f} | 0 | {near['view']['decoded_expression_RMSE_RGB8']:.3f} | {near['view']['contrast_residual_RMSE_RGB8']:.3f} |

数值是显示RGB8差分，不是可读性或协调性。新MP4近脸残差约{near['view']['contrast_residual_RMSE_RGB8']:.3f}，此前不同身体/脸部拼版CRF18为{near['previous_CRf18_different_layout_contrast_residual_RMSE_RGB8']:.3f}；布局和CRF同时改变，不能将全部差异归因于CRF，也不宣称人看得更清楚。原始表情差分与上一轮读取的原PNG完全对应，没有用编码伪影代替模型输出。

两组各四张全帧表、各自完整分辨率的解码第30帧已查看：同一时间的两侧头姿/身体姿态一致，眼口形态存在局部变化，标签和帧序可核对。这里只接受图像完整和接线；未进行完整动态人类观看、听感、口型同步或配合偏好评分，当前不是参与者盲评版。

## 主线状态与下一项

首源Wayne22现在同时具有原配/交换两锚点视频、完整2×2组件控制、同手势表情隔离对照和无损媒体依据。它仍只是一源开发诊断，不能把两份手势、两个种子或60帧算成独立源，也没有证明C-010的协调收益。

下一按预先固定的六源顺序推进第二源Scott101的两锚点人物诊断，使用其原有源层级、输出和声音，保持共同视图及可核验编码。该源整体动作幅度约GT的0.42倍，少动和残余抖动必须保留，不因不利质量而跳过；先只处理这一源，不自动扩大其余四源或训练。

本轮编码{encoded['seconds']:.2f}秒、核验{verified['seconds']:.2f}秒，所属编码/解码进程均已退出回收。无新增人物渲染、模型调用、GPU或训练。论文正文、旧48题协议、E9未验收状态及E580/E583的PILOT_NOT_PROMISING均保持。

- [全部原始输入与编码参数](../../{NS}/execution_plan_v1.json)
- [逐帧RGB/PCM及播放副本数值核验](../../{NS}/verification_receipt_v1.json)
- [视觉检查范围与限制](../../{NS}/agent_visual_review_v1.json)
- [解码进程回收](../../{NS}/verification_process_exit_v1.json)
'''
    old='- 当前唯一下一项为仅复用既有PNG制作Wayne22两组固定手势的E1/E2原速脸部对照：保持同头姿/身体、同音频，验证逐帧RGB/PCM无损母版及播放副本编码残差；不新增人物渲染、其他源、模型生成、GPU、训练、招募或评分。'
    assert (ROOT/'paper-workbench/tasks.md').read_text('utf8').count(old)==1
    with (ROOT/RECORD).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    notice='> **2026-10-21 C-010同动作表情对照交付**：Wayne22两组原速E1/E2视频及无损母版完成；120整帧RGB、240原PNG窗口和原PCM逐字节一致，播放副本残差单列，不判可读性/协调性。下一按固定顺序处理低幅Scott101两锚点。见[视频与核验]({link})。'
    new='- [x] `P1` Wayne22两组同动作E1/E2原速对照及无损母版交付：120整帧RGB/240原PNG窗口/PCM逐字节一致，MP4残差单列，全帧表已查看；未新增渲染或评分。[视频与核验](records/2026-10-21-c010-E9-Wayne22-fixed-gesture-expression.md)。\n- 当前唯一下一项为按固定源顺序处理Scott101的两锚点CPU人物诊断：固定本源层级/已有输出/声音，共同视图与可核验编码，保留约0.42倍GT幅度及残余抖动备注；先只这一源，不扩其余四源、新模型生成、GPU、训练、招募或评分。'
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        p=ROOT/name;data=p.read_bytes();nl=b'\r\n' if b'\r\n' in data else b'\n'
        line=notice.format(link=('../' if name.startswith('paper-workbench/') else '')+RECORD).encode()+nl+nl
        if name=='PROGRESS.md':data=line+data
        else:
            cut=data.index(nl)+len(nl);data=data[:cut]+nl+line+data[cut:]
        if name=='paper-workbench/tasks.md':data=data.replace(old.encode(),new.replace('\n',nl.decode()).encode(),1)
        p.write_bytes(data)
    for b in protected:assert bind(b['path'])==b
    handoff=dict(status='WAYNE22_SAME_GESTURE_EXPRESSION_PREVIEWS_AND_LOSSLESS_MASTERS_COMPLETE',
        media=[dict(gesture_index=r['gesture_index'],media=r['media']) for r in encoded['results']],
        record_binding=bind(RECORD),encoding_binding=bind(NS+'/encoding_receipt_v1.json'),
        verification_binding=bind(NS+'/verification_receipt_v1.json'),visual_binding=bind(NS+'/agent_visual_review_v1.json'),
        publisher_binding=bind('assets/publish_c010_E9_Wayne22_fixed_gesture_v1.py'),protected_bindings=protected,
        source_count=1,master_frames=120,native_PNG_crops=240,RGB_and_PCM_master_bitwise_equal=True,
        viewing_copies_lossy=True,new_model_calls=0,new_updates=0,render_calls=0,ratings=0,
        human_study_ready=False,quality_accepted=False,
        next_task='CPU-only next fixed source Scott101, two existing-output pairing anchors with explicit source hierarchy/audio and shared views; retain low amplitude and jitter, no other-source expansion.')
    save_path=OUT/'current_handoff_and_result_v1.json'
    with save_path.open('x',encoding='utf8') as f:json.dump(handoff,f,ensure_ascii=False,indent=2,allow_nan=False)
    print('PUBLISHED WAYNE22_SAME_GESTURE_EXPRESSION_PREVIEWS_AND_LOSSLESS_MASTERS_COMPLETE')


if __name__=='__main__':main()
